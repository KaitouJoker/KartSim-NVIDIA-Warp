"""Modality-Split 137-dim Lightweight 1-Layer GRU + Twin-Gamma Critic Policy (`pro_137_gru_lite`).

Splits the 137-dim PRO observation into:
  - proprio_keys (80): [0..57] + [80..81] + [82..95] + [96..101]
  - lidar        (22): [58..79]
  - far_gates    (35): [102..136]
and processes temporal context with separate 1-layer Actor/Critic GRUs (hidden_dim=384)
and exact human key-cooldown action masking (>= 160ms / 10 ticks).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from action_space import HEADS
from pro_model import (
    CRITIC_LOSS_MODES,
    DEFAULT_CRITIC_POPART_BETA,
    PRO_OBS_DIM,
    build_valid_logit_mask,
    default_hl_gauss_support,
    hl_gauss_probs,
    is_hl_gauss_loss,
    is_popart_hl_gauss_loss,
    update_popart_stats,
)
from resmlp_model import PreNormResBlock

PROPRIO_KEYS_INDICES: tuple[int, ...] = (*range(0, 58), *range(80, 102))  # 58 + 22 = 80
LIDAR_INDICES: tuple[int, ...] = tuple(range(58, 80))  # 22
FAR_GATES_INDICES: tuple[int, ...] = tuple(range(102, 137))  # 35

assert len(PROPRIO_KEYS_INDICES) == 80
assert len(LIDAR_INDICES) == 22
assert len(FAR_GATES_INDICES) == 35


def _make_modality_branch(in_dim: int, out_dim: int) -> nn.Sequential:
    lin = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(lin.weight, 2 ** 0.5)
    nn.init.zeros_(lin.bias)
    return nn.Sequential(lin, nn.LayerNorm(out_dim), nn.SiLU())


def _init_gru(gru: nn.GRU) -> None:
    for name, param in gru.named_parameters():
        if "weight_ih" in name:
            nn.init.orthogonal_(param, 2 ** 0.5)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param, 1.0)
        elif "bias" in name:
            nn.init.zeros_(param)


class ProGruLitePolicy(nn.Module):
    """137-dim modality-split lightweight 1-layer GRU policy with Twin-Gamma Critic."""

    is_pro_policy = True
    uses_recurrent = True

    def __init__(
        self,
        obs_dim: int = PRO_OBS_DIM,
        heads: Sequence[int] | None = None,
        hidden_dim: int = 384,
        reverse_start: bool = False,
        critic_loss: str = "mse",
        critic_bins: int = 51,
        critic_vmin: float | None = None,
        critic_vmax: float | None = None,
        critic_sigma_ratio: float = 0.75,
    ):
        super().__init__()
        if int(obs_dim) != PRO_OBS_DIM:
            raise ValueError(f"ProGruLitePolicy expects {PRO_OBS_DIM} obs dims, got {obs_dim}")
        if critic_loss not in CRITIC_LOSS_MODES:
            raise ValueError(f"unsupported critic_loss: {critic_loss}")
        self.obs_dim = int(obs_dim)
        self.heads = list(HEADS if heads is None else heads)
        self.hidden_dim = int(hidden_dim)
        self.twin_critic = True
        self.critic_loss = str(critic_loss)
        self.critic_bins = max(2, int(critic_bins)) if is_hl_gauss_loss(self.critic_loss) else 1
        self.critic_sigma = 0.0
        if is_hl_gauss_loss(self.critic_loss):
            def_vmin, def_vmax = default_hl_gauss_support(self.critic_loss)
            vmin = float(def_vmin if critic_vmin is None else critic_vmin)
            vmax = float(def_vmax if critic_vmax is None else critic_vmax)
            if vmax <= vmin:
                raise ValueError(f"critic_vmax ({vmax}) must exceed critic_vmin ({vmin})")
            edges = torch.linspace(vmin, vmax, self.critic_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("critic_edges", edges)
            self.register_buffer("critic_centers", centers)
            self.critic_sigma = float(critic_sigma_ratio) * (vmax - vmin) / float(self.critic_bins)
            if is_popart_hl_gauss_loss(self.critic_loss):
                self.register_buffer("critic_popart_mean", torch.zeros(2))
                self.register_buffer("critic_popart_nu", torch.ones(2))
                self.register_buffer("critic_popart_std", torch.ones(2))
                self.register_buffer("critic_popart_updates", torch.tensor(0.0))
                self._last_popart_clip_rate: torch.Tensor | None = None

        self.register_buffer("obs_mean", torch.zeros(self.obs_dim))
        self.register_buffer("obs_var", torch.ones(self.obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("_proprio_idx", torch.tensor(PROPRIO_KEYS_INDICES, dtype=torch.long), persistent=False)
        self.register_buffer("_lidar_idx", torch.tensor(LIDAR_INDICES, dtype=torch.long), persistent=False)
        self.register_buffer("_far_idx", torch.tensor(FAR_GATES_INDICES, dtype=torch.long), persistent=False)

        # Actor pathway (`actor_*` prefix for automatic LoRA compatibility)
        self.actor_proprio_enc = _make_modality_branch(80, 192)
        self.actor_lidar_enc = _make_modality_branch(22, 64)
        self.actor_far_gate_enc = _make_modality_branch(35, 128)
        self.actor_fuse = _make_modality_branch(192 + 64 + 128, self.hidden_dim)
        self.actor_gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        _init_gru(self.actor_gru)
        self.actor_post = PreNormResBlock(self.hidden_dim, num_blocks=1)
        self.actor_norm = nn.LayerNorm(self.hidden_dim)
        self.actor_head = nn.Linear(self.hidden_dim, sum(self.heads))
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor_head.bias.copy_(
                torch.tensor(steer_bias + accel_bias + [1.0, -1.0, 0.5, -0.5, 1.0, -1.0])
            )

        # Critic pathway (separate encoder + separate GRU + Twin-Gamma heads)
        self.critic_proprio_enc = _make_modality_branch(80, 192)
        self.critic_lidar_enc = _make_modality_branch(22, 64)
        self.critic_far_gate_enc = _make_modality_branch(35, 128)
        self.critic_fuse = _make_modality_branch(192 + 64 + 128, self.hidden_dim)
        self.critic_gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        _init_gru(self.critic_gru)
        self.critic_post = PreNormResBlock(self.hidden_dim, num_blocks=1)
        self.critic_norm = nn.LayerNorm(self.hidden_dim)
        critic_out_dim = self.critic_bins if is_hl_gauss_loss(self.critic_loss) else 1
        critic_gain = 0.01 if is_hl_gauss_loss(self.critic_loss) else 1.0
        self.critic_head_short = nn.Sequential(
            nn.Linear(self.hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, critic_out_dim),
        )
        self.critic_head_long = nn.Sequential(
            nn.Linear(self.hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, critic_out_dim),
        )
        for head in (self.critic_head_short, self.critic_head_long):
            nn.init.orthogonal_(head[0].weight, 2 ** 0.5)
            nn.init.zeros_(head[0].bias)
            nn.init.orthogonal_(head[2].weight, critic_gain)
            nn.init.zeros_(head[2].bias)

    def update_norm(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, self.obs_dim)
        n = flat.shape[0]
        if n == 0:
            return
        mean = flat.mean(0)
        var = flat.var(0, unbiased=False)
        total = self.obs_count + n
        delta = mean - self.obs_mean
        self.obs_mean += delta * (n / total)
        m2 = self.obs_var * self.obs_count + var * n + delta.pow(2) * (self.obs_count * n / total)
        self.obs_var = (m2 / total).clamp(min=1e-4)
        self.obs_count = total

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8.0, 8.0)

    def init_hidden(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        """Return zero hidden state with shape `(2, batch_size, hidden_dim)` (`[0]` Actor, `[1]` Critic)."""
        return torch.zeros((2, int(batch_size), self.hidden_dim), dtype=torch.float32, device=device)

    def _encode_actor(self, norm_obs: torch.Tensor) -> torch.Tensor:
        p = self.actor_proprio_enc(norm_obs.index_select(-1, self._proprio_idx))
        l = self.actor_lidar_enc(norm_obs.index_select(-1, self._lidar_idx))
        f = self.actor_far_gate_enc(norm_obs.index_select(-1, self._far_idx))
        return self.actor_fuse(torch.cat([p, l, f], dim=-1))

    def _encode_critic(self, norm_obs: torch.Tensor) -> torch.Tensor:
        p = self.critic_proprio_enc(norm_obs.index_select(-1, self._proprio_idx))
        l = self.critic_lidar_enc(norm_obs.index_select(-1, self._lidar_idx))
        f = self.critic_far_gate_enc(norm_obs.index_select(-1, self._far_idx))
        return self.critic_fuse(torch.cat([p, l, f], dim=-1))

    def _masked_log_probs(self, logits: torch.Tensor, raw_obs: torch.Tensor) -> list[torch.Tensor]:
        valid = build_valid_logit_mask(raw_obs, self.heads)
        masked = logits.float().masked_fill(~valid, -1e9)
        parts = masked.split(self.heads, dim=-1)
        return [torch.log_softmax(p, dim=-1) for p in parts]

    def _critic_raw_from_gru_out(self, c_out: torch.Tensor) -> torch.Tensor:
        h = self.critic_norm(self.critic_post(c_out))
        v_s = self.critic_head_short(h)
        v_l = self.critic_head_long(h)
        if is_hl_gauss_loss(self.critic_loss):
            return torch.stack([v_s, v_l], dim=-2).float()  # [..., 2, bins]
        return torch.cat([v_s, v_l], dim=-1).float()  # [..., 2]

    def update_critic_popart(self, targets: torch.Tensor, beta: float = DEFAULT_CRITIC_POPART_BETA) -> torch.Tensor | None:
        if is_popart_hl_gauss_loss(self.critic_loss):
            clip_rate = update_popart_stats(
                self.critic_popart_mean,
                self.critic_popart_nu,
                self.critic_popart_std,
                self.critic_popart_updates,
                targets,
                beta=beta,
                edges=self.critic_edges,
            )
            self._last_popart_clip_rate = clip_rate
            return clip_rate
        return None

    def critic_value_from_logits(self, raw_out: torch.Tensor) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            logits = raw_out.reshape(*raw_out.shape[:-2], 2, self.critic_bins).float()
            val = (logits.softmax(-1) * self.critic_centers).sum(-1)
            if is_popart_hl_gauss_loss(self.critic_loss):
                return self.critic_popart_mean + self.critic_popart_std * val
            return val
        return raw_out.float()

    def critic_loss_from_logits(self, raw_out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            logits = raw_out.reshape(*raw_out.shape[:-2], 2, self.critic_bins).float()
            t = targets.float()
            if is_popart_hl_gauss_loss(self.critic_loss):
                t = (t - self.critic_popart_mean) / self.critic_popart_std.clamp_min(1e-2)
            target_probs = hl_gauss_probs(t, self.critic_edges, self.critic_sigma)
            log_probs = logits.log_softmax(-1)
            return -(target_probs * log_probs).sum(-1).mean()
        return 0.5 * (raw_out.float() - targets.float()).pow(2).mean()

    def _critic_from_gru_out(self, c_out: torch.Tensor) -> torch.Tensor:
        return self.critic_value_from_logits(self._critic_raw_from_gru_out(c_out))

    def value_logits_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Compute raw Twin-Gamma critic outputs (`[B, 2]` MSE or `[B, 2, bins]` HL-Gauss) for a single step."""
        x = self.norm(obs)
        c_in = self._encode_critic(x).unsqueeze(1)  # (B, 1, H)
        h_c = hidden[1:2].to(dtype=c_in.dtype).contiguous()
        c_out, _ = self.critic_gru(c_in, h_c)
        return self._critic_raw_from_gru_out(c_out.squeeze(1))

    def value_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Compute Twin-Gamma value `[B, 2]` for a single step without mutating hidden state."""
        return self.critic_value_from_logits(self.value_logits_step(obs, hidden))

    def act_step(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step rollout / eval inference returning `(actions, logp, values, next_hidden)`."""
        x = self.norm(obs)
        a_in = self._encode_actor(x).unsqueeze(1)  # (B, 1, H)
        c_in = self._encode_critic(x).unsqueeze(1)  # (B, 1, H)

        h_a = hidden[0:1].to(dtype=a_in.dtype).contiguous()
        h_c = hidden[1:2].to(dtype=c_in.dtype).contiguous()
        a_out, next_h_a = self.actor_gru(a_in, h_a)
        c_out, next_h_c = self.critic_gru(c_in, h_c)

        logits = self.actor_head(self.actor_norm(self.actor_post(a_out.squeeze(1))))
        logps = self._masked_log_probs(logits, obs)
        if deterministic:
            actions = [lp.argmax(-1) for lp in logps]
        else:
            actions = [
                (lp - torch.empty_like(lp).exponential_().clamp_min(1e-20).log()).argmax(-1)
                for lp in logps
            ]
        logp = sum(lp.gather(-1, a.unsqueeze(-1)).squeeze(-1) for lp, a in zip(logps, actions))
        values = self._critic_from_gru_out(c_out.squeeze(1))
        next_hidden = torch.cat([next_h_a.float(), next_h_c.float()], dim=0)
        return torch.stack(actions, -1), logp, values, next_hidden

    def evaluate_seq_with_critic_logits(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        h0: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequence PPO evaluation with exact hidden-state zeroing right after `done_seq[b, t] == 1`.

        Args:
            obs_seq: `(B_mb, L, 137)` raw observations.
            act_seq: `(B_mb, L, 5)` discrete actions.
            h0: `(2, B_mb, hidden_dim)` initial hidden states entering `t = 0`.
            done_seq: `(B_mb, L)` float/bool mask where `1` indicates episode ended AFTER step `t`.

        Returns:
            `(logp_seq [B_mb, L], ent_seq [B_mb, L], val_seq [B_mb, L, 2])`
        """
        bsz, seq_len, _ = obs_seq.shape
        x = self.norm(obs_seq)
        a_feat = self._encode_actor(x)  # (B_mb, L, H)
        c_feat = self._encode_critic(x)  # (B_mb, L, H)

        h_a = h0[0:1].to(dtype=a_feat.dtype).contiguous()
        h_c = h0[1:2].to(dtype=c_feat.dtype).contiguous()

        if seq_len <= 1:
            a_out, _ = self.actor_gru(a_feat, h_a)
            c_out, _ = self.critic_gru(c_feat, h_c)
        else:
            mid_done = done_seq[:, :-1] > 0.5
            dirty_mask = mid_done.any(dim=1)
            dirty_idx = torch.nonzero(dirty_mask, as_tuple=False).reshape(-1)
            n_dirty = int(dirty_idx.numel())
            if n_dirty == 0:
                a_out, _ = self.actor_gru(a_feat, h_a)
                c_out, _ = self.critic_gru(c_feat, h_c)
            else:
                d_done = done_seq.index_select(0, dirty_idx)
                reset_ts = torch.nonzero((d_done[:, :-1] > 0.5).any(dim=0), as_tuple=False).reshape(-1).tolist()

                def _run_dirty_segments(gru: nn.GRU, d_feat: torch.Tensor, d_h: torch.Tensor) -> torch.Tensor:
                    segs: list[torch.Tensor] = []
                    seg_start = 0
                    for t_r in reset_ts:
                        seg_end = int(t_r) + 1
                        seg_out, d_h = gru(d_feat[:, seg_start:seg_end, :], d_h)
                        segs.append(seg_out)
                        keep = (d_done[:, int(t_r)] <= 0.5).to(dtype=d_h.dtype).view(1, n_dirty, 1)
                        d_h = d_h * keep
                        seg_start = seg_end
                    if seg_start < seq_len:
                        seg_out, _ = gru(d_feat[:, seg_start:, :], d_h)
                        segs.append(seg_out)
                    return torch.cat(segs, dim=1)

                if n_dirty == bsz:
                    a_out = _run_dirty_segments(self.actor_gru, a_feat, h_a)
                    c_out = _run_dirty_segments(self.critic_gru, c_feat, h_c)
                else:
                    clean_idx = torch.nonzero(~dirty_mask, as_tuple=False).reshape(-1)
                    order = torch.cat([clean_idx, dirty_idx], dim=0)
                    inv_order = torch.empty_like(order)
                    inv_order[order] = torch.arange(bsz, device=order.device)

                    a_clean, _ = self.actor_gru(
                        a_feat.index_select(0, clean_idx),
                        h_a.index_select(1, clean_idx).contiguous(),
                    )
                    a_dirty = _run_dirty_segments(
                        self.actor_gru,
                        a_feat.index_select(0, dirty_idx),
                        h_a.index_select(1, dirty_idx).contiguous(),
                    )
                    a_out = torch.cat([a_clean, a_dirty], dim=0).index_select(0, inv_order)

                    c_clean, _ = self.critic_gru(
                        c_feat.index_select(0, clean_idx),
                        h_c.index_select(1, clean_idx).contiguous(),
                    )
                    c_dirty = _run_dirty_segments(
                        self.critic_gru,
                        c_feat.index_select(0, dirty_idx),
                        h_c.index_select(1, dirty_idx).contiguous(),
                    )
                    c_out = torch.cat([c_clean, c_dirty], dim=0).index_select(0, inv_order)

        logits = self.actor_head(self.actor_norm(self.actor_post(a_out)))
        logps = self._masked_log_probs(logits, obs_seq)
        logp_seq = sum(lp.gather(-1, act_seq[..., i : i + 1]).squeeze(-1) for i, lp in enumerate(logps))
        ent_seq = sum(-(lp.exp() * lp).sum(-1) for lp in logps)
        critic_seq = self._critic_raw_from_gru_out(c_out)
        return logp_seq, ent_seq, critic_seq

    def evaluate_seq(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        h0: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logp_seq, ent_seq, critic_seq = self.evaluate_seq_with_critic_logits(obs_seq, act_seq, h0, done_seq)
        return logp_seq, ent_seq, self.critic_value_from_logits(critic_seq)

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stateless single-step convenience wrapper (uses zero hidden state if omitted)."""
        h = self.init_hidden(obs.shape[0], obs.device) if hidden is None else hidden
        actions, logp, values, _ = self.act_step(obs, h, deterministic=deterministic)
        return actions, logp, values

    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stateless single-step convenience wrapper for generic API checks."""
        h0 = self.init_hidden(obs.shape[0], obs.device)
        done = torch.zeros((obs.shape[0], 1), dtype=torch.float32, device=obs.device)
        logp_s, ent_s, val_s = self.evaluate_seq(obs.unsqueeze(1), action.unsqueeze(1), h0, done)
        return logp_s.squeeze(1), ent_s.squeeze(1), val_s.squeeze(1)
