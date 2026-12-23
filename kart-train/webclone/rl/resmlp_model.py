"""Pre-LayerNorm SiLU Residual MLP Policies with optional Twin-Gamma Critic & dynamic obstacle tokens.

Implements:
- `resmlp_82_silu`: 82-dim Pre-LN SiLU Residual MLP with single scalar Critic.
- `resmlp_82_twin`: 82-dim Pre-LN SiLU Residual MLP with Twin-Gamma Critic [V_short, V_long].
- `resmlp_obs_twin`: 154-dim (82 + 6×12 dynamic obstacle tokens) Pre-LN SiLU Residual MLP with Twin-Gamma Critic.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from action_space import HEADS
from pro_model import (
    CRITIC_LOSS_MODES,
    DEFAULT_CRITIC_POPART_BETA,
    default_hl_gauss_support,
    hl_gauss_probs,
    is_hl_gauss_loss,
    is_popart_hl_gauss_loss,
    update_popart_stats,
)


class PreNormResBlock(nn.Module):
    """Pre-LayerNorm SiLU residual MLP block: x + fc2(SiLU(fc1(LN(x))))."""

    def __init__(self, dim: int, num_blocks: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)
        nn.init.orthogonal_(self.fc1.weight, 2 ** 0.5)
        nn.init.zeros_(self.fc1.bias)
        res_gain = 1.0 / math.sqrt(max(2.0, 2.0 * float(num_blocks)))
        nn.init.orthogonal_(self.fc2.weight, res_gain)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class ResMlpPolicy(nn.Module):
    """Pre-LN SiLU Residual MLP policy with single or Twin-Gamma Critic and optional dynamic obstacle tokens."""

    def __init__(
        self,
        obs_dim: int = 82,
        heads: Sequence[int] | None = None,
        actor_dim: int = 384,
        critic_dim: int = 512,
        num_blocks: int = 4,
        twin_critic: bool = False,
        reverse_start: bool = False,
        critic_loss: str = "mse",
        critic_bins: int = 51,
        critic_vmin: float | None = None,
        critic_vmax: float | None = None,
        critic_sigma_ratio: float = 0.75,
        norm_dim: int | None = None,
        dyn_obs_slots: int = 0,
    ):
        super().__init__()
        if critic_loss not in CRITIC_LOSS_MODES:
            raise ValueError(f"unsupported critic_loss: {critic_loss}")
        self.obs_dim = int(obs_dim)
        self.dyn_obs_slots = int(dyn_obs_slots)
        if self.dyn_obs_slots < 0:
            raise ValueError(f"dyn_obs_slots must be >= 0, got {self.dyn_obs_slots}")
        if norm_dim is None:
            self.norm_dim = self.obs_dim - 12 * self.dyn_obs_slots if self.dyn_obs_slots > 0 else self.obs_dim
        else:
            self.norm_dim = int(norm_dim)
        if self.norm_dim <= 0 or self.norm_dim > self.obs_dim:
            raise ValueError(f"norm_dim ({self.norm_dim}) must be in [1, obs_dim ({self.obs_dim})]")
        if self.dyn_obs_slots > 0 and self.obs_dim != self.norm_dim + 12 * self.dyn_obs_slots:
            raise ValueError(
                f"obs_dim ({self.obs_dim}) must equal norm_dim ({self.norm_dim}) + 12 * dyn_obs_slots ({self.dyn_obs_slots})"
            )
        self.heads = list(HEADS if heads is None else heads)
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.num_blocks = int(num_blocks)
        self.twin_critic = bool(twin_critic)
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
                stat_shape = (2,) if self.twin_critic else ()
                self.register_buffer("critic_popart_mean", torch.zeros(stat_shape))
                self.register_buffer("critic_popart_nu", torch.ones(stat_shape))
                self.register_buffer("critic_popart_std", torch.ones(stat_shape))
                self.register_buffer("critic_popart_updates", torch.tensor(0.0))
                self._last_popart_clip_rate: torch.Tensor | None = None

        self.register_buffer("obs_mean", torch.zeros(self.norm_dim))
        self.register_buffer("obs_var", torch.ones(self.norm_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

        # Actor network (`actor_*` and final `actor_head` naming for automatic lora.py compatibility)
        self.actor_stem = nn.Linear(self.obs_dim, self.actor_dim)
        nn.init.orthogonal_(self.actor_stem.weight, 2 ** 0.5)
        nn.init.zeros_(self.actor_stem.bias)
        self.actor_blocks = nn.ModuleList(
            [PreNormResBlock(self.actor_dim, num_blocks=self.num_blocks) for _ in range(self.num_blocks)]
        )
        self.actor_norm = nn.LayerNorm(self.actor_dim)
        self.actor_head = nn.Linear(self.actor_dim, sum(self.heads))
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor_head.bias.copy_(
                torch.tensor(steer_bias + accel_bias + [1.0, -1.0, 0.5, -0.5, 1.0, -1.0])
            )

        # Critic network
        self.critic_stem = nn.Linear(self.obs_dim, self.critic_dim)
        nn.init.orthogonal_(self.critic_stem.weight, 2 ** 0.5)
        nn.init.zeros_(self.critic_stem.bias)
        self.critic_blocks = nn.ModuleList(
            [PreNormResBlock(self.critic_dim, num_blocks=self.num_blocks) for _ in range(self.num_blocks)]
        )
        self.critic_norm = nn.LayerNorm(self.critic_dim)

        critic_out_dim = self.critic_bins if is_hl_gauss_loss(self.critic_loss) else 1
        critic_gain = 0.01 if is_hl_gauss_loss(self.critic_loss) else 1.0
        if self.twin_critic:
            self.critic_head_short = nn.Sequential(
                nn.Linear(self.critic_dim, 128),
                nn.SiLU(),
                nn.Linear(128, critic_out_dim),
            )
            self.critic_head_long = nn.Sequential(
                nn.Linear(self.critic_dim, 128),
                nn.SiLU(),
                nn.Linear(128, critic_out_dim),
            )
            for head in (self.critic_head_short, self.critic_head_long):
                nn.init.orthogonal_(head[0].weight, 2 ** 0.5)
                nn.init.zeros_(head[0].bias)
                nn.init.orthogonal_(head[2].weight, critic_gain)
                nn.init.zeros_(head[2].bias)
        else:
            self.critic_head = nn.Linear(self.critic_dim, critic_out_dim)
            nn.init.orthogonal_(self.critic_head.weight, critic_gain)
            nn.init.zeros_(self.critic_head.bias)

    def update_norm(self, x: torch.Tensor) -> None:
        if x.ndim == 0 or x.shape[-1] == 0:
            return
        x_flat = x.detach().reshape(-1, x.shape[-1])
        if x_flat.shape[-1] != self.norm_dim:
            x_flat = x_flat[:, :self.norm_dim]
        n_rows = int(x_flat.shape[0])
        if n_rows == 0:
            return
        # Chunk over dim 0 to avoid full-tensor torch.isfinite temp spikes on large rollouts
        # (e.g. +7.5 GiB on 13.6M x 82 float32), accumulating moments in float64 via Chan's update.
        chunk_size = 262144
        feat_dim = int(x_flat.shape[-1])
        with torch.no_grad():
            b_mean = torch.zeros(feat_dim, dtype=torch.float64, device=x_flat.device)
            b_m2 = torch.zeros(feat_dim, dtype=torch.float64, device=x_flat.device)
            b_count = 0
            for s0 in range(0, n_rows, chunk_size):
                c = x_flat[s0 : s0 + chunk_size].float()
                finite_mask = torch.isfinite(c).all(dim=-1)
                if not bool(finite_mask.all().item()):
                    c = c[finite_mask]
                cn = int(c.shape[0])
                if cn == 0:
                    continue
                c64 = c.to(torch.float64)
                c_mean = c64.mean(dim=0)
                c_var = c64.var(dim=0, unbiased=False)
                if not (bool(torch.isfinite(c_mean).all().item()) and bool(torch.isfinite(c_var).all().item())):
                    continue
                new_count = b_count + cn
                if b_count == 0:
                    b_mean = c_mean
                    b_m2 = c_var * cn
                else:
                    d = c_mean - b_mean
                    b_mean = b_mean + d * (cn / new_count)
                    b_m2 = b_m2 + c_var * cn + d.pow(2) * (b_count * cn / new_count)
                b_count = new_count
            if b_count == 0:
                return
            mean = b_mean.to(self.obs_mean.dtype)
            var = (b_m2 / b_count).to(self.obs_var.dtype)
            if not (bool(torch.isfinite(mean).all().item()) and bool(torch.isfinite(var).all().item())):
                return
            total = self.obs_count + b_count
            delta = mean - self.obs_mean
            self.obs_mean += delta * (b_count / total)
            m2 = self.obs_var * self.obs_count + var * b_count + delta.pow(2) * (self.obs_count * b_count / total)
            self.obs_var = (m2 / total).clamp(min=1e-4)
            self.obs_count = total

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.dyn_obs_slots <= 0:
            out = ((x - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8.0, 8.0)
            return torch.nan_to_num(out, nan=0.0, posinf=8.0, neginf=-8.0)
        base = x[..., :self.norm_dim]
        base_out = ((base - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8.0, 8.0)
        base_out = torch.nan_to_num(base_out, nan=0.0, posinf=8.0, neginf=-8.0)
        toks = x[..., self.norm_dim:].reshape(*x.shape[:-1], self.dyn_obs_slots, 12)
        toks = torch.nan_to_num(toks, nan=0.0, posinf=0.0, neginf=0.0)
        valid = toks[..., 11:12] > 0.5
        vel_known = toks[..., 10:11] > 0.5
        toks = torch.where(valid, toks, torch.zeros_like(toks))
        vel = torch.where(vel_known, toks[..., 3:6], torch.zeros_like(toks[..., 3:6]))
        toks = torch.cat([toks[..., :3], vel, toks[..., 6:]], dim=-1)
        toks_flat = toks.reshape(*x.shape[:-1], self.dyn_obs_slots * 12)
        return torch.cat([base_out, toks_flat], dim=-1)

    def _actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.actor_stem(x)
        for blk in self.actor_blocks:
            h = blk(h)
        return self.actor_head(self.actor_norm(h))

    def _critic_raw(self, x: torch.Tensor) -> torch.Tensor:
        h = self.critic_stem(x)
        for blk in self.critic_blocks:
            h = blk(h)
        h = self.critic_norm(h)
        if self.twin_critic:
            v_s = self.critic_head_short(h)
            v_l = self.critic_head_long(h)
            if is_hl_gauss_loss(self.critic_loss):
                return torch.stack([v_s, v_l], dim=-2).float()  # [..., 2, bins]
            return torch.cat([v_s, v_l], dim=-1).float()  # [..., 2]
        out = self.critic_head(h).float()
        return out if is_hl_gauss_loss(self.critic_loss) else out.squeeze(-1)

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
            if self.twin_critic:
                logits = raw_out.reshape(*raw_out.shape[:-2], 2, self.critic_bins).float()
            else:
                logits = raw_out.reshape(*raw_out.shape[:-1], self.critic_bins).float()
            val = (logits.softmax(-1) * self.critic_centers).sum(-1)
            if is_popart_hl_gauss_loss(self.critic_loss):
                return self.critic_popart_mean + self.critic_popart_std * val
            return val
        return raw_out.float()

    def critic_loss_from_logits(self, raw_out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            if self.twin_critic:
                logits = raw_out.reshape(*raw_out.shape[:-2], 2, self.critic_bins).float()
            else:
                logits = raw_out.reshape(*raw_out.shape[:-1], self.critic_bins).float()
            t = targets.float()
            if is_popart_hl_gauss_loss(self.critic_loss):
                t = (t - self.critic_popart_mean) / self.critic_popart_std.clamp_min(1e-2)
            target_probs = hl_gauss_probs(t, self.critic_edges, self.critic_sigma)
            log_probs = logits.log_softmax(-1)
            return -(target_probs * log_probs).sum(-1).mean()
        return 0.5 * (raw_out.float() - targets.float()).pow(2).mean()

    def critic_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self._critic_raw(self.norm(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_value_from_logits(self._critic_raw(self.norm(obs)))

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm(obs)
        logits = self._actor_logits(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p.float(), dim=-1) for p in parts]
        if deterministic:
            actions = [lp.argmax(-1) for lp in logps]
        else:
            actions = [
                (lp - torch.empty_like(lp).exponential_().clamp_min(1e-20).log()).argmax(-1)
                for lp in logps
            ]
        logp = sum(lp.gather(-1, a.unsqueeze(-1)).squeeze(-1) for lp, a in zip(logps, actions))
        values = self.critic_value_from_logits(self._critic_raw(x))
        return torch.stack(actions, -1), logp, values

    def evaluate_with_critic_logits(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm(obs)
        logits = self._actor_logits(x)
        parts = logits.split(self.heads, dim=-1)
        logps = [torch.log_softmax(p.float(), dim=-1) for p in parts]
        logp = sum(lp.gather(-1, action[:, i : i + 1]).squeeze(-1) for i, lp in enumerate(logps))
        entropy = sum(-(lp.exp() * lp).sum(-1) for lp in logps)
        critic_out = self._critic_raw(x)
        return logp, entropy, critic_out

    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logp, entropy, critic_out = self.evaluate_with_critic_logits(obs, action)
        return logp, entropy, self.critic_value_from_logits(critic_out)
