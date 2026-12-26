"""Temporal Sliding-Window + Multi-Scale Route Encoder + Asymmetric Twin-Gamma ResMLP Policy for KartSim RL.

Designed for large-VRAM CUDA GPUs (H100 / A100) to solve:
1. Partial observability & lack of acceleration/timer memory via a K-step causal sliding window.
2. Myopia & greedy corner-cutting via Twin-Gamma Critic [V_short, V_long] + extended 12-gate lookahead.
3. Human-learnable fingering via exact per-key release-to-repress cooldown Action Masking (>= 0.160s game time).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

try:
    import warp as _wp
except ImportError:
    _wp = None
_wp_pro_ready = False
_wp_pro_disabled = False
_wp_pro_verified_ops: set[str] = set()
_WP_FIRST_LAUNCH_ERRORS = (RuntimeError, TypeError, AttributeError, ValueError)
_WP_FAILED = object()


def _disable_wp_pro(op: str, exc: BaseException) -> None:
    global _wp_pro_disabled
    if not _wp_pro_disabled:
        _wp_pro_disabled = True
        print(
            f"[pro_model] Warp disabled at {op}; falling back to PyTorch ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )


def _wp_call_first_pro(op: str, fn):
    try:
        out = fn()
        _wp_pro_verified_ops.add(op)
        return out
    except torch.OutOfMemoryError:
        raise
    except _WP_FIRST_LAUNCH_ERRORS as exc:
        _disable_wp_pro(op, exc)
        return _WP_FAILED


def _ensure_wp_pro() -> bool:
    global _wp_pro_ready, _wp_pro_disabled
    if _wp is None or _wp_pro_disabled:
        return False
    if _wp_pro_ready:
        return True
    try:
        _wp.init()
        _wp_pro_ready = True
        return True
    except Exception as exc:
        _disable_wp_pro("init", exc)
        return False


if _wp is not None:
    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int bid = blockIdx.x;
        const int bdim = blockDim.x;
        const int gdim = gridDim.x;
        const float* base = (const float*)targets.data;

        double local_cnt[16];
        double local_sum[16];
        double local_sum2[16];
        for (int h = 0; h < H; ++h) {
            local_cnt[h] = 0.0;
            local_sum[h] = 0.0;
            local_sum2[h] = 0.0;
        }

        const long long stride = (long long)gdim * bdim;
        for (long long r = (long long)bid * bdim + tid; r < (long long)N; r += stride) {
            const long long row_off = r * row_stride;
            for (int h = 0; h < H; ++h) {
                float v = __ldg(&base[row_off + h]);
                if (isfinite(v)) {
                    double vd = (double)v;
                    local_cnt[h] += 1.0;
                    local_sum[h] += vd;
                    local_sum2[h] += vd * vd;
                }
            }
        }

        __shared__ double smem[256];
        const int lane = tid & 31;
        const int warp_id = tid >> 5;
        const int nwarps = bdim >> 5;

        for (int h = 0; h < H; ++h) {
            double c = local_cnt[h];
            double s = local_sum[h];
            double q = local_sum2[h];
            for (int offset = 16; offset > 0; offset >>= 1) {
                c += __shfl_down_sync(0xffffffffu, c, offset);
                s += __shfl_down_sync(0xffffffffu, s, offset);
                q += __shfl_down_sync(0xffffffffu, q, offset);
            }
            if (lane == 0) {
                smem[warp_id] = c;
                smem[32 + warp_id] = s;
                smem[64 + warp_id] = q;
            }
            __syncthreads();
            if (tid == 0) {
                double bc = 0.0, bs = 0.0, bq = 0.0;
                for (int w = 0; w < nwarps; ++w) {
                    bc += smem[w];
                    bs += smem[32 + w];
                    bq += smem[64 + w];
                }
                const long long out_idx = (long long)bid * H + h;
                part_cnt[out_idx] = bc;
                part_sum[out_idx] = bs;
                part_sum2[out_idx] = bq;
            }
            __syncthreads();
        }
    """)
    def _popart_moments_impl(
        targets: _wp.array(dtype=float),
        N: int,
        H: int,
        row_stride: int,
        part_cnt: _wp.array(dtype=_wp.float64),
        part_sum: _wp.array(dtype=_wp.float64),
        part_sum2: _wp.array(dtype=_wp.float64),
    ): ...

    @_wp.kernel
    def _popart_moments_kernel(
        targets: _wp.array(dtype=float),
        N: int,
        H: int,
        row_stride: int,
        part_cnt: _wp.array(dtype=_wp.float64),
        part_sum: _wp.array(dtype=_wp.float64),
        part_sum2: _wp.array(dtype=_wp.float64),
    ):
        _popart_moments_impl(targets, N, H, row_stride, part_cnt, part_sum, part_sum2)

    @_wp.func_native("""
        const int h = threadIdx.x;
        const int active = (h < H);
        double raw_cnt = 0.0, sum_t = 0.0, sum_t2 = 0.0;
        if (active) {
            for (int b = 0; b < G; ++b) {
                const long long idx = (long long)b * H + h;
                raw_cnt += part_cnt[idx];
                sum_t += part_sum[idx];
                sum_t2 += part_sum2[idx];
            }
        }
        const int has_valid = active ? (raw_cnt > 0.0) : 1;
        const int all_valid = __syncthreads_and(has_valid);

        const double n_cur_raw = (double)updates_buf[0];
        const double n_cur = n_cur_raw < 0.0 ? 0.0 : n_cur_raw;
        double beta_eff = 1.0 / (n_cur + 1.0);
        if (beta_eff < (double)beta) beta_eff = (double)beta;
        if (beta_eff > 1.0) beta_eff = 1.0;

        if (active) {
            const double cnt = raw_cnt > 1.0 ? raw_cnt : 1.0;
            const double batch_mean = sum_t / cnt;
            const double batch_nu = sum_t2 / cnt;
            const double prev_mean = (double)mean_buf[h];
            const double prev_nu = (double)nu_buf[h];
            const double min_sd = (double)min_std;
            const double min_var = min_sd * min_sd;
            const double next_mean = (1.0 - beta_eff) * prev_mean + beta_eff * batch_mean;
            const double next_nu = (1.0 - beta_eff) * prev_nu + beta_eff * batch_nu;
            double var_est = next_nu - next_mean * next_mean;
            if (var_est < min_var) var_est = min_var;
            double next_std = sqrt(var_est);
            if (next_std < min_sd) next_std = min_sd;
            double prev_std = (double)std_buf[h];
            if (prev_std < min_sd) prev_std = min_sd;

            const double mu_out = (raw_cnt > 0.0) ? next_mean : prev_mean;
            const double nu_out = (raw_cnt > 0.0) ? next_nu : prev_nu;
            const double sd_out = (raw_cnt > 0.0) ? next_std : prev_std;

            mean_buf[h] = (float)mu_out;
            nu_buf[h] = (float)nu_out;
            std_buf[h] = (float)sd_out;
            out_mu64[h] = mu_out;
            out_sd64[h] = sd_out < min_sd ? min_sd : sd_out;
            out_cnt64[h] = raw_cnt;
        }
        __syncthreads();
        if (h == 0 && all_valid) {
            updates_buf[0] = (float)(n_cur + 1.0);
        }
    """)
    def _popart_combine_impl(
        G: int,
        H: int,
        beta: float,
        min_std: float,
        part_cnt: _wp.array(dtype=_wp.float64),
        part_sum: _wp.array(dtype=_wp.float64),
        part_sum2: _wp.array(dtype=_wp.float64),
        mean_buf: _wp.array(dtype=float),
        nu_buf: _wp.array(dtype=float),
        std_buf: _wp.array(dtype=float),
        updates_buf: _wp.array(dtype=float),
        out_mu64: _wp.array(dtype=_wp.float64),
        out_sd64: _wp.array(dtype=_wp.float64),
        out_cnt64: _wp.array(dtype=_wp.float64),
    ): ...

    @_wp.kernel
    def _popart_combine_kernel(
        G: int,
        H: int,
        beta: float,
        min_std: float,
        part_cnt: _wp.array(dtype=_wp.float64),
        part_sum: _wp.array(dtype=_wp.float64),
        part_sum2: _wp.array(dtype=_wp.float64),
        mean_buf: _wp.array(dtype=float),
        nu_buf: _wp.array(dtype=float),
        std_buf: _wp.array(dtype=float),
        updates_buf: _wp.array(dtype=float),
        out_mu64: _wp.array(dtype=_wp.float64),
        out_sd64: _wp.array(dtype=_wp.float64),
        out_cnt64: _wp.array(dtype=_wp.float64),
    ):
        _popart_combine_impl(
            G, H, beta, min_std, part_cnt, part_sum, part_sum2,
            mean_buf, nu_buf, std_buf, updates_buf, out_mu64, out_sd64, out_cnt64,
        )

    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int bid = blockIdx.x;
        const int bdim = blockDim.x;
        const int gdim = gridDim.x;
        const float* base = (const float*)targets.data;
        const double lo = (double)edges[0];
        const double hi = (double)edges[num_edges - 1];

        double mu[16];
        double sd[16];
        double local_clip[16];
        for (int h = 0; h < H; ++h) {
            mu[h] = mu64[h];
            sd[h] = sd64[h];
            local_clip[h] = 0.0;
        }

        const long long stride = (long long)gdim * bdim;
        for (long long r = (long long)bid * bdim + tid; r < (long long)N; r += stride) {
            const long long row_off = r * row_stride;
            for (int h = 0; h < H; ++h) {
                float v = __ldg(&base[row_off + h]);
                if (isfinite(v)) {
                    double z = ((double)v - mu[h]) / sd[h];
                    if (z < lo || z > hi) local_clip[h] += 1.0;
                }
            }
        }

        __shared__ double smem[64];
        const int lane = tid & 31;
        const int warp_id = tid >> 5;
        const int nwarps = bdim >> 5;

        for (int h = 0; h < H; ++h) {
            double c = local_clip[h];
            for (int offset = 16; offset > 0; offset >>= 1) {
                c += __shfl_down_sync(0xffffffffu, c, offset);
            }
            if (lane == 0) smem[warp_id] = c;
            __syncthreads();
            if (tid == 0) {
                double bc = 0.0;
                for (int w = 0; w < nwarps; ++w) bc += smem[w];
                part_clip[(long long)bid * H + h] = bc;
            }
            __syncthreads();
        }
    """)
    def _popart_clip_impl(
        targets: _wp.array(dtype=float),
        edges: _wp.array(dtype=float),
        num_edges: int,
        N: int,
        H: int,
        row_stride: int,
        mu64: _wp.array(dtype=_wp.float64),
        sd64: _wp.array(dtype=_wp.float64),
        part_clip: _wp.array(dtype=_wp.float64),
    ): ...

    @_wp.kernel
    def _popart_clip_kernel(
        targets: _wp.array(dtype=float),
        edges: _wp.array(dtype=float),
        num_edges: int,
        N: int,
        H: int,
        row_stride: int,
        mu64: _wp.array(dtype=_wp.float64),
        sd64: _wp.array(dtype=_wp.float64),
        part_clip: _wp.array(dtype=_wp.float64),
    ):
        _popart_clip_impl(targets, edges, num_edges, N, H, row_stride, mu64, sd64, part_clip)

    @_wp.func_native("""
        const int h = threadIdx.x;
        if (h < H) {
            double raw_cnt = cnt64[h];
            if (raw_cnt > 0.0) {
                double clipped = 0.0;
                for (int b = 0; b < G; ++b) {
                    clipped += part_clip[(long long)b * H + h];
                }
                clip_rate[h] = (float)clipped / (float)raw_cnt;
            } else {
                clip_rate[h] = 0.0f;
            }
        }
    """)
    def _popart_clip_reduce_impl(
        G: int,
        H: int,
        cnt64: _wp.array(dtype=_wp.float64),
        part_clip: _wp.array(dtype=_wp.float64),
        clip_rate: _wp.array(dtype=float),
    ): ...

    @_wp.kernel
    def _popart_clip_reduce_kernel(
        G: int,
        H: int,
        cnt64: _wp.array(dtype=_wp.float64),
        part_clip: _wp.array(dtype=_wp.float64),
        clip_rate: _wp.array(dtype=float),
    ):
        _popart_clip_reduce_impl(G, H, cnt64, part_clip, clip_rate)

from action_space import HEADS

PRO_OBS_DIM = 137
# Dynamic vehicle + key-held + key-cooldown + boost-window features tracked across the K-step sliding window:
DYN_INDICES = [*range(0, 33), *range(82, 102)]  # 53 channels
DYN_DIM = len(DYN_INDICES)
DEFAULT_WINDOW = 16

# Indices of the 7 physical-key remaining cooldown ratios in PRO_OBS_DIM (matches KEY_ORDER in kartenv.ts):
# [up(89), down(90), left(91), right(92), drift(93), boost(94), exceed(95)]
CD_UP = 89
CD_DOWN = 90
CD_LEFT = 91
CD_RIGHT = 92
CD_DRIFT = 93
CD_BOOST = 94
CD_EXCEED = 95


def build_valid_logit_mask(raw_obs: torch.Tensor, heads: Sequence[int] = HEADS) -> torch.Tensor:
    """Build exact [..., sum(heads)] boolean mask of legal choices from per-key cooldown ratios in raw_obs.

    Each of the 7 physical keys is locked ONLY while released and cooling down (raw_obs[..., cd_idx] > 1e-5).
    Choice 0 ('none' / 'off') of every head is always True, guaranteeing a well-defined categorical distribution.
    """
    if raw_obs.shape[-1] < 96:
        return torch.ones((*raw_obs.shape[:-1], sum(heads)), dtype=torch.bool, device=raw_obs.device)

    cd = raw_obs[..., 89:96] > 1e-5
    allow_up = ~cd[..., 0]
    allow_down = ~cd[..., 1]
    allow_left = ~cd[..., 2]
    allow_right = ~cd[..., 3]
    allow_drift = ~cd[..., 4]
    allow_boost = ~cd[..., 5]
    allow_exceed = ~cd[..., 6]
    always = torch.ones_like(allow_up)

    if heads[0] == 4:
        steer_mask = torch.stack([always, allow_left, allow_right, allow_left & allow_right], dim=-1)
    else:
        steer_mask = torch.stack([always, allow_left, allow_right], dim=-1)
    accel_mask = torch.stack([always, allow_up, allow_down], dim=-1)
    drift_mask = torch.stack([always, allow_drift], dim=-1)
    boost_mask = torch.stack([always, allow_boost], dim=-1)
    exceed_mask = torch.stack([always, allow_exceed], dim=-1)
    return torch.cat([steer_mask, accel_mask, drift_mask, boost_mask, exceed_mask], dim=-1)


class HistoryWindowBuffer:
    """Episode-aware K-step sliding window over dynamic vehicle & key-cooldown observations."""

    def __init__(self, num_envs: int, window: int = DEFAULT_WINDOW, device: torch.device | str = "cpu"):
        self.num_envs = num_envs
        self.window = window
        self.device = torch.device(device)
        self.dyn_idx = torch.tensor(DYN_INDICES, dtype=torch.long, device=self.device)
        self.buf = torch.zeros((num_envs, window, DYN_DIM), dtype=torch.float32, device=self.device)

    def to(self, device: torch.device | str) -> "HistoryWindowBuffer":
        self.device = torch.device(device)
        self.dyn_idx = self.dyn_idx.to(self.device)
        self.buf = self.buf.to(self.device)
        return self

    def reset_all(self, raw_obs: torch.Tensor) -> torch.Tensor:
        dyn = raw_obs.to(self.device).index_select(-1, self.dyn_idx)
        self.buf.copy_(dyn.unsqueeze(1).expand(self.num_envs, self.window, DYN_DIM))
        return self.buf

    def step(self, raw_obs: torch.Tensor, done_mask: torch.Tensor | None = None,
             env_slice: slice | None = None) -> torch.Tensor:
        """Advance window for all envs (or a pipeline slice), resetting history cleanly where done_mask is True."""
        sl = slice(None) if env_slice is None else env_slice
        dyn = raw_obs.to(self.device).index_select(-1, self.dyn_idx)
        cur = self.buf[sl]
        rolled = torch.cat([cur[:, 1:, :], dyn.unsqueeze(1)], dim=1)
        if done_mask is not None:
            rst = (done_mask.to(self.device) != 0).view(-1, 1, 1)
            fresh = dyn.unsqueeze(1).expand_as(rolled)
            rolled = torch.where(rst, fresh, rolled)
        self.buf[sl] = rolled
        return self.buf[sl]


class ResMLPBlock(nn.Module):
    """Pre-LayerNorm SiLU residual MLP block (SimBa-style) to prevent plasticity loss in long RL runs."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)
        nn.init.orthogonal_(self.fc1.weight, 2 ** 0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, 0.2)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class SpatioTemporalEncoder(nn.Module):
    """Encodes K-step dynamic history + 12 multi-scale lookahead gates + current instantaneous state."""

    def __init__(self, obs_dim: int, window: int = DEFAULT_WINDOW, out_dim: int = 512, num_blocks: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.window = window
        self.temporal = nn.Sequential(
            nn.Conv1d(DYN_DIM, 128, kernel_size=3),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, dilation=2),
            nn.SiLU(),
            nn.Conv1d(128, 128, kernel_size=3, dilation=2),
            nn.SiLU(),
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(128 * 3, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.route_conv = nn.Sequential(
            nn.Conv1d(5, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.route_proj = nn.Sequential(
            nn.Linear(12 * 64, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        fused_in = 192 + 160 + obs_dim
        self.stem = nn.Sequential(
            nn.Linear(fused_in, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResMLPBlock(out_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(out_dim)

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, norm_obs: torch.Tensor, norm_win: torch.Tensor) -> torch.Tensor:
        # 1. Causal sliding-window branch: [N, K=16, 53] -> [N, 53, 16] -> [N, 128, 6]
        t_feat = self.temporal(norm_win.transpose(1, 2))
        t_summary = torch.cat([t_feat[:, :, -1], t_feat[:, :, -3], t_feat.mean(dim=-1)], dim=-1)
        t_emb = self.temporal_proj(t_summary)

        # 2. Multi-scale 12-gate route geometry branch: near 5 gates [33:58] + far 7 gates [102:137]
        near_gates = norm_obs[:, 33:58].view(-1, 5, 5)
        far_gates = norm_obs[:, 102:137].view(-1, 7, 5)
        gates = torch.cat([near_gates, far_gates], dim=1).transpose(1, 2)  # [N, 5, 12]
        r_feat = self.route_conv(gates).flatten(1)
        r_emb = self.route_proj(r_feat)

        # 3. Fusion + Residual trunk
        h = self.stem(torch.cat([t_emb, r_emb, norm_obs], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


CRITIC_LOSS_MODES = ("mse", "hl_gauss", "hl_gauss_popart")
DEFAULT_CRITIC_POPART_BETA = 0.005


def is_hl_gauss_loss(mode: str | None) -> bool:
    return str(mode or "") in ("hl_gauss", "hl_gauss_popart")


def is_popart_hl_gauss_loss(mode: str | None) -> bool:
    return str(mode or "") == "hl_gauss_popart"


def default_hl_gauss_support(critic_loss: str | None) -> tuple[float, float]:
    """Default HL-Gauss support bounds: [-5, 5] (±5σ) for PopArt-coupled, [-10, 10] for fixed."""
    if is_popart_hl_gauss_loss(critic_loss):
        return (-5.0, 5.0)
    return (-10.0, 10.0)


POPART_BUFFER_KEYS = (
    "critic_popart_mean",
    "critic_popart_nu",
    "critic_popart_std",
    "critic_popart_updates",
    "critic_popart_initialized",
)

POPART_RESET_MODES = ("auto", "stats", "full", "keep")
POPART_RESET_MAJOR_KEYS = (
    "gauge_reward",
    "map",
    "laps",
    "repeat",
    "gamma",
    "finish_aware",
    "flying_start",
    "episode_steps",
    "ksv_time_reward",
    "ksv_route_reward",
)
POPART_RESET_MINOR_KEYS = (
    "wall_penalty",
    "wall_speed_penalty",
    "mini_boost_reward",
    "low_speed_exceed_reward",
    "shortcut_reward",
    "shortcut_penalty",
    "local_wall_penalty",
    "local_section_start",
    "local_section_end",
    "link_reward",
)


def _format_popart_diff_value(val: object) -> str:
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def _popart_values_equal(key: str, old: object, new: object) -> bool:
    if key == "map":
        return str(old or "").strip().lower() == str(new or "").strip().lower()
    if isinstance(old, bool) or isinstance(new, bool):
        return bool(old) == bool(new)
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return math.isclose(float(old), float(new), rel_tol=1e-6, abs_tol=1e-6)
    return old == new


def resolve_popart_reset(
    requested_mode: str | None,
    ckpt_args: dict | None,
    cur_args: dict | None,
) -> tuple[str, list[str]]:
    """Determine effective PopArt reset mode ('keep', 'stats', or 'full') and changed-key reasons on --init."""
    mode = str(requested_mode or "auto").strip() or "auto"
    if mode not in POPART_RESET_MODES:
        raise ValueError(f"unsupported critic_popart_reset: {mode}")

    major_diffs: list[str] = []
    minor_diffs: list[str] = []
    if isinstance(ckpt_args, dict) and isinstance(cur_args, dict):
        for key in POPART_RESET_MAJOR_KEYS:
            if key not in ckpt_args or key not in cur_args:
                continue
            old_v, new_v = ckpt_args[key], cur_args[key]
            if old_v is None or new_v is None:
                continue
            if not _popart_values_equal(key, old_v, new_v):
                major_diffs.append(f"{key} {_format_popart_diff_value(old_v)}->{_format_popart_diff_value(new_v)}")
        for key in POPART_RESET_MINOR_KEYS:
            if key not in ckpt_args or key not in cur_args:
                continue
            old_v, new_v = ckpt_args[key], cur_args[key]
            if old_v is None or new_v is None:
                continue
            if not _popart_values_equal(key, old_v, new_v):
                minor_diffs.append(f"{key} {_format_popart_diff_value(old_v)}->{_format_popart_diff_value(new_v)}")

    reasons = [*major_diffs, *minor_diffs]
    if mode in ("stats", "full", "keep"):
        return mode, reasons
    if major_diffs:
        return "full", reasons
    if minor_diffs:
        return "stats", reasons
    return "keep", []


def update_popart_stats(
    mean_buf: torch.Tensor,
    nu_buf: torch.Tensor,
    std_buf: torch.Tensor,
    updates_buf: torch.Tensor,
    targets: torch.Tensor,
    beta: float = DEFAULT_CRITIC_POPART_BETA,
    min_std: float = 1e-2,
    edges: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-sync 2nd-moment EMA update for PopArt-coupled HL-Gauss return mean/std.

    Computes float64 batch moments (E[G], E[G^2]) with adaptive early step size
    beta_eff = max(beta, 1 / (n + 1)) so n=0 cold-starts immediately, early rounds
    track like a cumulative average, and later rounds decay smoothly at `beta`.
    Returns z-space clipping rate tensor (scalar or [heads]) when `edges` is given.
    """
    with torch.no_grad():
        is_scalar = mean_buf.ndim == 0
        if is_scalar:
            t_flat = targets.detach().reshape(-1)
            stat_shape: tuple[int, ...] = ()
        else:
            heads = int(mean_buf.shape[0])
            t_flat = targets.detach().reshape(-1, heads)
            stat_shape = (heads,)
        dev = t_flat.device
        n_rows = int(t_flat.shape[0])
        heads_cnt = 1 if is_scalar else int(stat_shape[0])
        use_wp = (
            n_rows > 0
            and heads_cnt <= 16
            and t_flat.is_cuda
            and t_flat.dtype == torch.float32
            and t_flat.is_contiguous()
            and mean_buf.is_cuda
            and nu_buf.is_cuda
            and std_buf.is_cuda
            and updates_buf.is_cuda
            and mean_buf.device == dev
            and nu_buf.device == dev
            and std_buf.device == dev
            and updates_buf.device == dev
            and mean_buf.dtype == torch.float32
            and nu_buf.dtype == torch.float32
            and std_buf.dtype == torch.float32
            and updates_buf.dtype == torch.float32
            and mean_buf.is_contiguous()
            and nu_buf.is_contiguous()
            and std_buf.is_contiguous()
            and updates_buf.is_contiguous()
            and (
                edges is None
                or (
                    edges.is_cuda
                    and edges.device == dev
                    and edges.dtype == torch.float32
                    and edges.is_contiguous()
                    and edges.numel() >= 2
                )
            )
            and _ensure_wp_pro()
        )
        if use_wp:
            wp_dev = f"cuda:{dev.index or 0}"
            bdim = 256
            grid = min(512, max(1, (n_rows + bdim - 1) // bdim))
            part_cnt = torch.empty(grid * heads_cnt, dtype=torch.float64, device=dev)
            part_sum = torch.empty(grid * heads_cnt, dtype=torch.float64, device=dev)
            part_sum2 = torch.empty(grid * heads_cnt, dtype=torch.float64, device=dev)
            out_mu64 = torch.empty(heads_cnt, dtype=torch.float64, device=dev)
            out_sd64 = torch.empty(heads_cnt, dtype=torch.float64, device=dev)
            out_cnt64 = torch.empty(heads_cnt, dtype=torch.float64, device=dev)
            row_stride = 1 if is_scalar else heads_cnt
            t_1d = t_flat.reshape(-1)
            b_clamped = float(max(1e-5, min(1.0, beta)))
            min_sd = float(min_std)
            wp_ok = False
            wp_stream = None
            wp_t = None

            def _launch_popart_update() -> tuple:
                s = _wp.stream_from_torch(torch.cuda.current_stream(dev))
                wt = _wp.from_torch(t_1d, requires_grad=False)
                _wp.launch(
                    _popart_moments_kernel,
                    dim=grid * bdim,
                    block_dim=bdim,
                    inputs=[
                        wt,
                        n_rows,
                        heads_cnt,
                        row_stride,
                        _wp.from_torch(part_cnt, requires_grad=False),
                        _wp.from_torch(part_sum, requires_grad=False),
                        _wp.from_torch(part_sum2, requires_grad=False),
                    ],
                    device=wp_dev,
                    stream=s,
                )
                _wp.launch(
                    _popart_combine_kernel,
                    dim=32,
                    block_dim=32,
                    inputs=[
                        grid,
                        heads_cnt,
                        b_clamped,
                        min_sd,
                        _wp.from_torch(part_cnt, requires_grad=False),
                        _wp.from_torch(part_sum, requires_grad=False),
                        _wp.from_torch(part_sum2, requires_grad=False),
                        _wp.from_torch(mean_buf.reshape(-1), requires_grad=False),
                        _wp.from_torch(nu_buf.reshape(-1), requires_grad=False),
                        _wp.from_torch(std_buf.reshape(-1), requires_grad=False),
                        _wp.from_torch(updates_buf.reshape(1), requires_grad=False),
                        _wp.from_torch(out_mu64, requires_grad=False),
                        _wp.from_torch(out_sd64, requires_grad=False),
                        _wp.from_torch(out_cnt64, requires_grad=False),
                    ],
                    device=wp_dev,
                    stream=s,
                )
                return s, wt

            wp_res = (
                _launch_popart_update()
                if "popart_update" in _wp_pro_verified_ops
                else _wp_call_first_pro("popart_update", _launch_popart_update)
            )
            if wp_res is not _WP_FAILED:
                wp_stream, wp_t = wp_res
                if edges is None:
                    return None
                part_clip = torch.empty(grid * heads_cnt, dtype=torch.float64, device=dev)
                clip_rate = torch.empty(heads_cnt, dtype=torch.float32, device=dev)

                def _launch_popart_clip() -> None:
                    _wp.launch(
                        _popart_clip_kernel,
                        dim=grid * bdim,
                        block_dim=bdim,
                        inputs=[
                            wp_t,
                            _wp.from_torch(edges, requires_grad=False),
                            int(edges.numel()),
                            n_rows,
                            heads_cnt,
                            row_stride,
                            _wp.from_torch(out_mu64, requires_grad=False),
                            _wp.from_torch(out_sd64, requires_grad=False),
                            _wp.from_torch(part_clip, requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )
                    _wp.launch(
                        _popart_clip_reduce_kernel,
                        dim=32,
                        block_dim=32,
                        inputs=[
                            grid,
                            heads_cnt,
                            _wp.from_torch(out_cnt64, requires_grad=False),
                            _wp.from_torch(part_clip, requires_grad=False),
                            _wp.from_torch(clip_rate, requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )

                clip_res = (
                    _launch_popart_clip()
                    if "popart_clip" in _wp_pro_verified_ops
                    else _wp_call_first_pro("popart_clip", _launch_popart_clip)
                )
                if clip_res is not _WP_FAILED:
                    return clip_rate.reshape(()) if is_scalar else clip_rate
                mean_out = mean_buf.to(torch.float64)
                std_out = std_buf.to(torch.float64).clamp_min(min_sd)
                raw_cnt = torch.zeros(stat_shape, dtype=torch.float64, device=dev)
                wp_updated = True
            else:
                wp_updated = False
        else:
            wp_updated = False

        chunk_size = 262144
        if not wp_updated:
            raw_cnt = torch.zeros(stat_shape, dtype=torch.float64, device=dev)
            sum_t = torch.zeros(stat_shape, dtype=torch.float64, device=dev)
            sum_t2 = torch.zeros(stat_shape, dtype=torch.float64, device=dev)
            for s0 in range(0, n_rows, chunk_size):
                tc = t_flat[s0 : s0 + chunk_size].to(torch.float64)
                vc = torch.isfinite(tc)
                sc = torch.where(vc, tc, torch.zeros_like(tc))
                raw_cnt += vc.sum() if is_scalar else vc.sum(dim=0)
                sum_t += sc.sum() if is_scalar else sc.sum(dim=0)
                sum_t2 += (sc * sc).sum() if is_scalar else (sc * sc).sum(dim=0)
            has_valid = raw_cnt > 0
            all_valid = has_valid if is_scalar else has_valid.all()
            cnt = raw_cnt.clamp_min(1.0)
            batch_mean = sum_t / cnt
            batch_nu = sum_t2 / cnt

            b = float(max(1e-5, min(1.0, beta)))
            min_sd = float(min_std)
            min_var = min_sd * min_sd
            n_cur = updates_buf.to(torch.float64).clamp_min(0.0)
            beta_eff = torch.clamp(1.0 / (n_cur + 1.0), min=b, max=1.0)

            prev_mean = mean_buf.to(torch.float64)
            prev_nu = nu_buf.to(torch.float64)
            next_mean = (1.0 - beta_eff) * prev_mean + beta_eff * batch_mean
            next_nu = (1.0 - beta_eff) * prev_nu + beta_eff * batch_nu
            next_std = (next_nu - next_mean * next_mean).clamp_min(min_var).sqrt().clamp_min(min_sd)

            mean_out = torch.where(has_valid, next_mean, prev_mean)
            nu_out = torch.where(has_valid, next_nu, prev_nu)
            std_out = torch.where(has_valid, next_std, std_buf.to(torch.float64).clamp_min(min_sd))

            mean_buf.copy_(mean_out.to(mean_buf.dtype))
            nu_buf.copy_(nu_out.to(nu_buf.dtype))
            std_buf.copy_(std_out.to(std_buf.dtype))
            updates_buf.copy_(torch.where(all_valid, (n_cur + 1.0).to(updates_buf.dtype), updates_buf))

        if edges is not None:
            lo = edges[0].to(torch.float64)
            hi = edges[-1].to(torch.float64)
            clipped_cnt = torch.zeros(stat_shape, dtype=torch.float64, device=dev)
            mu_c = mean_out if is_scalar else mean_out.unsqueeze(0)
            sd_c = std_out.clamp_min(min_sd)
            sd_c = sd_c if is_scalar else sd_c.unsqueeze(0)
            for s0 in range(0, n_rows, chunk_size):
                tc = t_flat[s0 : s0 + chunk_size].to(torch.float64)
                vc = torch.isfinite(tc)
                sc = torch.where(vc, tc, torch.zeros_like(tc))
                z = (sc - mu_c) / sd_c
                cc = vc & ((z < lo) | (z > hi))
                if wp_updated:
                    raw_cnt += vc.sum() if is_scalar else vc.sum(dim=0)
                clipped_cnt += cc.sum() if is_scalar else cc.sum(dim=0)
            if wp_updated:
                has_valid = raw_cnt > 0
                cnt = raw_cnt.clamp_min(1.0)
            clip_rate = clipped_cnt.to(torch.float32) / cnt.to(torch.float32)
            return torch.where(has_valid, clip_rate, torch.zeros_like(clip_rate))
        return None


def migrate_popart_state_dict(weights: dict, target: dict) -> dict:
    """Upgrade legacy v1 PopArt buffers (initialized) to v2 (nu, updates) in-memory."""
    if (
        "critic_popart_mean" in target
        and "critic_popart_nu" in target
        and "critic_popart_updates" in target
        and "critic_popart_mean" in weights
        and "critic_popart_std" in weights
        and "critic_popart_nu" not in weights
    ):
        migrated = dict(weights)
        mu = migrated["critic_popart_mean"].detach().to(torch.float64)
        sd = migrated["critic_popart_std"].detach().to(torch.float64).clamp_min(1e-2)
        migrated["critic_popart_nu"] = (mu * mu + sd * sd).to(target["critic_popart_nu"].dtype)
        init_t = migrated.pop("critic_popart_initialized", None)
        if "critic_popart_updates" not in migrated:
            upd_val = 1.0 if (init_t is not None and float(init_t.detach().float().item()) > 0.5) else 0.0
            migrated["critic_popart_updates"] = torch.tensor(upd_val, dtype=target["critic_popart_updates"].dtype)
        return migrated
    return weights


def popart_diagnostics(policy: nn.Module, clip_rate: torch.Tensor | None = None) -> dict | None:
    """Extract CPU float diagnostics (mu, std, z_clip_rate, updates) for logging."""
    if not (
        is_popart_hl_gauss_loss(getattr(policy, "critic_loss", "mse"))
        and hasattr(policy, "critic_popart_mean")
        and hasattr(policy, "critic_popart_std")
    ):
        return None
    mu = policy.critic_popart_mean.detach().float().cpu().reshape(-1).tolist()
    sd = policy.critic_popart_std.detach().float().cpu().reshape(-1).tolist()
    cr_t = clip_rate if clip_rate is not None else getattr(policy, "_last_popart_clip_rate", None)
    cr = cr_t.detach().float().cpu().reshape(-1).tolist() if isinstance(cr_t, torch.Tensor) else None
    upd_t = getattr(policy, "critic_popart_updates", None)
    upd = int(round(float(upd_t.detach().float().cpu().item()))) if isinstance(upd_t, torch.Tensor) else None
    if len(mu) == 2:
        out = {
            "mu_short": round(mu[0], 4),
            "std_short": round(sd[0], 4),
            "mu_long": round(mu[1], 4),
            "std_long": round(sd[1], 4),
        }
        if cr is not None and len(cr) == 2:
            out["z_clip_short"] = round(cr[0], 6)
            out["z_clip_long"] = round(cr[1], 6)
    else:
        out = {
            "mu": round(mu[0], 4),
            "std": round(sd[0], 4),
        }
        if cr is not None and len(cr) >= 1:
            out["z_clip"] = round(cr[0], 6)
    if upd is not None:
        out["updates"] = upd
    return out


def format_popart_log(policy: nn.Module, clip_rate: torch.Tensor | None = None) -> str:
    """Format compact single-line PopArt diagnostic suffix for training logs."""
    d = popart_diagnostics(policy, clip_rate=clip_rate)
    if not d:
        return ""
    if "mu_short" in d:
        cs = f",zclip={d['z_clip_short']*100:.2f}%" if "z_clip_short" in d else ""
        cl = f",zclip={d['z_clip_long']*100:.2f}%" if "z_clip_long" in d else ""
        return (
            f" popartS(mu={d['mu_short']:.2f},std={d['std_short']:.2f}{cs})"
            f" popartL(mu={d['mu_long']:.2f},std={d['std_long']:.2f}{cl})"
        )
    c = f",zclip={d['z_clip']*100:.2f}%" if "z_clip" in d else ""
    return f" popart(mu={d['mu']:.2f},std={d['std']:.2f}{c})"


def hl_gauss_probs(targets: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """Project scalar targets onto categorical bin probabilities via Gaussian CDF (HL-Gauss)."""
    inv_denom = 1.0 / max(1e-6, math.sqrt(2.0) * float(sigma))
    y = targets.float().clamp(edges[0], edges[-1]).unsqueeze(-1) * inv_denom
    scaled_edges = edges.float() * inv_denom
    cdf = torch.special.erf(scaled_edges - y)
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(2e-8)


class ProPolicy(nn.Module):
    """Sliding-Window + Twin-Gamma Asymmetric Actor-Critic with Exact Cooldown Action Masking."""

    is_pro_policy = True

    def __init__(
        self,
        obs_dim: int = PRO_OBS_DIM,
        heads: Sequence[int] | None = None,
        window: int = DEFAULT_WINDOW,
        actor_dim: int = 512,
        critic_dim: int = 768,
        reverse_start: bool = False,
        critic_loss: str = "mse",
        critic_bins: int = 51,
        critic_vmin: float | None = None,
        critic_vmax: float | None = None,
        critic_sigma_ratio: float = 0.75,
    ):
        super().__init__()
        assert obs_dim == PRO_OBS_DIM, f"ProPolicy expects {PRO_OBS_DIM} obs dims, got {obs_dim}"
        if critic_loss not in CRITIC_LOSS_MODES:
            raise ValueError(f"unsupported critic_loss: {critic_loss}")
        self.obs_dim = obs_dim
        self.window = window
        self.heads = list(HEADS if heads is None else heads)
        self.critic_loss = critic_loss

        self.actor_body = SpatioTemporalEncoder(obs_dim, window=window, out_dim=actor_dim, num_blocks=2)
        self.actor_head = nn.Linear(actor_dim, sum(self.heads))
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0] + ([-4.6] if self.heads[0] == 4 else [])
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            self.actor_head.bias.copy_(
                torch.tensor(steer_bias + accel_bias + [0.75, -0.75, 0.5, -0.5, 0.75, -0.75])
            )

        # Asymmetric larger Twin-Gamma Critic: outputs [V_short, V_long] (scalar MSE or 2 x bins HL-Gauss)
        self.critic_body = SpatioTemporalEncoder(obs_dim, window=window, out_dim=critic_dim, num_blocks=3)
        if is_hl_gauss_loss(self.critic_loss):
            bins = max(2, int(critic_bins))
            def_vmin, def_vmax = default_hl_gauss_support(self.critic_loss)
            vmin = float(def_vmin if critic_vmin is None else critic_vmin)
            vmax = float(def_vmax if critic_vmax is None else critic_vmax)
            if vmax <= vmin:
                raise ValueError(f"critic_vmax ({vmax}) must exceed critic_vmin ({vmin})")
            self.critic_bins = bins
            self.critic_head = nn.Linear(critic_dim, 2 * bins)
            nn.init.orthogonal_(self.critic_head.weight, 0.01)
            nn.init.zeros_(self.critic_head.bias)
            edges = torch.linspace(vmin, vmax, bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("critic_edges", edges)
            self.register_buffer("critic_centers", centers)
            self.critic_sigma = max(1e-6, float(critic_sigma_ratio) * (vmax - vmin) / bins)
            if is_popart_hl_gauss_loss(self.critic_loss):
                self.register_buffer("critic_popart_mean", torch.zeros(2))
                self.register_buffer("critic_popart_nu", torch.ones(2))
                self.register_buffer("critic_popart_std", torch.ones(2))
                self.register_buffer("critic_popart_updates", torch.tensor(0.0))
                self._last_popart_clip_rate: torch.Tensor | None = None
        else:
            self.critic_bins = 1
            self.critic_head = nn.Linear(critic_dim, 2)
            nn.init.orthogonal_(self.critic_head.weight, 1.0)
            nn.init.zeros_(self.critic_head.bias)
            self.critic_sigma = 0.0

        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("dyn_idx", torch.tensor(DYN_INDICES, dtype=torch.long), persistent=False)

    def update_norm(self, obs: torch.Tensor) -> None:
        obs_f = obs.float()
        finite_mask = torch.isfinite(obs_f).all(dim=-1)
        if not bool(finite_mask.all().item()):
            obs_f = obs_f[finite_mask]
        count = obs_f.shape[0]
        if count == 0:
            return
        mean, var = obs_f.mean(0), obs_f.var(0, unbiased=False)
        if not (bool(torch.isfinite(mean).all().item()) and bool(torch.isfinite(var).all().item())):
            return
        delta, total = mean - self.obs_mean, self.obs_count + count
        self.obs_var.copy_(
            ((self.obs_var * self.obs_count + var * count + delta ** 2 * self.obs_count * count / total) / total).clamp(min=1e-4)
        )
        self.obs_mean.add_(delta * count / total)
        self.obs_count.copy_(total)

    def norm_obs_and_win(self, raw_obs: torch.Tensor, raw_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        std = self.obs_var.sqrt() + 1e-6
        n_obs = torch.nan_to_num(((raw_obs.float() - self.obs_mean) / std).clamp(-8.0, 8.0), nan=0.0, posinf=8.0, neginf=-8.0)
        dyn_mean = self.obs_mean.index_select(0, self.dyn_idx)
        dyn_std = std.index_select(0, self.dyn_idx)
        n_win = torch.nan_to_num(((raw_win.float() - dyn_mean) / dyn_std).clamp(-8.0, 8.0), nan=0.0, posinf=8.0, neginf=-8.0)
        return n_obs, n_win

    def masked_logits(self, raw_obs: torch.Tensor, norm_obs: torch.Tensor,
                      norm_win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid_mask = build_valid_logit_mask(raw_obs, self.heads)
        raw_logits = self.actor_head(self.actor_body(norm_obs, norm_win))
        masked = raw_logits.masked_fill(~valid_mask, -1e9)
        return masked, valid_mask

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
            logits = raw_out.reshape(*raw_out.shape[:-1], 2, self.critic_bins).float()
            val = (logits.softmax(-1) * self.critic_centers).sum(-1)
            if is_popart_hl_gauss_loss(self.critic_loss):
                return self.critic_popart_mean + self.critic_popart_std * val
            return val
        return raw_out.float()

    def critic_loss_from_logits(self, raw_out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            logits = raw_out.reshape(*raw_out.shape[:-1], 2, self.critic_bins).float()
            t = targets.float()
            if is_popart_hl_gauss_loss(self.critic_loss):
                t = (t - self.critic_popart_mean) / self.critic_popart_std.clamp_min(1e-2)
            target_probs = hl_gauss_probs(t, self.critic_edges, self.critic_sigma)
            log_probs = logits.log_softmax(-1)
            return -(target_probs * log_probs).sum(-1).mean()
        return 0.5 * (raw_out.float() - targets.float()).pow(2).mean()

    @torch.no_grad()
    def act(self, raw_obs: torch.Tensor, raw_win: torch.Tensor,
            deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_obs, n_win = self.norm_obs_and_win(raw_obs, raw_win)
        logits, _ = self.masked_logits(raw_obs, n_obs, n_win)
        actions = []
        logp = torch.zeros(raw_obs.shape[0], dtype=torch.float32, device=raw_obs.device)
        for part in logits.split(self.heads, dim=-1):
            log_probs = part.log_softmax(-1)
            if deterministic:
                choice = part.argmax(-1)
            else:
                gumbel = -torch.empty_like(log_probs).exponential_().log()
                choice = (log_probs + gumbel).argmax(-1)
            actions.append(choice)
            logp = logp + log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        values = self.critic_value_from_logits(self.critic_head(self.critic_body(n_obs, n_win)))  # [N, 2]
        return torch.stack(actions, dim=-1), logp, values

    @torch.no_grad()
    def value(self, raw_obs: torch.Tensor, raw_win: torch.Tensor) -> torch.Tensor:
        n_obs, n_win = self.norm_obs_and_win(raw_obs, raw_win)
        return self.critic_value_from_logits(self.critic_head(self.critic_body(n_obs, n_win)))  # [N, 2]

    def evaluate_with_critic_logits(self, raw_obs: torch.Tensor, raw_win: torch.Tensor,
                                    action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_obs, n_win = self.norm_obs_and_win(raw_obs, raw_win)
        logits, valid_mask = self.masked_logits(raw_obs, n_obs, n_win)
        logp = torch.zeros(raw_obs.shape[0], dtype=torch.float32, device=raw_obs.device)
        entropy = torch.zeros(raw_obs.shape[0], dtype=torch.float32, device=raw_obs.device)
        for i, (part, mask_part) in enumerate(zip(logits.split(self.heads, dim=-1),
                                                  valid_mask.split(self.heads, dim=-1))):
            log_probs = part.log_softmax(-1)
            probs = log_probs.exp()
            logp = logp + log_probs.gather(-1, action[:, i].unsqueeze(-1)).squeeze(-1)
            ent_terms = torch.where(mask_part, -probs * log_probs, 0.0)
            entropy = entropy + ent_terms.sum(dim=-1)
        critic_out = self.critic_head(self.critic_body(n_obs, n_win))
        return logp, entropy, critic_out

    def evaluate(self, raw_obs: torch.Tensor, raw_win: torch.Tensor,
                 action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logp, entropy, critic_out = self.evaluate_with_critic_logits(raw_obs, raw_win, action)
        return logp, entropy, self.critic_value_from_logits(critic_out)


def verify_fingering_cooldown(trajectory_path: str | Path, min_repress_ms: int = 150) -> dict:
    """Audit a kart-ai-live-trajectory-v1 file to verify every key's release->repress gap >= min_repress_ms."""
    doc = json.loads(Path(trajectory_path).read_text("utf-8"))
    ticks = doc["ticks"]
    tick_ms = int(doc["timing"]["tickMs"])
    last_release_ms: dict[int, int] = {}
    held: dict[int, bool] = {}
    min_gap_by_action: dict[int, int] = {}
    press_counts: dict[int, int] = {}
    violations: list[dict] = []

    for entry in ticks:
        t_ms = int(entry["timeMs"])
        assert t_ms == int(entry["tick"]) * tick_ms, f"Non-contiguous tick timeMs at {entry}"
        for edge in entry["edges"]:
            act = int(edge["action"])
            down = bool(edge["down"])
            was_held = held.get(act, False)
            if down and not was_held:
                press_counts[act] = press_counts.get(act, 0) + 1
                if act in last_release_ms:
                    gap = t_ms - last_release_ms[act]
                    if act not in min_gap_by_action or gap < min_gap_by_action[act]:
                        min_gap_by_action[act] = gap
                    if gap < min_repress_ms:
                        violations.append({"action": act, "releaseMs": last_release_ms[act], "pressMs": t_ms, "gapMs": gap})
                held[act] = True
            elif (not down) and was_held:
                last_release_ms[act] = t_ms
                held[act] = False

    return {
        "ticks": len(ticks),
        "durationS": round(len(ticks) * tick_ms / 1000.0, 3),
        "pressCounts": press_counts,
        "minGapMsByAction": min_gap_by_action,
        "violations": violations,
        "ok": len(violations) == 0,
    }
