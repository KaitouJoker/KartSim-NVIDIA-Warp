"""Pre-LayerNorm SiLU Residual MLP Policies with optional Twin-Gamma Critic & dynamic obstacle tokens.

Implements:
- `resmlp_82_silu`: 82-dim Pre-LN SiLU Residual MLP with single scalar Critic.
- `resmlp_82_twin`: 82-dim Pre-LN SiLU Residual MLP with Twin-Gamma Critic [V_short, V_long].
- `resmlp_obs_twin`: 154-dim (82 + 6×12 dynamic obstacle tokens) Pre-LN SiLU Residual MLP with Twin-Gamma Critic.
"""
from __future__ import annotations

import math
import sys
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import warp as _wp
except ImportError:
    _wp = None
_wp_norm_ready = False
_wp_norm_disabled = False
_wp_norm_verified_ops: set[str] = set()
_WP_FIRST_LAUNCH_ERRORS = (RuntimeError, TypeError, AttributeError, ValueError)
_WP_FAILED = object()


def _disable_wp_norm(op: str, exc: BaseException) -> None:
    global _wp_norm_disabled
    if not _wp_norm_disabled:
        _wp_norm_disabled = True
        print(
            f"[resmlp_model] Warp disabled at {op}; falling back to PyTorch ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )


def _wp_call_first(op: str, fn, *args):
    try:
        out = fn(*args)
        _wp_norm_verified_ops.add(op)
        return out
    except torch.OutOfMemoryError:
        raise
    except _WP_FIRST_LAUNCH_ERRORS as exc:
        _disable_wp_norm(op, exc)
        return _WP_FAILED


def _ensure_wp_norm() -> bool:
    global _wp_norm_ready, _wp_norm_disabled
    if _wp is None or _wp_norm_disabled:
        return False
    if _wp_norm_ready:
        return True
    try:
        _wp.init()
        _wp_norm_ready = True
        return True
    except Exception as exc:
        _disable_wp_norm("init", exc)
        return False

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


if _wp is not None:
    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int bid = blockIdx.x;
        const int gdim = gridDim.x;
        const float* base = (const float*)x.data;

        const int f = tid;
        const int active = (f < F);
        const int chunk = (N + gdim - 1) / gdim;
        const int r0 = bid * chunk;
        int r1 = r0 + chunk;
        if (r1 > N) r1 = N;

        double w_mean = 0.0, w_m2 = 0.0, w_cnt = 0.0;
        int r = r0;
        while (r < r1) {
            int end = r + 256;
            if (end > r1) end = r1;
            float ref = active ? __ldg(&base[(long long)r * row_stride + (long long)f * col_stride]) : 0.0f;
            int good = active ? isfinite(ref) : 1;
            float ts = 0.0f, tq = 0.0f;
            if (active) {
                for (int k = r + 1; k < end; ++k) {
                    float v = __ldg(&base[(long long)k * row_stride + (long long)f * col_stride]);
                    good &= isfinite(v);
                    float d = v - ref;
                    ts += d;
                    tq += d * d;
                }
                good &= (isfinite(ts) && isfinite(tq));
                int tile_cancel = (tq > 0.0f) && (((double)ts * (double)ts) > (0.95 * (double)(end - r) * (double)tq));
                good &= (!tile_cancel);
            }
            int tile_ok = __syncthreads_and(good);
            if (tile_ok) {
                if (active) {
                    double n_d = (double)(end - r);
                    double s_d = (double)ts;
                    double tm = (double)ref + s_d / n_d;
                    double tm2 = (double)tq - (s_d * s_d) / n_d;
                    if (tm2 < 0.0) tm2 = 0.0;
                    if (w_cnt == 0.0) { w_mean = tm; w_m2 = tm2; w_cnt = n_d; }
                    else {
                        double nc = w_cnt + n_d;
                        double dd = tm - w_mean;
                        w_mean += dd * (n_d / nc);
                        w_m2 += tm2 + dd * dd * (w_cnt * n_d / nc);
                        w_cnt = nc;
                    }
                }
            } else {
                // Rare slow path (only 256-row tiles with NaN/Inf, overflow, or extreme outlier cancellation):
                // exact row-level finiteness filter + FP64 shifted accumulation.
                double tr = 0.0, ts64 = 0.0, tq64 = 0.0;
                int tc = 0;
                for (int k = r; k < end; ++k) {
                    float v = active ? __ldg(&base[(long long)k * row_stride + (long long)f * col_stride]) : 0.0f;
                    int ok = __syncthreads_and((!active) || isfinite(v));
                    if (ok && active) {
                        double vd = (double)v;
                        if (tc == 0) { tr = vd; ts64 = 0.0; tq64 = 0.0; tc = 1; }
                        else { double d = vd - tr; ts64 += d; tq64 += d * d; tc += 1; }
                    }
                }
                if (active && tc > 0) {
                    double n_d = (double)tc;
                    double tm = tr + ts64 / n_d;
                    double tm2 = tq64 - (ts64 * ts64) / n_d;
                    if (tm2 < 0.0) tm2 = 0.0;
                    if (w_cnt == 0.0) { w_mean = tm; w_m2 = tm2; w_cnt = n_d; }
                    else {
                        double nc = w_cnt + n_d;
                        double dd = tm - w_mean;
                        w_mean += dd * (n_d / nc);
                        w_m2 += tm2 + dd * dd * (w_cnt * n_d / nc);
                        w_cnt = nc;
                    }
                }
            }
            r = end;
        }
        if (active) {
            part_mean[(long long)bid * F + f] = w_mean;
            part_m2[(long long)bid * F + f] = w_m2;
        }
        if (tid == 0) part_cnt[bid] = w_cnt;
    """)
    def _norm_pass1_impl(
        x: _wp.array2d(dtype=float),
        N: int,
        F: int,
        row_stride: int,
        col_stride: int,
        part_mean: _wp.array(dtype=_wp.float64),
        part_m2: _wp.array(dtype=_wp.float64),
        part_cnt: _wp.array(dtype=_wp.float64),
    ): ...

    @_wp.kernel
    def _norm_pass1_kernel(
        x: _wp.array2d(dtype=float),
        N: int,
        F: int,
        row_stride: int,
        col_stride: int,
        part_mean: _wp.array(dtype=_wp.float64),
        part_m2: _wp.array(dtype=_wp.float64),
        part_cnt: _wp.array(dtype=_wp.float64),
    ):
        _norm_pass1_impl(x, N, F, row_stride, col_stride, part_mean, part_m2, part_cnt)

    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int f = tid;
        const int active = (f < F);
        double b_mean = 0.0, b_m2 = 0.0, b_cnt = 0.0;
        if (active) {
            for (int b = 0; b < G; ++b) {
                double cn = part_cnt[b];
                if (cn > 0.0) {
                    double cm = part_mean[(long long)b * F + f];
                    double cm2 = part_m2[(long long)b * F + f];
                    if (b_cnt == 0.0) { b_mean = cm; b_m2 = cm2; b_cnt = cn; }
                    else {
                        double nc = b_cnt + cn;
                        double d = cm - b_mean;
                        b_mean += d * (cn / nc);
                        b_m2 += cm2 + d * d * (b_cnt * cn / nc);
                        b_cnt = nc;
                    }
                }
            }
        }
        if (!__syncthreads_and((!active) || (b_cnt > 0.0))) return;
        float mean_f = active ? (float)b_mean : 0.0f;
        float var_f = active ? (float)(b_m2 / b_cnt) : 0.0f;
        if (!__syncthreads_and((!active) || (isfinite(mean_f) && isfinite(var_f)))) return;
        double old_cnt = (double)obs_count[0];
        double total_d = old_cnt + b_cnt;
        if (active) {
            double old_m = (double)obs_mean[f];
            double old_v = (double)obs_var[f];
            double delta = (double)mean_f - old_m;
            double new_m = old_m + delta * (b_cnt / total_d);
            double m2 = old_v * old_cnt + (double)var_f * b_cnt + delta * delta * (old_cnt * b_cnt / total_d);
            double new_v = m2 / total_d;
            if (new_v < 1e-4) new_v = 1e-4;
            obs_mean[f] = (float)new_m;
            obs_var[f] = (float)new_v;
        }
        __syncthreads();
        if (tid == 0) obs_count[0] = (float)total_d;
    """)
    def _norm_combine_impl(
        G: int,
        F: int,
        part_mean: _wp.array(dtype=_wp.float64),
        part_m2: _wp.array(dtype=_wp.float64),
        part_cnt: _wp.array(dtype=_wp.float64),
        obs_mean: _wp.array(dtype=float),
        obs_var: _wp.array(dtype=float),
        obs_count: _wp.array(dtype=float),
    ): ...

    @_wp.kernel
    def _norm_combine_kernel(
        G: int,
        F: int,
        part_mean: _wp.array(dtype=_wp.float64),
        part_m2: _wp.array(dtype=_wp.float64),
        part_cnt: _wp.array(dtype=_wp.float64),
        obs_mean: _wp.array(dtype=float),
        obs_var: _wp.array(dtype=float),
        obs_count: _wp.array(dtype=float),
    ):
        _norm_combine_impl(G, F, part_mean, part_m2, part_cnt, obs_mean, obs_var, obs_count)

    # ------------------------------------------------------------------
    # Deferred norm batch stats helpers (zero-sync compute + commit)
    # ------------------------------------------------------------------
    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int f = tid;
        const int active = (f < F);
        double b_mean = 0.0, b_m2 = 0.0, b_cnt = 0.0;
        if (active) {
            for (int b = 0; b < G; ++b) {
                double cn = part_cnt[b];
                if (cn > 0.0) {
                    double cm = part_mean[(long long)b * F + f];
                    double cm2 = part_m2[(long long)b * F + f];
                    if (b_cnt == 0.0) { b_mean = cm; b_m2 = cm2; b_cnt = cn; }
                    else {
                        double nc = b_cnt + cn;
                        double d = cm - b_mean;
                        b_mean += d * (cn / nc);
                        b_m2 += cm2 + d * d * (b_cnt * cn / nc);
                        b_cnt = nc;
                    }
                }
            }
        }
        int ok = __syncthreads_and((!active) || (b_cnt > 0.0));
        float mean_f = (ok && active) ? (float)b_mean : 0.0f;
        float var_f = (ok && active) ? (float)(b_m2 / b_cnt) : 0.0f;
        ok = ok && __syncthreads_and((!active) || (isfinite(mean_f) && isfinite(var_f)));
        if (active) {
            out_mean[f] = ok ? mean_f : 0.0f;
            out_var[f] = ok ? var_f : 1.0f;
        }
        if (tid == 0) out_cnt[0] = ok ? b_cnt : 0.0;
    """)
    def _norm_stats_only_impl(
        G: int,
        F: int,
        part_mean: _wp.array(dtype=_wp.float64),
        part_m2: _wp.array(dtype=_wp.float64),
        part_cnt: _wp.array(dtype=_wp.float64),
        out_mean: _wp.array(dtype=float),
        out_var: _wp.array(dtype=float),
        out_cnt: _wp.array(dtype=_wp.float64),
    ): ...

    @_wp.kernel
    def _norm_stats_only_kernel(
        G: int,
        F: int,
        part_mean: _wp.array(dtype=_wp.float64),
        part_m2: _wp.array(dtype=_wp.float64),
        part_cnt: _wp.array(dtype=_wp.float64),
        out_mean: _wp.array(dtype=float),
        out_var: _wp.array(dtype=float),
        out_cnt: _wp.array(dtype=_wp.float64),
    ):
        _norm_stats_only_impl(G, F, part_mean, part_m2, part_cnt, out_mean, out_var, out_cnt)

    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int f = tid;
        const int active = (f < F);
        const double b_cnt = in_cnt[0];
        if (!__syncthreads_and(b_cnt > 0.0)) return;
        const float mean_f = active ? in_mean[f] : 0.0f;
        const float var_f = active ? in_var[f] : 0.0f;
        if (!__syncthreads_and((!active) || (isfinite(mean_f) && isfinite(var_f)))) return;
        const double old_cnt = (double)obs_count[0];
        const double total_d = old_cnt + b_cnt;
        if (active) {
            double old_m = (double)obs_mean[f];
            double old_v = (double)obs_var[f];
            double delta = (double)mean_f - old_m;
            double new_m = old_m + delta * (b_cnt / total_d);
            double m2 = old_v * old_cnt + (double)var_f * b_cnt + delta * delta * (old_cnt * b_cnt / total_d);
            double new_v = m2 / total_d;
            if (new_v < 1e-4) new_v = 1e-4;
            obs_mean[f] = (float)new_m;
            obs_var[f] = (float)new_v;
        }
        __syncthreads();
        if (tid == 0) obs_count[0] = (float)total_d;
    """)
    def _norm_merge_stats_impl(
        F: int,
        in_mean: _wp.array(dtype=float),
        in_var: _wp.array(dtype=float),
        in_cnt: _wp.array(dtype=_wp.float64),
        obs_mean: _wp.array(dtype=float),
        obs_var: _wp.array(dtype=float),
        obs_count: _wp.array(dtype=float),
    ): ...

    @_wp.kernel
    def _norm_merge_stats_kernel(
        F: int,
        in_mean: _wp.array(dtype=float),
        in_var: _wp.array(dtype=float),
        in_cnt: _wp.array(dtype=_wp.float64),
        obs_mean: _wp.array(dtype=float),
        obs_var: _wp.array(dtype=float),
        obs_count: _wp.array(dtype=float),
    ):
        _norm_merge_stats_impl(F, in_mean, in_var, in_cnt, obs_mean, obs_var, obs_count)

    # ------------------------------------------------------------------
    # Item 1: Fused LayerNorm (FP32 accumulate) -> BF16 output
    # ------------------------------------------------------------------
    @_wp.func_native("""
        const int lane = threadIdx.x & 31;
        const int warp_in_blk = threadIdx.x >> 5;
        const int warps_per_blk = blockDim.x >> 5;
        const int row = blockIdx.x * warps_per_blk + warp_in_blk;
        if (row >= N) return;

        const long long row_off = (long long)row * F;
        const float inv_F = 1.0f / (float)F;
        unsigned short* yp = (unsigned short*)y.data;
        const float* wp_ptr = (const float*)w.data;
        const float* bp_ptr = (const float*)b.data;

        float xv[16];
        int n_e = 0;
        if (x_is_bf16) {
            const unsigned short* xp = (const unsigned short*)x.data;
            for (int f = lane; f < F; f += 32) {
                xv[n_e++] = __uint_as_float(((unsigned int)__ldg(&xp[row_off + f])) << 16);
            }
        } else {
            const float* xp = (const float*)x.data;
            for (int f = lane; f < F; f += 32) {
                xv[n_e++] = __ldg(&xp[row_off + f]);
            }
        }

        float s = 0.0f;
        for (int k = 0; k < n_e; ++k) s += xv[k];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        const float mean = s * inv_F;

        float v = 0.0f;
        for (int k = 0; k < n_e; ++k) {
            float d = xv[k] - mean;
            v += d * d;
        }
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const float rstd = rsqrtf(v * inv_F + eps);

        if (lane == 0) {
            mean_out[row] = mean;
            rstd_out[row] = rstd;
        }

        int k = 0;
        for (int f = lane; f < F; f += 32, ++k) {
            float out_f = (xv[k] - mean) * rstd * __ldg(&wp_ptr[f]) + __ldg(&bp_ptr[f]);
            unsigned int u = __float_as_uint(out_f);
            unsigned short bf;
            if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                bf = (unsigned short)((u >> 16) | 0x0040u);
            } else {
                bf = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
            }
            yp[row_off + f] = bf;
        }
    """)
    def _ln_bf16out_fwd_impl(
        x: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        b: _wp.array(dtype=float),
        y: _wp.array(dtype=_wp.uint16),
        mean_out: _wp.array(dtype=float),
        rstd_out: _wp.array(dtype=float),
        N: int,
        F: int,
        eps: float,
        x_is_bf16: int,
    ): ...

    @_wp.kernel
    def _ln_bf16out_fwd_kernel(
        x: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        b: _wp.array(dtype=float),
        y: _wp.array(dtype=_wp.uint16),
        mean_out: _wp.array(dtype=float),
        rstd_out: _wp.array(dtype=float),
        N: int,
        F: int,
        eps: float,
        x_is_bf16: int,
    ):
        _ln_bf16out_fwd_impl(x, w, b, y, mean_out, rstd_out, N, F, eps, x_is_bf16)

    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp_in_blk = tid >> 5;
        const int warps_per_blk = blockDim.x >> 5;
        const int bid = blockIdx.x;
        const int global_warp = bid * warps_per_blk + warp_in_blk;
        const int total_warps = gridDim.x * warps_per_blk;
        const float inv_F = 1.0f / (float)F;

        const float* wp_ptr = (const float*)w.data;
        const unsigned short* x_bf16 = (const unsigned short*)x.data;
        const float* x_fp32 = (const float*)x.data;
        const unsigned short* dy_bf16 = (const unsigned short*)dy.data;
        const float* dy_fp32 = (const float*)dy.data;
        unsigned short* dx_bf16 = (unsigned short*)dx.data;
        float* dx_fp32 = (float*)dx.data;

        float dw_acc[16];
        float db_acc[16];
        for (int k = 0; k < 16; ++k) {
            dw_acc[k] = 0.0f;
            db_acc[k] = 0.0f;
        }

        for (int row = global_warp; row < N; row += total_warps) {
            const long long row_off = (long long)row * F;
            const float mean_r = mean[row];
            const float rstd_r = rstd[row];
            float xhat[16];
            float gx[16];
            float c1 = 0.0f;
            float c2 = 0.0f;
            int k = 0;
            for (int f = lane; f < F; f += 32, ++k) {
                float xv = x_is_bf16
                    ? __uint_as_float(((unsigned int)__ldg(&x_bf16[row_off + f])) << 16)
                    : __ldg(&x_fp32[row_off + f]);
                float dyv = dy_is_bf16
                    ? __uint_as_float(((unsigned int)__ldg(&dy_bf16[row_off + f])) << 16)
                    : __ldg(&dy_fp32[row_off + f]);
                float wv = __ldg(&wp_ptr[f]);
                float xh = (xv - mean_r) * rstd_r;
                float g = dyv * wv;
                xhat[k] = xh;
                gx[k] = g;
                c1 += g;
                c2 += g * xh;
                dw_acc[k] += dyv * xh;
                db_acc[k] += dyv;
            }
            for (int off = 16; off > 0; off >>= 1) {
                c1 += __shfl_xor_sync(0xffffffffu, c1, off);
                c2 += __shfl_xor_sync(0xffffffffu, c2, off);
            }
            c1 *= inv_F;
            c2 *= inv_F;
            k = 0;
            for (int f = lane; f < F; f += 32, ++k) {
                float dxv = rstd_r * (gx[k] - c1 - xhat[k] * c2);
                if (x_is_bf16) {
                    unsigned int u = __float_as_uint(dxv);
                    unsigned short bf;
                    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                        bf = (unsigned short)((u >> 16) | 0x0040u);
                    } else {
                        bf = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                    }
                    dx_bf16[row_off + f] = bf;
                } else {
                    dx_fp32[row_off + f] = dxv;
                }
            }
        }

        __shared__ float s_dw[4][512];
        __shared__ float s_db[4][512];
        int k = 0;
        for (int f = lane; f < F; f += 32, ++k) {
            s_dw[warp_in_blk][f] = dw_acc[k];
            s_db[warp_in_blk][f] = db_acc[k];
        }
        __syncthreads();
        for (int f = tid; f < F; f += blockDim.x) {
            float tw = 0.0f, tb = 0.0f;
            for (int wi = 0; wi < warps_per_blk; ++wi) {
                tw += s_dw[wi][f];
                tb += s_db[wi][f];
            }
            part_dw[(long long)bid * F + f] = tw;
            part_db[(long long)bid * F + f] = tb;
        }
    """)
    def _ln_bf16out_bwd_impl(
        x: _wp.array(dtype=_wp.uint16),
        dy: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        mean: _wp.array(dtype=float),
        rstd: _wp.array(dtype=float),
        dx: _wp.array(dtype=_wp.uint16),
        part_dw: _wp.array(dtype=float),
        part_db: _wp.array(dtype=float),
        N: int,
        F: int,
        x_is_bf16: int,
        dy_is_bf16: int,
    ): ...

    @_wp.kernel
    def _ln_bf16out_bwd_kernel(
        x: _wp.array(dtype=_wp.uint16),
        dy: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        mean: _wp.array(dtype=float),
        rstd: _wp.array(dtype=float),
        dx: _wp.array(dtype=_wp.uint16),
        part_dw: _wp.array(dtype=float),
        part_db: _wp.array(dtype=float),
        N: int,
        F: int,
        x_is_bf16: int,
        dy_is_bf16: int,
    ):
        _ln_bf16out_bwd_impl(x, dy, w, mean, rstd, dx, part_dw, part_db, N, F, x_is_bf16, dy_is_bf16)

    @_wp.func_native("""
        const int f = blockIdx.x * blockDim.x + threadIdx.x;
        if (f >= F) return;
        float tw = 0.0f, tb = 0.0f;
        for (int b = 0; b < G; ++b) {
            const long long idx = (long long)b * F + f;
            tw += part_dw[idx];
            tb += part_db[idx];
        }
        dw[f] = tw;
        db[f] = tb;
    """)
    def _ln_dwb_reduce_impl(
        part_dw: _wp.array(dtype=float),
        part_db: _wp.array(dtype=float),
        dw: _wp.array(dtype=float),
        db: _wp.array(dtype=float),
        G: int,
        F: int,
    ): ...

    @_wp.kernel
    def _ln_dwb_reduce_kernel(
        part_dw: _wp.array(dtype=float),
        part_db: _wp.array(dtype=float),
        dw: _wp.array(dtype=float),
        db: _wp.array(dtype=float),
        G: int,
        F: int,
    ):
        _ln_dwb_reduce_impl(part_dw, part_db, dw, db, G, F)

    # ------------------------------------------------------------------
    # Item 1b: 2-warp uint4 (8x BF16) fused Add+LayerNorm & plain LayerNorm
    # ------------------------------------------------------------------
    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int half = (tid >> 5) & 1;
        const int grp_in_blk = tid >> 6;
        const int grps_per_blk = blockDim.x >> 6;
        const int row = blockIdx.x * grps_per_blk + grp_in_blk;
        const int row_valid = (row < N);

        const int F8 = F >> 3;
        const int f8 = (half << 5) + lane;
        const int active = row_valid && (f8 < F8);
        const float inv_F = 1.0f / (float)F;
        const long long vidx = (long long)row * F8 + f8;

        const uint4* ap = (const uint4*)a.data;
        const uint4* bp_in = (const uint4*)b_in.data;
        uint4* sump = (uint4*)sum_out.data;
        uint4* yp = (uint4*)y.data;
        const float4* wp_ptr = (const float4*)w.data;
        const float4* bias_ptr = (const float4*)bias.data;

        float xv[8];
        float s = 0.0f;
        if (active) {
            uint4 av = __ldg(&ap[vidx]);
            const unsigned short* as = (const unsigned short*)&av;
            if (has_b) {
                uint4 bv = __ldg(&bp_in[vidx]);
                const unsigned short* bs = (const unsigned short*)&bv;
                uint4 sv;
                unsigned short* ss = (unsigned short*)&sv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float vf = __uint_as_float(((unsigned int)as[k]) << 16)
                             + __uint_as_float(((unsigned int)bs[k]) << 16);
                    xv[k] = vf;
                    s += vf;
                    if (write_sum) {
                        unsigned int u = __float_as_uint(vf);
                        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                            ss[k] = (unsigned short)((u >> 16) | 0x0040u);
                        } else {
                            ss[k] = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                        }
                    }
                }
                if (write_sum) sump[vidx] = sv;
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float vf = __uint_as_float(((unsigned int)as[k]) << 16);
                    xv[k] = vf;
                    s += vf;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);

        __shared__ float s_sum[4][2];
        __shared__ float s_var[4][2];
        if (lane == 0) s_sum[grp_in_blk][half] = s;
        __syncthreads();
        const float mean = (s_sum[grp_in_blk][0] + s_sum[grp_in_blk][1]) * inv_F;

        float v = 0.0f;
        if (active) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = xv[k] - mean;
                v += d * d;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_var[grp_in_blk][half] = v;
        __syncthreads();
        const float rstd = rsqrtf((s_var[grp_in_blk][0] + s_var[grp_in_blk][1]) * inv_F + eps);

        if (row_valid && write_stats && half == 0 && lane == 0) {
            mean_out[row] = mean;
            rstd_out[row] = rstd;
        }
        if (active) {
            float4 w0 = __ldg(&wp_ptr[f8 * 2]);
            float4 w1 = __ldg(&wp_ptr[f8 * 2 + 1]);
            float4 bi0 = __ldg(&bias_ptr[f8 * 2]);
            float4 bi1 = __ldg(&bias_ptr[f8 * 2 + 1]);
            float ws_l[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float bis[8] = {bi0.x, bi0.y, bi0.z, bi0.w, bi1.x, bi1.y, bi1.z, bi1.w};
            uint4 yv;
            unsigned short* ys = (unsigned short*)&yv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float out_f = (xv[k] - mean) * rstd * ws_l[k] + bis[k];
                unsigned int u = __float_as_uint(out_f);
                if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                    ys[k] = (unsigned short)((u >> 16) | 0x0040u);
                } else {
                    ys[k] = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                }
            }
            yp[vidx] = yv;
        }
    """)
    def _add_ln_bf16out_fwd_vec8_impl(
        a: _wp.array(dtype=_wp.uint16),
        b_in: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        bias: _wp.array(dtype=float),
        sum_out: _wp.array(dtype=_wp.uint16),
        y: _wp.array(dtype=_wp.uint16),
        mean_out: _wp.array(dtype=float),
        rstd_out: _wp.array(dtype=float),
        N: int,
        F: int,
        eps: float,
        has_b: int,
        write_sum: int,
        write_stats: int,
    ): ...

    @_wp.kernel
    def _add_ln_bf16out_fwd_vec8_kernel(
        a: _wp.array(dtype=_wp.uint16),
        b_in: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        bias: _wp.array(dtype=float),
        sum_out: _wp.array(dtype=_wp.uint16),
        y: _wp.array(dtype=_wp.uint16),
        mean_out: _wp.array(dtype=float),
        rstd_out: _wp.array(dtype=float),
        N: int,
        F: int,
        eps: float,
        has_b: int,
        write_sum: int,
        write_stats: int,
    ):
        _add_ln_bf16out_fwd_vec8_impl(
            a, b_in, w, bias, sum_out, y, mean_out, rstd_out,
            N, F, eps, has_b, write_sum, write_stats,
        )

    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int half = (tid >> 5) & 1;
        const int grp_in_blk = tid >> 6;
        const int grps_per_blk = blockDim.x >> 6;
        const int f8 = (half << 5) + lane;
        const int F8 = F >> 3;
        const int col_active = (f8 < F8);
        const int bid = blockIdx.x;
        const int row_step = gridDim.x * grps_per_blk;
        const float inv_F = 1.0f / (float)F;

        const float4* wp_ptr = (const float4*)w.data;
        const uint4* xp = (const uint4*)x.data;
        const uint4* dyp = (const uint4*)dy.data;
        const uint4* dsip = (const uint4*)d_sum_in.data;
        uint4* dxp = (uint4*)dx.data;

        float dw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float db_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float w0x=0.f, w0y=0.f, w0z=0.f, w0w=0.f, w1x=0.f, w1y=0.f, w1z=0.f, w1w=0.f;
        if (col_active) {
            float4 w0 = __ldg(&wp_ptr[f8 * 2]);
            float4 w1 = __ldg(&wp_ptr[f8 * 2 + 1]);
            w0x=w0.x; w0y=w0.y; w0z=w0.z; w0w=w0.w;
            w1x=w1.x; w1y=w1.y; w1z=w1.z; w1w=w1.w;
        }

        __shared__ float s_c1[4][2];
        __shared__ float s_c2[4][2];

        // Iterate by row_blk so every thread in the block executes every __syncthreads().
        for (int row_blk = bid * grps_per_blk; row_blk < N; row_blk += row_step) {
            const int row = row_blk + grp_in_blk;
            const int row_valid = (row < N);
            const int active = row_valid && col_active;
            const long long vidx = (long long)row * F8 + f8;
            const float mean_r = row_valid ? mean[row] : 0.0f;
            const float rstd_r = row_valid ? rstd[row] : 0.0f;

            uint4 xv, dyv;
            float c1 = 0.0f;
            float c2 = 0.0f;
            if (active) {
                xv = __ldg(&xp[vidx]);
                dyv = __ldg(&dyp[vidx]);
                const unsigned short* xs = (const unsigned short*)&xv;
                const unsigned short* dys = (const unsigned short*)&dyv;
                float ws_l[8] = {w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float xvf = __uint_as_float(((unsigned int)xs[k]) << 16);
                    float dyvf = __uint_as_float(((unsigned int)dys[k]) << 16);
                    float xh = (xvf - mean_r) * rstd_r;
                    float g = dyvf * ws_l[k];
                    c1 += g;
                    c2 += g * xh;
                    dw_acc[k] += dyvf * xh;
                    db_acc[k] += dyvf;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                c1 += __shfl_xor_sync(0xffffffffu, c1, off);
                c2 += __shfl_xor_sync(0xffffffffu, c2, off);
            }
            if (lane == 0) {
                s_c1[grp_in_blk][half] = c1;
                s_c2[grp_in_blk][half] = c2;
            }
            __syncthreads();
            c1 = (s_c1[grp_in_blk][0] + s_c1[grp_in_blk][1]) * inv_F;
            c2 = (s_c2[grp_in_blk][0] + s_c2[grp_in_blk][1]) * inv_F;

            if (active) {
                uint4 dsi_v;
                const unsigned short* dsis = (const unsigned short*)&dsi_v;
                if (has_dsum) dsi_v = __ldg(&dsip[vidx]);
                const unsigned short* xs = (const unsigned short*)&xv;
                const unsigned short* dys = (const unsigned short*)&dyv;
                float ws_l[8] = {w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w};
                uint4 dxv;
                unsigned short* dxs = (unsigned short*)&dxv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float xvf = __uint_as_float(((unsigned int)xs[k]) << 16);
                    float dyvf = __uint_as_float(((unsigned int)dys[k]) << 16);
                    float xh = (xvf - mean_r) * rstd_r;
                    float g = dyvf * ws_l[k];
                    float dxv_f = rstd_r * (g - c1 - xh * c2);
                    if (has_dsum) {
                        dxv_f += __uint_as_float(((unsigned int)dsis[k]) << 16);
                    }
                    unsigned int u = __float_as_uint(dxv_f);
                    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                        dxs[k] = (unsigned short)((u >> 16) | 0x0040u);
                    } else {
                        dxs[k] = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                    }
                }
                dxp[vidx] = dxv;
            }
            __syncthreads();
        }

        __shared__ float s_dw[4][512];
        __shared__ float s_db[4][512];
        if (col_active) {
            const int f0 = f8 << 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_dw[grp_in_blk][f0 + k] = dw_acc[k];
                s_db[grp_in_blk][f0 + k] = db_acc[k];
            }
        }
        __syncthreads();
        for (int f = tid; f < F; f += blockDim.x) {
            float tw = 0.0f, tb = 0.0f;
            for (int gi = 0; gi < grps_per_blk; ++gi) {
                tw += s_dw[gi][f];
                tb += s_db[gi][f];
            }
            part_dw[(long long)bid * F + f] = tw;
            part_db[(long long)bid * F + f] = tb;
        }
    """)
    def _add_ln_bf16out_bwd_vec8_impl(
        x: _wp.array(dtype=_wp.uint16),
        dy: _wp.array(dtype=_wp.uint16),
        d_sum_in: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        mean: _wp.array(dtype=float),
        rstd: _wp.array(dtype=float),
        dx: _wp.array(dtype=_wp.uint16),
        part_dw: _wp.array(dtype=float),
        part_db: _wp.array(dtype=float),
        N: int,
        F: int,
        has_dsum: int,
    ): ...

    @_wp.kernel
    def _add_ln_bf16out_bwd_vec8_kernel(
        x: _wp.array(dtype=_wp.uint16),
        dy: _wp.array(dtype=_wp.uint16),
        d_sum_in: _wp.array(dtype=_wp.uint16),
        w: _wp.array(dtype=float),
        mean: _wp.array(dtype=float),
        rstd: _wp.array(dtype=float),
        dx: _wp.array(dtype=_wp.uint16),
        part_dw: _wp.array(dtype=float),
        part_db: _wp.array(dtype=float),
        N: int,
        F: int,
        has_dsum: int,
    ):
        _add_ln_bf16out_bwd_vec8_impl(
            x, dy, d_sum_in, w, mean, rstd, dx, part_dw, part_db, N, F, has_dsum,
        )

    # ------------------------------------------------------------------
    # Item 1c: Vectorized uint4 Bias + SiLU (used in training fwd+bwd only)
    # Eliminates PyTorch's extra dy.sum(0) dbias reduction pass in backward.
    # ------------------------------------------------------------------
    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int F8 = F >> 3;
        const int sub_rows = blockDim.x / F8;
        const int sr = tid / F8;
        if (sr >= sub_rows) return;
        const int f8 = tid - sr * F8;

        const uint4* xp = (const uint4*)x.data;
        const float4* bp = (const float4*)b.data;
        uint4* yp = (uint4*)y.data;

        float4 b0 = __ldg(&bp[f8 * 2]);
        float4 b1 = __ldg(&bp[f8 * 2 + 1]);
        float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

        const int row_step = gridDim.x * sub_rows;
        for (int row = blockIdx.x * sub_rows + sr; row < N; row += row_step) {
            const long long vidx = (long long)row * F8 + f8;
            uint4 xv = __ldg(&xp[vidx]);
            const unsigned short* xs = (const unsigned short*)&xv;
            uint4 yv;
            unsigned short* ys = (unsigned short*)&yv;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float z = __uint_as_float(((unsigned int)xs[k]) << 16) + bs[k];
                float out_f = z / (1.0f + __expf(-z));
                unsigned int u = __float_as_uint(out_f);
                if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                    ys[k] = (unsigned short)((u >> 16) | 0x0040u);
                } else {
                    ys[k] = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                }
            }
            yp[vidx] = yv;
        }
    """)
    def _bias_silu_fwd_vec8_impl(
        x: _wp.array(dtype=_wp.uint16),
        b: _wp.array(dtype=float),
        y: _wp.array(dtype=_wp.uint16),
        N: int,
        F: int,
    ): ...

    @_wp.kernel
    def _bias_silu_fwd_vec8_kernel(
        x: _wp.array(dtype=_wp.uint16),
        b: _wp.array(dtype=float),
        y: _wp.array(dtype=_wp.uint16),
        N: int,
        F: int,
    ):
        _bias_silu_fwd_vec8_impl(x, b, y, N, F)

    @_wp.func_native("""
        const int tid = threadIdx.x;
        const int bid = blockIdx.x;
        const int F8 = F >> 3;
        const int sub_rows = blockDim.x / F8;
        const int sr = tid / F8;
        const int active = (sr < sub_rows);
        const int f8 = active ? (tid - sr * F8) : 0;

        const uint4* xp = (const uint4*)x.data;
        const uint4* dyp = (const uint4*)dy.data;
        const float4* bp = (const float4*)b.data;
        uint4* dxp = (uint4*)dx.data;

        float bs[8];
        float db_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (active) {
            float4 b0 = __ldg(&bp[f8 * 2]);
            float4 b1 = __ldg(&bp[f8 * 2 + 1]);
            bs[0]=b0.x; bs[1]=b0.y; bs[2]=b0.z; bs[3]=b0.w;
            bs[4]=b1.x; bs[5]=b1.y; bs[6]=b1.z; bs[7]=b1.w;

            const int row_step = gridDim.x * sub_rows;
            for (int row = bid * sub_rows + sr; row < N; row += row_step) {
                const long long vidx = (long long)row * F8 + f8;
                uint4 xv = __ldg(&xp[vidx]);
                uint4 dyv = __ldg(&dyp[vidx]);
                const unsigned short* xs = (const unsigned short*)&xv;
                const unsigned short* dys = (const unsigned short*)&dyv;
                uint4 dxv;
                unsigned short* dxs = (unsigned short*)&dxv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float z = __uint_as_float(((unsigned int)xs[k]) << 16) + bs[k];
                    float g = __uint_as_float(((unsigned int)dys[k]) << 16);
                    float sig = 1.0f / (1.0f + __expf(-z));
                    float dz = g * sig * (1.0f + z * (1.0f - sig));
                    db_acc[k] += dz;
                    unsigned int u = __float_as_uint(dz);
                    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                        dxs[k] = (unsigned short)((u >> 16) | 0x0040u);
                    } else {
                        dxs[k] = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                    }
                }
                dxp[vidx] = dxv;
            }
        }

        __shared__ float smem[4][512];
        if (active) {
            const int col0 = f8 << 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) smem[sr][col0 + k] = db_acc[k];
        }
        __syncthreads();
        for (int f = tid; f < F; f += blockDim.x) {
            float s = 0.0f;
            for (int r = 0; r < sub_rows; ++r) s += smem[r][f];
            part_db[(long long)bid * F + f] = s;
        }
    """)
    def _bias_silu_bwd_vec8_impl(
        x: _wp.array(dtype=_wp.uint16),
        dy: _wp.array(dtype=_wp.uint16),
        b: _wp.array(dtype=float),
        dx: _wp.array(dtype=_wp.uint16),
        part_db: _wp.array(dtype=float),
        N: int,
        F: int,
    ): ...

    @_wp.kernel
    def _bias_silu_bwd_vec8_kernel(
        x: _wp.array(dtype=_wp.uint16),
        dy: _wp.array(dtype=_wp.uint16),
        b: _wp.array(dtype=float),
        dx: _wp.array(dtype=_wp.uint16),
        part_db: _wp.array(dtype=float),
        N: int,
        F: int,
    ):
        _bias_silu_bwd_vec8_impl(x, dy, b, dx, part_db, N, F)

    @_wp.func_native("""
        const int f = blockIdx.x * blockDim.x + threadIdx.x;
        if (f >= F) return;
        float s = 0.0f;
        for (int b = 0; b < G; ++b) s += part_db[(long long)b * F + f];
        db[f] = s;
    """)
    def _bias_silu_db_reduce_impl(
        part_db: _wp.array(dtype=float),
        db: _wp.array(dtype=float),
        G: int,
        F: int,
    ): ...

    @_wp.kernel
    def _bias_silu_db_reduce_kernel(
        part_db: _wp.array(dtype=float),
        db: _wp.array(dtype=float),
        G: int,
        F: int,
    ):
        _bias_silu_db_reduce_impl(part_db, db, G, F)

    # ------------------------------------------------------------------
    # Item 6: Banded HL-Gauss Cross-Entropy (zero dense target tensor!)
    # ------------------------------------------------------------------
    @_wp.func_native("""
        const int lane = threadIdx.x & 31;
        const int warp_in_blk = threadIdx.x >> 5;
        const int warps_per_blk = blockDim.x >> 5;
        const int row = blockIdx.x * warps_per_blk + warp_in_blk;
        if (row >= N) return;

        const long long row_off = (long long)row * row_stride + head_off;
        const unsigned short* l_bf16 = (const unsigned short*)logits.data;
        const float* l_fp32 = (const float*)logits.data;

        float max_z = -3.402823466e+38f;
        for (int k = lane; k < bins; k += 32) {
            float z = z_is_bf16
                ? __uint_as_float(((unsigned int)__ldg(&l_bf16[row_off + k])) << 16)
                : __ldg(&l_fp32[row_off + k]);
            if (z > max_z) max_z = z;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float m2 = __shfl_xor_sync(0xffffffffu, max_z, off);
            if (m2 > max_z) max_z = m2;
        }

        float sum_exp = 0.0f;
        for (int k = lane; k < bins; k += 32) {
            float z = z_is_bf16
                ? __uint_as_float(((unsigned int)__ldg(&l_bf16[row_off + k])) << 16)
                : __ldg(&l_fp32[row_off + k]);
            sum_exp += expf(z - max_z);
        }
        for (int off = 16; off > 0; off >>= 1) sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
        const float lse = max_z + logf(sum_exp);
        if (lane == 0) lse_out[row] = lse;

        float t = __ldg(&targets[(long long)row * target_stride + target_off]);
        if (use_popart) {
            float sd = popart_std[popart_idx];
            if (sd < 1e-2f) sd = 1e-2f;
            t = (t - popart_mu[popart_idx]) / sd;
        }
        if (isnan(t)) {
            if (lane == 0) loss_out[row] = t;
            return;
        }
        float y = t;
        if (y < vmin) y = vmin;
        if (y > vmax) y = vmax;
        int k0 = (int)floorf((y - vmin) * inv_dw);
        if (k0 < 0) k0 = 0;
        if (k0 >= bins) k0 = bins - 1;
        int lo_k = k0 - half_band;
        if (lo_k < 0) lo_k = 0;
        int hi_k = k0 + half_band;
        if (hi_k >= bins) hi_k = bins - 1;
        const int band_len = hi_k - lo_k + 1;

        float edge_val = vmin + (float)(lo_k + lane) * dw;
        float cdf_edge = (lane <= band_len) ? erff((edge_val - y) * inv_denom) : 0.0f;
        float cdf_hi = __shfl_down_sync(0xffffffffu, cdf_edge, 1);
        float p_j = (lane < band_len) ? fmaxf(0.0f, cdf_hi - cdf_edge) : 0.0f;

        float p_sum = p_j;
        for (int off = 16; off > 0; off >>= 1) p_sum += __shfl_xor_sync(0xffffffffu, p_sum, off);
        if (p_sum < 2e-8f) p_sum = 2e-8f;
        p_j = (lane < band_len) ? (p_j / p_sum) : 0.0f;

        float dot = 0.0f;
        if (lane < band_len) {
            int k = lo_k + lane;
            float z = z_is_bf16
                ? __uint_as_float(((unsigned int)__ldg(&l_bf16[row_off + k])) << 16)
                : __ldg(&l_fp32[row_off + k]);
            dot = p_j * z;
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) loss_out[row] = lse - dot;
    """)
    def _hl_gauss_ce_fwd_impl(
        logits: _wp.array(dtype=_wp.uint16),
        targets: _wp.array(dtype=float),
        popart_mu: _wp.array(dtype=float),
        popart_std: _wp.array(dtype=float),
        lse_out: _wp.array(dtype=float),
        loss_out: _wp.array(dtype=float),
        N: int,
        bins: int,
        row_stride: int,
        head_off: int,
        target_stride: int,
        target_off: int,
        use_popart: int,
        popart_idx: int,
        vmin: float,
        vmax: float,
        dw: float,
        inv_dw: float,
        inv_denom: float,
        half_band: int,
        z_is_bf16: int,
    ): ...

    @_wp.kernel
    def _hl_gauss_ce_fwd_kernel(
        logits: _wp.array(dtype=_wp.uint16),
        targets: _wp.array(dtype=float),
        popart_mu: _wp.array(dtype=float),
        popart_std: _wp.array(dtype=float),
        lse_out: _wp.array(dtype=float),
        loss_out: _wp.array(dtype=float),
        N: int,
        bins: int,
        row_stride: int,
        head_off: int,
        target_stride: int,
        target_off: int,
        use_popart: int,
        popart_idx: int,
        vmin: float,
        vmax: float,
        dw: float,
        inv_dw: float,
        inv_denom: float,
        half_band: int,
        z_is_bf16: int,
    ):
        _hl_gauss_ce_fwd_impl(
            logits, targets, popart_mu, popart_std, lse_out, loss_out,
            N, bins, row_stride, head_off, target_stride, target_off,
            use_popart, popart_idx, vmin, vmax, dw, inv_dw, inv_denom, half_band, z_is_bf16,
        )

    @_wp.func_native("""
        const int lane = threadIdx.x & 31;
        const int warp_in_blk = threadIdx.x >> 5;
        const int warps_per_blk = blockDim.x >> 5;
        const int row = blockIdx.x * warps_per_blk + warp_in_blk;
        if (row >= N) return;

        const long long in_off = (long long)row * row_stride + head_off;
        const long long out_off = (long long)row * out_stride + out_head_off;
        const unsigned short* l_bf16 = (const unsigned short*)logits.data;
        const float* l_fp32 = (const float*)logits.data;
        unsigned short* dl_bf16 = (unsigned short*)dlogits.data;
        float* dl_fp32 = (float*)dlogits.data;

        const float lse = lse_in[row];
        const float scale = grad_loss[0] / (float)N;

        float t = __ldg(&targets[(long long)row * target_stride + target_off]);
        if (use_popart) {
            float sd = popart_std[popart_idx];
            if (sd < 1e-2f) sd = 1e-2f;
            t = (t - popart_mu[popart_idx]) / sd;
        }
        if (isnan(t)) {
            for (int k = lane; k < bins; k += 32) {
                if (z_is_bf16) {
                    dl_bf16[out_off + k] = (unsigned short)0x7fc0u;
                } else {
                    dl_fp32[out_off + k] = t;
                }
            }
            return;
        }

        float y = t;
        if (y < vmin) y = vmin;
        if (y > vmax) y = vmax;
        int k0 = (int)floorf((y - vmin) * inv_dw);
        if (k0 < 0) k0 = 0;
        if (k0 >= bins) k0 = bins - 1;
        int lo_k = k0 - half_band;
        if (lo_k < 0) lo_k = 0;
        int hi_k = k0 + half_band;
        if (hi_k >= bins) hi_k = bins - 1;
        const int band_len = hi_k - lo_k + 1;

        float edge_val = vmin + (float)(lo_k + lane) * dw;
        float cdf_edge = (lane <= band_len) ? erff((edge_val - y) * inv_denom) : 0.0f;
        float cdf_hi = __shfl_down_sync(0xffffffffu, cdf_edge, 1);
        float p_j = (lane < band_len) ? fmaxf(0.0f, cdf_hi - cdf_edge) : 0.0f;

        float p_sum = p_j;
        for (int off = 16; off > 0; off >>= 1) p_sum += __shfl_xor_sync(0xffffffffu, p_sum, off);
        if (p_sum < 2e-8f) p_sum = 2e-8f;
        p_j = (lane < band_len) ? (p_j / p_sum) : 0.0f;

        __shared__ float smem_p[8][24];
        if (lane < band_len) smem_p[warp_in_blk][lane] = p_j;
        __syncwarp();

        for (int k = lane; k < bins; k += 32) {
            float z = z_is_bf16
                ? __uint_as_float(((unsigned int)__ldg(&l_bf16[in_off + k])) << 16)
                : __ldg(&l_fp32[in_off + k]);
            float prob = expf(z - lse);
            float target_p = (k >= lo_k && k <= hi_k) ? smem_p[warp_in_blk][k - lo_k] : 0.0f;
            float g = (prob - target_p) * scale;
            if (z_is_bf16) {
                unsigned int u = __float_as_uint(g);
                unsigned short bf;
                if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                    bf = (unsigned short)((u >> 16) | 0x0040u);
                } else {
                    bf = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                }
                dl_bf16[out_off + k] = bf;
            } else {
                dl_fp32[out_off + k] = g;
            }
        }
    """)
    def _hl_gauss_ce_bwd_impl(
        logits: _wp.array(dtype=_wp.uint16),
        targets: _wp.array(dtype=float),
        popart_mu: _wp.array(dtype=float),
        popart_std: _wp.array(dtype=float),
        lse_in: _wp.array(dtype=float),
        grad_loss: _wp.array(dtype=float),
        dlogits: _wp.array(dtype=_wp.uint16),
        N: int,
        bins: int,
        row_stride: int,
        head_off: int,
        out_stride: int,
        out_head_off: int,
        target_stride: int,
        target_off: int,
        use_popart: int,
        popart_idx: int,
        vmin: float,
        vmax: float,
        dw: float,
        inv_dw: float,
        inv_denom: float,
        half_band: int,
        z_is_bf16: int,
    ): ...

    @_wp.kernel
    def _hl_gauss_ce_bwd_kernel(
        logits: _wp.array(dtype=_wp.uint16),
        targets: _wp.array(dtype=float),
        popart_mu: _wp.array(dtype=float),
        popart_std: _wp.array(dtype=float),
        lse_in: _wp.array(dtype=float),
        grad_loss: _wp.array(dtype=float),
        dlogits: _wp.array(dtype=_wp.uint16),
        N: int,
        bins: int,
        row_stride: int,
        head_off: int,
        out_stride: int,
        out_head_off: int,
        target_stride: int,
        target_off: int,
        use_popart: int,
        popart_idx: int,
        vmin: float,
        vmax: float,
        dw: float,
        inv_dw: float,
        inv_denom: float,
        half_band: int,
        z_is_bf16: int,
    ):
        _hl_gauss_ce_bwd_impl(
            logits, targets, popart_mu, popart_std, lse_in, grad_loss, dlogits,
            N, bins, row_stride, head_off, out_stride, out_head_off, target_stride, target_off,
            use_popart, popart_idx, vmin, vmax, dw, inv_dw, inv_denom, half_band, z_is_bf16,
        )

    # ------------------------------------------------------------------
    # Item 8: Actor 5-head [4,3,2,2,2] fused log_prob + entropy
    # ------------------------------------------------------------------
    @_wp.func_native("""
        const int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= N) return;

        const long long loff = (long long)row * 13;
        const long long aoff = (long long)row * 5;
        const unsigned short* l_bf16 = (const unsigned short*)logits.data;
        const float* l_fp32 = (const float*)logits.data;
        const long long* a_i64 = (const long long*)actions.data;
        const int* a_i32 = (const int*)actions.data;

        const int offs[5] = {0, 4, 7, 9, 11};
        const int lens[5] = {4, 3, 2, 2, 2};
        float total_lp = 0.0f;
        float total_ent = 0.0f;

        for (int h = 0; h < 5; ++h) {
            const int start = offs[h];
            const int len = lens[h];
            float z[4];
            float mz = -3.402823466e+38f;
            for (int k = 0; k < len; ++k) {
                float zv = z_is_bf16
                    ? __uint_as_float(((unsigned int)__ldg(&l_bf16[loff + start + k])) << 16)
                    : __ldg(&l_fp32[loff + start + k]);
                z[k] = zv;
                if (zv > mz) mz = zv;
            }
            float se = 0.0f;
            for (int k = 0; k < len; ++k) se += expf(z[k] - mz);
            float lse = mz + logf(se);
            int ah = act_is_i64 ? (int)a_i64[aoff + h] : a_i32[aoff + h];
            if (ah >= 0 && ah < len) {
                total_lp += (z[ah] - lse);
            }
            float ent_h = 0.0f;
            for (int k = 0; k < len; ++k) {
                float lp = z[k] - lse;
                ent_h -= expf(lp) * lp;
            }
            total_ent += ent_h;
        }
        logp_out[row] = total_lp;
        ent_out[row] = total_ent;
    """)
    def _mh_logp_ent_fwd_impl(
        logits: _wp.array(dtype=_wp.uint16),
        actions: _wp.array(dtype=_wp.int32),
        logp_out: _wp.array(dtype=float),
        ent_out: _wp.array(dtype=float),
        N: int,
        z_is_bf16: int,
        act_is_i64: int,
    ): ...

    @_wp.kernel
    def _mh_logp_ent_fwd_kernel(
        logits: _wp.array(dtype=_wp.uint16),
        actions: _wp.array(dtype=_wp.int32),
        logp_out: _wp.array(dtype=float),
        ent_out: _wp.array(dtype=float),
        N: int,
        z_is_bf16: int,
        act_is_i64: int,
    ):
        _mh_logp_ent_fwd_impl(logits, actions, logp_out, ent_out, N, z_is_bf16, act_is_i64)

    @_wp.func_native("""
        const int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= N) return;

        const long long loff = (long long)row * 13;
        const long long aoff = (long long)row * 5;
        const unsigned short* l_bf16 = (const unsigned short*)logits.data;
        const float* l_fp32 = (const float*)logits.data;
        unsigned short* dl_bf16 = (unsigned short*)dlogits.data;
        float* dl_fp32 = (float*)dlogits.data;
        const long long* a_i64 = (const long long*)actions.data;
        const int* a_i32 = (const int*)actions.data;

        const float g_lp = grad_logp[row];
        const float g_ent = grad_ent[row];
        const int offs[5] = {0, 4, 7, 9, 11};
        const int lens[5] = {4, 3, 2, 2, 2};

        for (int h = 0; h < 5; ++h) {
            const int start = offs[h];
            const int len = lens[h];
            float z[4], lp[4], p[4];
            float mz = -3.402823466e+38f;
            for (int k = 0; k < len; ++k) {
                float zv = z_is_bf16
                    ? __uint_as_float(((unsigned int)__ldg(&l_bf16[loff + start + k])) << 16)
                    : __ldg(&l_fp32[loff + start + k]);
                z[k] = zv;
                if (zv > mz) mz = zv;
            }
            float se = 0.0f;
            for (int k = 0; k < len; ++k) se += expf(z[k] - mz);
            float lse = mz + logf(se);
            float ent_h = 0.0f;
            for (int k = 0; k < len; ++k) {
                float lpk = z[k] - lse;
                float pk = expf(lpk);
                lp[k] = lpk;
                p[k] = pk;
                ent_h -= pk * lpk;
            }
            int ah = act_is_i64 ? (int)a_i64[aoff + h] : a_i32[aoff + h];
            for (int k = 0; k < len; ++k) {
                float ind = (k == ah) ? 1.0f : 0.0f;
                float g = g_lp * (ind - p[k]) - g_ent * p[k] * (lp[k] + ent_h);
                if (z_is_bf16) {
                    unsigned int u = __float_as_uint(g);
                    unsigned short bf;
                    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
                        bf = (unsigned short)((u >> 16) | 0x0040u);
                    } else {
                        bf = (unsigned short)((u + (0x00007fffu + ((u >> 16) & 1u))) >> 16);
                    }
                    dl_bf16[loff + start + k] = bf;
                } else {
                    dl_fp32[loff + start + k] = g;
                }
            }
        }
    """)
    def _mh_logp_ent_bwd_impl(
        logits: _wp.array(dtype=_wp.uint16),
        actions: _wp.array(dtype=_wp.int32),
        grad_logp: _wp.array(dtype=float),
        grad_ent: _wp.array(dtype=float),
        dlogits: _wp.array(dtype=_wp.uint16),
        N: int,
        z_is_bf16: int,
        act_is_i64: int,
    ): ...

    @_wp.kernel
    def _mh_logp_ent_bwd_kernel(
        logits: _wp.array(dtype=_wp.uint16),
        actions: _wp.array(dtype=_wp.int32),
        grad_logp: _wp.array(dtype=float),
        grad_ent: _wp.array(dtype=float),
        dlogits: _wp.array(dtype=_wp.uint16),
        N: int,
        z_is_bf16: int,
        act_is_i64: int,
    ):
        _mh_logp_ent_bwd_impl(logits, actions, grad_logp, grad_ent, dlogits, N, z_is_bf16, act_is_i64)


def _as_wp_u16_view(t: torch.Tensor):
    """Zero-copy Warp uint16 view of any contiguous CUDA tensor (works for both bf16 and fp32)."""
    return _wp.array(ptr=t.data_ptr(), dtype=_wp.uint16, shape=(max(1, t.numel()),), device=f"cuda:{t.device.index or 0}")


def _as_wp_i32_view(t: torch.Tensor):
    return _wp.array(ptr=t.data_ptr(), dtype=_wp.int32, shape=(max(1, t.numel()),), device=f"cuda:{t.device.index or 0}")


def _can_wp_vec8_bf16(t: torch.Tensor, F_dim: int) -> bool:
    return (
        t.dtype == torch.bfloat16
        and F_dim > 0
        and F_dim <= 512
        and (F_dim & 7) == 0
        and (t.data_ptr() & 15) == 0
    )


def _ensure_aligned16(t: torch.Tensor) -> torch.Tensor:
    return t if (t.data_ptr() & 15) == 0 else t.clone()


def _launch_ln_bwd_dwb_reduce(
    part_dw: torch.Tensor,
    part_db: torch.Tensor,
    grid: int,
    F_dim: int,
    w_dtype: torch.dtype,
    b_dtype: torch.dtype,
    need_dw: bool,
    need_db: bool,
    dev: torch.device,
    wp_dev: str,
    wp_stream,
):
    dw = None
    db = None
    if need_dw or need_db:
        dw_f = torch.empty((F_dim,), dtype=torch.float32, device=dev)
        db_f = torch.empty((F_dim,), dtype=torch.float32, device=dev)
        r_bdim = 128
        r_grid = max(1, (F_dim + r_bdim - 1) // r_bdim)
        _wp.launch(
            _ln_dwb_reduce_kernel,
            dim=r_grid * r_bdim,
            block_dim=r_bdim,
            inputs=[
                _wp.from_torch(part_dw.reshape(-1), requires_grad=False),
                _wp.from_torch(part_db.reshape(-1), requires_grad=False),
                _wp.from_torch(dw_f, requires_grad=False),
                _wp.from_torch(db_f, requires_grad=False),
                grid,
                F_dim,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        if need_dw:
            dw = dw_f if dw_f.dtype == w_dtype else dw_f.to(w_dtype)
        if need_db:
            db = db_f if db_f.dtype == b_dtype else db_f.to(b_dtype)
    return dw, db


class _LayerNormBF16OutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        F_dim = int(orig_shape[-1])
        x_2d = x.reshape(-1, F_dim).contiguous()
        N = int(x_2d.shape[0])
        w_f = weight.contiguous()
        b_f = bias.contiguous()
        if w_f.dtype != torch.float32:
            w_f = w_f.float()
        if b_f.dtype != torch.float32:
            b_f = b_f.float()
        dev = x_2d.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        y_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
        mean = torch.empty((N,), dtype=torch.float32, device=dev)
        rstd = torch.empty((N,), dtype=torch.float32, device=dev)
        if _can_wp_vec8_bf16(x_2d, F_dim):
            w_f = _ensure_aligned16(w_f)
            b_f = _ensure_aligned16(b_f)
            grps = 4
            bdim = grps * 64
            grid = max(1, (N + grps - 1) // grps)
            x_v = _as_wp_u16_view(x_2d)
            _wp.launch(
                _add_ln_bf16out_fwd_vec8_kernel,
                dim=grid * bdim,
                block_dim=bdim,
                inputs=[
                    x_v,
                    x_v,
                    _wp.from_torch(w_f, requires_grad=False),
                    _wp.from_torch(b_f, requires_grad=False),
                    _as_wp_u16_view(y_2d),
                    _as_wp_u16_view(y_2d),
                    _wp.from_torch(mean, requires_grad=False),
                    _wp.from_torch(rstd, requires_grad=False),
                    N,
                    F_dim,
                    float(eps),
                    0,
                    0,
                    1,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
        else:
            warps_per_blk = 4
            bdim = warps_per_blk * 32
            grid = max(1, (N + warps_per_blk - 1) // warps_per_blk)
            _wp.launch(
                _ln_bf16out_fwd_kernel,
                dim=grid * bdim,
                block_dim=bdim,
                inputs=[
                    _as_wp_u16_view(x_2d),
                    _wp.from_torch(w_f, requires_grad=False),
                    _wp.from_torch(b_f, requires_grad=False),
                    _as_wp_u16_view(y_2d),
                    _wp.from_torch(mean, requires_grad=False),
                    _wp.from_torch(rstd, requires_grad=False),
                    N,
                    F_dim,
                    float(eps),
                    1 if x_2d.dtype == torch.bfloat16 else 0,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
        ctx.save_for_backward(x_2d, w_f, mean, rstd)
        ctx.orig_shape = orig_shape
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_f, mean, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N, F_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        dy_2d = grad_out.reshape(N, F_dim).contiguous()
        if dy_2d.dtype not in (torch.bfloat16, torch.float32):
            dy_2d = dy_2d.float()
        dev = x_2d.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        dx_2d = torch.empty_like(x_2d)
        if _can_wp_vec8_bf16(x_2d, F_dim) and dy_2d.dtype == torch.bfloat16 and (dy_2d.data_ptr() & 15) == 0:
            grps = 2
            bdim = grps * 64
            grid = min(340, max(1, (N + grps - 1) // grps))
            part_dw = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
            part_db = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
            dx_v = _as_wp_u16_view(dx_2d)
            _wp.launch(
                _add_ln_bf16out_bwd_vec8_kernel,
                dim=grid * bdim,
                block_dim=bdim,
                inputs=[
                    _as_wp_u16_view(x_2d),
                    _as_wp_u16_view(dy_2d),
                    dx_v,
                    _wp.from_torch(w_f, requires_grad=False),
                    _wp.from_torch(mean, requires_grad=False),
                    _wp.from_torch(rstd, requires_grad=False),
                    dx_v,
                    _wp.from_torch(part_dw.reshape(-1), requires_grad=False),
                    _wp.from_torch(part_db.reshape(-1), requires_grad=False),
                    N,
                    F_dim,
                    0,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
        else:
            warps_per_blk = 4
            bdim = warps_per_blk * 32
            grid = min(256, max(1, (N + warps_per_blk - 1) // warps_per_blk))
            part_dw = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
            part_db = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
            _wp.launch(
                _ln_bf16out_bwd_kernel,
                dim=grid * bdim,
                block_dim=bdim,
                inputs=[
                    _as_wp_u16_view(x_2d),
                    _as_wp_u16_view(dy_2d),
                    _wp.from_torch(w_f, requires_grad=False),
                    _wp.from_torch(mean, requires_grad=False),
                    _wp.from_torch(rstd, requires_grad=False),
                    _as_wp_u16_view(dx_2d),
                    _wp.from_torch(part_dw.reshape(-1), requires_grad=False),
                    _wp.from_torch(part_db.reshape(-1), requires_grad=False),
                    N,
                    F_dim,
                    1 if x_2d.dtype == torch.bfloat16 else 0,
                    1 if dy_2d.dtype == torch.bfloat16 else 0,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
        dw, db = _launch_ln_bwd_dwb_reduce(
            part_dw, part_db, grid, F_dim, ctx.w_dtype, ctx.b_dtype,
            bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2]),
            dev, wp_dev, wp_stream,
        )
        dx = dx_2d.view(orig_shape) if ctx.needs_input_grad[0] else None
        return dx, dw, db, None


class _AddLayerNormBF16OutFn(torch.autograd.Function):
    """Fused residual add + LayerNorm (FP32 accum -> BF16 sum_out & BF16 ln_out).

    In backward, d_a == d_b == d_sum_in + d_ln(sum_out), computed once in registers
    and returned as a shared tensor to both input branches with zero extra add kernel.
    """

    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = a.shape
        F_dim = int(orig_shape[-1])
        a_2d = _ensure_aligned16(a.reshape(-1, F_dim).contiguous())
        b_2d = _ensure_aligned16(b.reshape(-1, F_dim).contiguous())
        N = int(a_2d.shape[0])
        w_f = weight.contiguous()
        b_f = bias.contiguous()
        if w_f.dtype != torch.float32:
            w_f = w_f.float()
        if b_f.dtype != torch.float32:
            b_f = b_f.float()
        w_f = _ensure_aligned16(w_f)
        b_f = _ensure_aligned16(b_f)
        dev = a_2d.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        sum_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
        y_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
        mean = torch.empty((N,), dtype=torch.float32, device=dev)
        rstd = torch.empty((N,), dtype=torch.float32, device=dev)
        grps = 4
        bdim = grps * 64
        grid = max(1, (N + grps - 1) // grps)
        _wp.launch(
            _add_ln_bf16out_fwd_vec8_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(a_2d),
                _as_wp_u16_view(b_2d),
                _wp.from_torch(w_f, requires_grad=False),
                _wp.from_torch(b_f, requires_grad=False),
                _as_wp_u16_view(sum_2d),
                _as_wp_u16_view(y_2d),
                _wp.from_torch(mean, requires_grad=False),
                _wp.from_torch(rstd, requires_grad=False),
                N,
                F_dim,
                float(eps),
                1,
                1,
                1,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        ctx.save_for_backward(sum_2d, w_f, mean, rstd)
        ctx.orig_shape = orig_shape
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        return sum_2d.view(orig_shape), y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_sum: torch.Tensor | None, grad_out: torch.Tensor | None):
        sum_2d, w_f, mean, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N, F_dim = int(sum_2d.shape[0]), int(sum_2d.shape[1])
        need_ab = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        need_w = bool(ctx.needs_input_grad[2])
        need_b = bool(ctx.needs_input_grad[3])
        if grad_out is None:
            if not need_ab:
                return None, None, None, None, None
            gs = grad_sum.reshape(orig_shape) if grad_sum is not None else None
            return (
                gs if ctx.needs_input_grad[0] else None,
                gs if ctx.needs_input_grad[1] else None,
                None,
                None,
                None,
            )
        dy_2d = grad_out.reshape(N, F_dim).contiguous()
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy_2d = _ensure_aligned16(dy_2d)
        has_dsum = grad_sum is not None
        if has_dsum:
            ds_2d = grad_sum.reshape(N, F_dim).contiguous()
            if ds_2d.dtype != torch.bfloat16:
                ds_2d = ds_2d.to(torch.bfloat16)
            ds_2d = _ensure_aligned16(ds_2d)
        dev = sum_2d.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        dsum_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
        grps = 2
        bdim = grps * 64
        grid = min(340, max(1, (N + grps - 1) // grps))
        part_dw = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
        part_db = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
        dsum_v = _as_wp_u16_view(dsum_2d)
        dsi_v = _as_wp_u16_view(ds_2d) if has_dsum else dsum_v
        _wp.launch(
            _add_ln_bf16out_bwd_vec8_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(sum_2d),
                _as_wp_u16_view(dy_2d),
                dsi_v,
                _wp.from_torch(w_f, requires_grad=False),
                _wp.from_torch(mean, requires_grad=False),
                _wp.from_torch(rstd, requires_grad=False),
                dsum_v,
                _wp.from_torch(part_dw.reshape(-1), requires_grad=False),
                _wp.from_torch(part_db.reshape(-1), requires_grad=False),
                N,
                F_dim,
                1 if has_dsum else 0,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        dw, db = _launch_ln_bwd_dwb_reduce(
            part_dw, part_db, grid, F_dim, ctx.w_dtype, ctx.b_dtype,
            need_w, need_b, dev, wp_dev, wp_stream,
        )
        d_ab = dsum_2d.view(orig_shape) if need_ab else None
        return (
            d_ab if ctx.needs_input_grad[0] else None,
            d_ab if ctx.needs_input_grad[1] else None,
            dw,
            db,
            None,
        )


def _fast_layer_norm_bf16out(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    """Use fused FP32-accum -> BF16-out LayerNorm under CUDA bf16 autocast; exact fallback otherwise."""
    if (
        x.is_cuda
        and x.numel() > 0
        and x.dtype in (torch.bfloat16, torch.float32)
        and int(x.shape[-1]) <= 512
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.device == x.device
        and norm.bias.device == x.device
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and _ensure_wp_norm()
    ):
        if not torch.is_grad_enabled() and _can_wp_vec8_bf16(x, int(x.shape[-1])) and x.is_contiguous():
            orig_shape = x.shape
            F_dim = int(orig_shape[-1])
            x_2d = x.reshape(-1, F_dim)
            N = int(x_2d.shape[0])
            w_f = norm.weight.contiguous()
            b_f = norm.bias.contiguous()
            if w_f.dtype != torch.float32:
                w_f = w_f.float()
            if b_f.dtype != torch.float32:
                b_f = b_f.float()
            w_f = _ensure_aligned16(w_f)
            b_f = _ensure_aligned16(b_f)
            dev = x_2d.device
            y_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
            dummy_s = torch.empty((1,), dtype=torch.float32, device=dev)
            grps = 4
            bdim = grps * 64
            grid = max(1, (N + grps - 1) // grps)
            def _run_ln_nograd() -> torch.Tensor:
                x_v = _as_wp_u16_view(x_2d)
                _wp.launch(
                    _add_ln_bf16out_fwd_vec8_kernel,
                    dim=grid * bdim,
                    block_dim=bdim,
                    inputs=[
                        x_v,
                        x_v,
                        _wp.from_torch(w_f, requires_grad=False),
                        _wp.from_torch(b_f, requires_grad=False),
                        _as_wp_u16_view(y_2d),
                        _as_wp_u16_view(y_2d),
                        _wp.from_torch(dummy_s, requires_grad=False),
                        _wp.from_torch(dummy_s, requires_grad=False),
                        N,
                        F_dim,
                        float(norm.eps),
                        0,
                        0,
                        0,
                    ],
                    device=f"cuda:{dev.index or 0}",
                    stream=_wp.stream_from_torch(torch.cuda.current_stream(dev)),
                )
                return y_2d.view(orig_shape)

            if "ln_nograd_vec8" in _wp_norm_verified_ops:
                return _run_ln_nograd()
            out = _wp_call_first("ln_nograd_vec8", _run_ln_nograd)
            return norm(x) if out is _WP_FAILED else out
        if "ln_autograd" in _wp_norm_verified_ops:
            return _LayerNormBF16OutFn.apply(x, norm.weight, norm.bias, norm.eps)
        out = _wp_call_first("ln_autograd", _LayerNormBF16OutFn.apply, x, norm.weight, norm.bias, norm.eps)
        if out is not _WP_FAILED:
            return out
    return norm(x)


class _BiasSiLUFn(torch.autograd.Function):
    """Fused (x + bias) -> SiLU in BF16 (training only; avoids PyTorch dy.sum(0) dbias pass)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        F_dim = int(orig_shape[-1])
        x_2d = _ensure_aligned16(x.reshape(-1, F_dim).contiguous())
        N = int(x_2d.shape[0])
        b_f = bias.contiguous()
        if b_f.dtype != torch.float32:
            b_f = b_f.float()
        b_f = _ensure_aligned16(b_f)
        dev = x_2d.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        y_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
        F8 = F_dim >> 3
        bdim = F8 * 4
        grid = min(1024, max(1, (N + 3) // 4))
        _wp.launch(
            _bias_silu_fwd_vec8_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(x_2d),
                _wp.from_torch(b_f, requires_grad=False),
                _as_wp_u16_view(y_2d),
                N,
                F_dim,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        ctx.save_for_backward(x_2d, b_f)
        ctx.orig_shape = orig_shape
        ctx.b_dtype = bias.dtype
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, b_f = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N, F_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        dy_2d = grad_out.reshape(N, F_dim).contiguous()
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy_2d = _ensure_aligned16(dy_2d)
        dev = x_2d.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        dx_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
        F8 = F_dim >> 3
        bdim = F8 * 4
        grid = min(340 if F_dim <= 384 else 170, max(1, (N + 3) // 4))
        part_db = torch.empty((grid, F_dim), dtype=torch.float32, device=dev)
        _wp.launch(
            _bias_silu_bwd_vec8_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(x_2d),
                _as_wp_u16_view(dy_2d),
                _wp.from_torch(b_f, requires_grad=False),
                _as_wp_u16_view(dx_2d),
                _wp.from_torch(part_db.reshape(-1), requires_grad=False),
                N,
                F_dim,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        db = None
        if ctx.needs_input_grad[1]:
            db_f = torch.empty((F_dim,), dtype=torch.float32, device=dev)
            r_bdim = 128
            r_grid = max(1, (F_dim + r_bdim - 1) // r_bdim)
            _wp.launch(
                _bias_silu_db_reduce_kernel,
                dim=r_grid * r_bdim,
                block_dim=r_bdim,
                inputs=[
                    _wp.from_torch(part_db.reshape(-1), requires_grad=False),
                    _wp.from_torch(db_f, requires_grad=False),
                    grid,
                    F_dim,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
            db = db_f if db_f.dtype == ctx.b_dtype else db_f.to(ctx.b_dtype)
        dx = dx_2d.view(orig_shape) if ctx.needs_input_grad[0] else None
        return dx, db


def _fast_linear_bias_silu(x: torch.Tensor, fc: nn.Linear, act: nn.Module) -> torch.Tensor:
    """Use fused Bias+SiLU only during grad-enabled BF16 training (wins on bwd & fwd+bwd)."""
    out_f = int(fc.out_features)
    if (
        torch.is_grad_enabled()
        and x.is_cuda
        and x.numel() > 0
        and x.dtype == torch.bfloat16
        and fc.bias is not None
        and fc.weight.device == x.device
        and fc.bias.device == x.device
        and (fc.bias.requires_grad or x.requires_grad or fc.weight.requires_grad)
        and out_f <= 512
        and (out_f & 63) == 0
        and (fc.weight.dtype in (torch.bfloat16, torch.float32))
        and (fc.bias.dtype in (torch.bfloat16, torch.float32))
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and isinstance(act, nn.SiLU)
        and _ensure_wp_norm()
    ):
        mm = F.linear(x, fc.weight, None)
        if mm.dtype == torch.bfloat16 and (mm.data_ptr() & 15) == 0:
            if "bias_silu" in _wp_norm_verified_ops:
                return _BiasSiLUFn.apply(mm, fc.bias)
            out = _wp_call_first("bias_silu", _BiasSiLUFn.apply, mm, fc.bias)
            if out is not _WP_FAILED:
                return out
        return act(mm + fc.bias)
    return act(fc(x))


def _fast_add_layer_norm_bf16out(
    a: torch.Tensor,
    b: torch.Tensor,
    norm: nn.LayerNorm,
    *,
    need_sum: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Fused (a + b, LayerNorm(a + b)) under CUDA bf16 autocast; exact fallback otherwise."""
    if (
        a.is_cuda
        and b.device == a.device
        and a.numel() > 0
        and a.shape == b.shape
        and _can_wp_vec8_bf16(a, int(a.shape[-1]))
        and _can_wp_vec8_bf16(b, int(b.shape[-1]))
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.device == a.device
        and norm.bias.device == a.device
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and _ensure_wp_norm()
    ):
        if not torch.is_grad_enabled() and a.is_contiguous() and b.is_contiguous():
            orig_shape = a.shape
            F_dim = int(orig_shape[-1])
            a_2d = a.reshape(-1, F_dim)
            b_2d = b.reshape(-1, F_dim)
            N = int(a_2d.shape[0])
            w_f = norm.weight.contiguous()
            b_f = norm.bias.contiguous()
            if w_f.dtype != torch.float32:
                w_f = w_f.float()
            if b_f.dtype != torch.float32:
                b_f = b_f.float()
            w_f = _ensure_aligned16(w_f)
            b_f = _ensure_aligned16(b_f)
            dev = a_2d.device
            y_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev)
            sum_2d = torch.empty((N, F_dim), dtype=torch.bfloat16, device=dev) if need_sum else y_2d
            dummy_s = torch.empty((1,), dtype=torch.float32, device=dev)
            grps = 4
            bdim = grps * 64
            grid = max(1, (N + grps - 1) // grps)
            def _run_add_ln_nograd():
                _wp.launch(
                    _add_ln_bf16out_fwd_vec8_kernel,
                    dim=grid * bdim,
                    block_dim=bdim,
                    inputs=[
                        _as_wp_u16_view(a_2d),
                        _as_wp_u16_view(b_2d),
                        _wp.from_torch(w_f, requires_grad=False),
                        _wp.from_torch(b_f, requires_grad=False),
                        _as_wp_u16_view(sum_2d),
                        _as_wp_u16_view(y_2d),
                        _wp.from_torch(dummy_s, requires_grad=False),
                        _wp.from_torch(dummy_s, requires_grad=False),
                        N,
                        F_dim,
                        float(norm.eps),
                        1,
                        1 if need_sum else 0,
                        0,
                    ],
                    device=f"cuda:{dev.index or 0}",
                    stream=_wp.stream_from_torch(torch.cuda.current_stream(dev)),
                )
                return (sum_2d.view(orig_shape) if need_sum else None), y_2d.view(orig_shape)

            if "add_ln_nograd" in _wp_norm_verified_ops:
                return _run_add_ln_nograd()
            out = _wp_call_first("add_ln_nograd", _run_add_ln_nograd)
            if out is not _WP_FAILED:
                return out
        elif a.is_contiguous() and b.is_contiguous():
            if "add_ln_autograd" in _wp_norm_verified_ops:
                return _AddLayerNormBF16OutFn.apply(a, b, norm.weight, norm.bias, norm.eps)
            out = _wp_call_first("add_ln_autograd", _AddLayerNormBF16OutFn.apply, a, b, norm.weight, norm.bias, norm.eps)
            if out is not _WP_FAILED:
                return out
    s = a + b
    return (s if need_sum else None), _fast_layer_norm_bf16out(s, norm)


class _HLGaussBandedCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        popart_mu: torch.Tensor | None,
        popart_std: torch.Tensor | None,
        row_stride: int,
        head_off: int,
        target_stride: int,
        target_off: int,
        popart_idx: int,
        vmin: float,
        vmax: float,
        dw: float,
        inv_denom: float,
        half_band: int,
        bins: int,
    ) -> torch.Tensor:
        N = int(logits.shape[0])
        dev = logits.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        use_popart = 1 if (popart_mu is not None and popart_std is not None) else 0
        mu_buf = popart_mu if use_popart else targets[:1]
        sd_buf = popart_std if use_popart else targets[:1]
        lse = torch.empty((N,), dtype=torch.float32, device=dev)
        loss_row = torch.empty((N,), dtype=torch.float32, device=dev)
        warps_per_blk = 8
        bdim = warps_per_blk * 32
        grid = max(1, (N + warps_per_blk - 1) // warps_per_blk)
        _wp.launch(
            _hl_gauss_ce_fwd_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(logits),
                _wp.from_torch(targets.reshape(-1), requires_grad=False),
                _wp.from_torch(mu_buf.reshape(-1), requires_grad=False),
                _wp.from_torch(sd_buf.reshape(-1), requires_grad=False),
                _wp.from_torch(lse, requires_grad=False),
                _wp.from_torch(loss_row, requires_grad=False),
                N,
                bins,
                row_stride,
                head_off,
                target_stride,
                target_off,
                use_popart,
                popart_idx,
                vmin,
                vmax,
                dw,
                1.0 / dw,
                inv_denom,
                half_band,
                1 if logits.dtype == torch.bfloat16 else 0,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        ctx.save_for_backward(logits, targets, mu_buf, sd_buf, lse)
        ctx.meta = (
            N, bins, row_stride, head_off, target_stride, target_off,
            use_popart, popart_idx, vmin, vmax, dw, inv_denom, half_band,
        )
        return loss_row.mean()

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        logits, targets, mu_buf, sd_buf, lse = ctx.saved_tensors
        (
            N, bins, row_stride, head_off, target_stride, target_off,
            use_popart, popart_idx, vmin, vmax, dw, inv_denom, half_band,
        ) = ctx.meta
        dev = logits.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        gl = grad_loss.detach().to(device=dev, dtype=torch.float32).reshape(1).contiguous()
        dlogits = torch.empty((N, bins), dtype=logits.dtype, device=dev)
        warps_per_blk = 8
        bdim = warps_per_blk * 32
        grid = max(1, (N + warps_per_blk - 1) // warps_per_blk)
        _wp.launch(
            _hl_gauss_ce_bwd_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(logits),
                _wp.from_torch(targets.reshape(-1), requires_grad=False),
                _wp.from_torch(mu_buf.reshape(-1), requires_grad=False),
                _wp.from_torch(sd_buf.reshape(-1), requires_grad=False),
                _wp.from_torch(lse, requires_grad=False),
                _wp.from_torch(gl, requires_grad=False),
                _as_wp_u16_view(dlogits),
                N,
                bins,
                row_stride,
                head_off,
                bins,
                0,
                target_stride,
                target_off,
                use_popart,
                popart_idx,
                vmin,
                vmax,
                dw,
                1.0 / dw,
                inv_denom,
                half_band,
                1 if logits.dtype == torch.bfloat16 else 0,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        return (dlogits,) + (None,) * 14


class _HLGaussBandedCETwinFn(torch.autograd.Function):
    """Exact stacked [N, 2, bins] twin-head banded HL-Gauss CE (zero-memset bwd)."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        popart_mu: torch.Tensor | None,
        popart_std: torch.Tensor | None,
        vmin: float,
        vmax: float,
        dw: float,
        inv_denom: float,
        half_band: int,
        bins: int,
    ) -> torch.Tensor:
        N = int(logits.shape[0])
        dev = logits.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        use_popart = 1 if (popart_mu is not None and popart_std is not None) else 0
        mu_buf = popart_mu if use_popart else targets[:1]
        sd_buf = popart_std if use_popart else targets[:1]
        lse_s = torch.empty((N,), dtype=torch.float32, device=dev)
        lse_l = torch.empty((N,), dtype=torch.float32, device=dev)
        loss_s = torch.empty((N,), dtype=torch.float32, device=dev)
        loss_l = torch.empty((N,), dtype=torch.float32, device=dev)
        warps_per_blk = 8
        bdim = warps_per_blk * 32
        grid = max(1, (N + warps_per_blk - 1) // warps_per_blk)
        wp_logits = _as_wp_u16_view(logits)
        wp_targets = _wp.from_torch(targets.reshape(-1), requires_grad=False)
        wp_mu = _wp.from_torch(mu_buf.reshape(-1), requires_grad=False)
        wp_sd = _wp.from_torch(sd_buf.reshape(-1), requires_grad=False)
        z_bf16 = 1 if logits.dtype == torch.bfloat16 else 0
        inv_dw = 1.0 / dw
        for head_idx, head_off, lse_buf, loss_buf in ((0, 0, lse_s, loss_s), (1, bins, lse_l, loss_l)):
            _wp.launch(
                _hl_gauss_ce_fwd_kernel,
                dim=grid * bdim,
                block_dim=bdim,
                inputs=[
                    wp_logits, wp_targets, wp_mu, wp_sd,
                    _wp.from_torch(lse_buf, requires_grad=False),
                    _wp.from_torch(loss_buf, requires_grad=False),
                    N, bins, 2 * bins, head_off, 2, head_idx,
                    use_popart, head_idx, vmin, vmax, dw, inv_dw, inv_denom, half_band, z_bf16,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
        ctx.save_for_backward(logits, targets, mu_buf, sd_buf, lse_s, lse_l)
        ctx.meta = (N, bins, use_popart, vmin, vmax, dw, inv_denom, half_band)
        return 0.5 * (loss_s.mean() + loss_l.mean())

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        logits, targets, mu_buf, sd_buf, lse_s, lse_l = ctx.saved_tensors
        N, bins, use_popart, vmin, vmax, dw, inv_denom, half_band = ctx.meta
        dev = logits.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        gl = (0.5 * grad_loss.detach().to(device=dev, dtype=torch.float32)).reshape(1).contiguous()
        dlogits = torch.empty_like(logits)
        warps_per_blk = 8
        bdim = warps_per_blk * 32
        grid = max(1, (N + warps_per_blk - 1) // warps_per_blk)
        wp_logits = _as_wp_u16_view(logits)
        wp_dlogits = _as_wp_u16_view(dlogits)
        wp_targets = _wp.from_torch(targets.reshape(-1), requires_grad=False)
        wp_mu = _wp.from_torch(mu_buf.reshape(-1), requires_grad=False)
        wp_sd = _wp.from_torch(sd_buf.reshape(-1), requires_grad=False)
        wp_gl = _wp.from_torch(gl, requires_grad=False)
        z_bf16 = 1 if logits.dtype == torch.bfloat16 else 0
        inv_dw = 1.0 / dw
        for head_idx, head_off, lse_buf in ((0, 0, lse_s), (1, bins, lse_l)):
            _wp.launch(
                _hl_gauss_ce_bwd_kernel,
                dim=grid * bdim,
                block_dim=bdim,
                inputs=[
                    wp_logits, wp_targets, wp_mu, wp_sd,
                    _wp.from_torch(lse_buf, requires_grad=False),
                    wp_gl, wp_dlogits,
                    N, bins, 2 * bins, head_off, 2 * bins, head_off, 2, head_idx,
                    use_popart, head_idx, vmin, vmax, dw, inv_dw, inv_denom, half_band, z_bf16,
                ],
                device=wp_dev,
                stream=wp_stream,
            )
        return (dlogits,) + (None,) * 9


class _MultiHeadLogpEntFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits_c = logits.contiguous()
        actions_c = actions.contiguous()
        N = int(logits_c.shape[0])
        dev = logits_c.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        logp_out = torch.empty((N,), dtype=torch.float32, device=dev)
        ent_out = torch.empty((N,), dtype=torch.float32, device=dev)
        bdim = 256
        grid = max(1, (N + bdim - 1) // bdim)
        _wp.launch(
            _mh_logp_ent_fwd_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(logits_c),
                _as_wp_i32_view(actions_c),
                _wp.from_torch(logp_out, requires_grad=False),
                _wp.from_torch(ent_out, requires_grad=False),
                N,
                1 if logits_c.dtype == torch.bfloat16 else 0,
                1 if actions_c.dtype == torch.int64 else 0,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        ctx.save_for_backward(logits_c, actions_c)
        return logp_out, ent_out

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor, grad_ent: torch.Tensor):
        logits_c, actions_c = ctx.saved_tensors
        N = int(logits_c.shape[0])
        dev = logits_c.device
        wp_dev = f"cuda:{dev.index or 0}"
        wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
        gl = (
            torch.zeros((N,), dtype=torch.float32, device=dev)
            if grad_logp is None
            else grad_logp.to(device=dev, dtype=torch.float32).contiguous()
        )
        ge = (
            torch.zeros((N,), dtype=torch.float32, device=dev)
            if grad_ent is None
            else grad_ent.to(device=dev, dtype=torch.float32).contiguous()
        )
        dlogits = torch.empty_like(logits_c)
        bdim = 256
        grid = max(1, (N + bdim - 1) // bdim)
        _wp.launch(
            _mh_logp_ent_bwd_kernel,
            dim=grid * bdim,
            block_dim=bdim,
            inputs=[
                _as_wp_u16_view(logits_c),
                _as_wp_i32_view(actions_c),
                _wp.from_torch(gl, requires_grad=False),
                _wp.from_torch(ge, requires_grad=False),
                _as_wp_u16_view(dlogits),
                N,
                1 if logits_c.dtype == torch.bfloat16 else 0,
                1 if actions_c.dtype == torch.int64 else 0,
            ],
            device=wp_dev,
            stream=wp_stream,
        )
        return dlogits, None


def _multihead_logp_entropy(
    logits: torch.Tensor,
    action: torch.Tensor,
    heads: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        logits.is_cuda
        and logits.ndim == 2
        and logits.shape[0] > 0
        and logits.dtype in (torch.bfloat16, torch.float32)
        and action.device == logits.device
        and action.ndim == 2
        and action.dtype in (torch.int64, torch.int32)
        and len(heads) == 5
        and list(heads) == [4, 3, 2, 2, 2]
        and _ensure_wp_norm()
    ):
        if "mh_logp_ent" in _wp_norm_verified_ops:
            return _MultiHeadLogpEntFn.apply(logits, action)
        out = _wp_call_first("mh_logp_ent", _MultiHeadLogpEntFn.apply, logits, action)
        if out is not _WP_FAILED:
            return out
    parts = logits.split(list(heads), dim=-1)
    logps = [torch.log_softmax(p.float(), dim=-1) for p in parts]
    logp = sum(lp.gather(-1, action[:, i : i + 1]).squeeze(-1) for i, lp in enumerate(logps))
    entropy = sum(-(lp.exp() * lp).sum(-1) for lp in logps)
    return logp, entropy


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
        return x + self.fc2(self.act(self.fc1(_fast_layer_norm_bf16out(x, self.norm))))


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
            self._critic_vmin = vmin
            self._critic_vmax = vmax
            self._critic_sigma_ratio = float(critic_sigma_ratio)
            self._critic_dw = (vmax - vmin) / float(self.critic_bins)
            self.critic_sigma = float(critic_sigma_ratio) * self._critic_dw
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
        self._obs_inv_std: torch.Tensor | None = None
        self._obs_inv_std_src: torch.Tensor | None = None
        self._obs_inv_std_ver: int = -1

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
        feat_dim = int(x_flat.shape[-1])
        use_wp = (
            x_flat.is_cuda
            and x_flat.dtype == torch.float32
            and feat_dim <= 128
            and self.obs_mean.is_cuda
            and self.obs_mean.device == x_flat.device
            and self.obs_var.device == x_flat.device
            and self.obs_count.device == x_flat.device
            and self.obs_mean.dtype == torch.float32
            and self.obs_var.dtype == torch.float32
            and self.obs_count.dtype == torch.float32
            and self.obs_mean.is_contiguous()
            and self.obs_var.is_contiguous()
            and self.obs_count.is_contiguous()
            and _ensure_wp_norm()
        )
        if use_wp:
            with torch.no_grad():
                dev = x_flat.device
                wp_dev = f"cuda:{dev.index or 0}"
                bdim = 96 if feat_dim <= 96 else 128
                grid = min(1024, max(1, (n_rows + 255) // 256))
                part_mean = torch.empty(grid * feat_dim, dtype=torch.float64, device=dev)
                part_m2 = torch.empty(grid * feat_dim, dtype=torch.float64, device=dev)
                part_cnt = torch.empty(grid, dtype=torch.float64, device=dev)

                def _launch_update_norm() -> None:
                    wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
                    _wp.launch(
                        _norm_pass1_kernel,
                        dim=grid * bdim,
                        block_dim=bdim,
                        inputs=[
                            _wp.from_torch(x_flat, requires_grad=False),
                            n_rows,
                            feat_dim,
                            int(x_flat.stride(0)),
                            int(x_flat.stride(1)),
                            _wp.from_torch(part_mean, requires_grad=False),
                            _wp.from_torch(part_m2, requires_grad=False),
                            _wp.from_torch(part_cnt, requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )
                    _wp.launch(
                        _norm_combine_kernel,
                        dim=bdim,
                        block_dim=bdim,
                        inputs=[
                            grid,
                            feat_dim,
                            _wp.from_torch(part_mean, requires_grad=False),
                            _wp.from_torch(part_m2, requires_grad=False),
                            _wp.from_torch(part_cnt, requires_grad=False),
                            _wp.from_torch(self.obs_mean, requires_grad=False),
                            _wp.from_torch(self.obs_var, requires_grad=False),
                            _wp.from_torch(self.obs_count.reshape(1), requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )

                if "norm_update" in _wp_norm_verified_ops:
                    _launch_update_norm()
                    self._obs_inv_std = None
                    return
                if _wp_call_first("norm_update", _launch_update_norm) is not _WP_FAILED:
                    self._obs_inv_std = None
                    return
        # CPU / non-float32 / wide-feature fallback: chunk over dim 0 to avoid full-tensor
        # torch.isfinite temp spikes, accumulating moments in float64 via Chan's update.
        stats = self.compute_norm_batch_stats(x_flat)
        self.commit_norm_batch_stats(stats)

    def compute_norm_batch_stats(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Compute (mean, var, count) for x without mutating obs_mean/obs_var/obs_count."""
        if x.ndim == 0 or x.shape[-1] == 0:
            return None
        x_flat = x.detach().reshape(-1, x.shape[-1])
        if x_flat.shape[-1] != self.norm_dim:
            x_flat = x_flat[:, :self.norm_dim]
        n_rows = int(x_flat.shape[0])
        if n_rows == 0:
            return None
        feat_dim = int(x_flat.shape[-1])
        use_wp = (
            x_flat.is_cuda
            and x_flat.dtype == torch.float32
            and feat_dim <= 128
            and _ensure_wp_norm()
        )
        if use_wp:
            with torch.no_grad():
                dev = x_flat.device
                wp_dev = f"cuda:{dev.index or 0}"
                bdim = 96 if feat_dim <= 96 else 128
                grid = min(1024, max(1, (n_rows + 255) // 256))
                part_mean = torch.empty(grid * feat_dim, dtype=torch.float64, device=dev)
                part_m2 = torch.empty(grid * feat_dim, dtype=torch.float64, device=dev)
                part_cnt = torch.empty(grid, dtype=torch.float64, device=dev)
                out_mean = torch.empty(feat_dim, dtype=torch.float32, device=dev)
                out_var = torch.empty(feat_dim, dtype=torch.float32, device=dev)
                out_cnt = torch.empty(1, dtype=torch.float64, device=dev)

                def _launch_norm_stats() -> None:
                    wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
                    _wp.launch(
                        _norm_pass1_kernel,
                        dim=grid * bdim,
                        block_dim=bdim,
                        inputs=[
                            _wp.from_torch(x_flat, requires_grad=False),
                            n_rows,
                            feat_dim,
                            int(x_flat.stride(0)),
                            int(x_flat.stride(1)),
                            _wp.from_torch(part_mean, requires_grad=False),
                            _wp.from_torch(part_m2, requires_grad=False),
                            _wp.from_torch(part_cnt, requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )
                    _wp.launch(
                        _norm_stats_only_kernel,
                        dim=bdim,
                        block_dim=bdim,
                        inputs=[
                            grid,
                            feat_dim,
                            _wp.from_torch(part_mean, requires_grad=False),
                            _wp.from_torch(part_m2, requires_grad=False),
                            _wp.from_torch(part_cnt, requires_grad=False),
                            _wp.from_torch(out_mean, requires_grad=False),
                            _wp.from_torch(out_var, requires_grad=False),
                            _wp.from_torch(out_cnt, requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )

                if "norm_stats" in _wp_norm_verified_ops:
                    _launch_norm_stats()
                    return out_mean, out_var, out_cnt
                if _wp_call_first("norm_stats", _launch_norm_stats) is not _WP_FAILED:
                    return out_mean, out_var, out_cnt
        chunk_size = 262144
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
                return None
            mean = b_mean.to(self.obs_mean.dtype)
            var = (b_m2 / b_count).to(self.obs_var.dtype)
            if not (bool(torch.isfinite(mean).all().item()) and bool(torch.isfinite(var).all().item())):
                return None
            cnt_t = torch.tensor([float(b_count)], dtype=torch.float64, device=self.obs_count.device)
            return mean, var, cnt_t

    def commit_norm_batch_stats(
        self,
        stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Merge (mean, var, count) computed by compute_norm_batch_stats into running buffers."""
        if stats is None:
            return
        mean, var, cnt = stats
        feat_dim = int(self.norm_dim)
        use_wp = (
            self.obs_mean.is_cuda
            and mean.device == self.obs_mean.device
            and var.device == self.obs_mean.device
            and cnt.device == self.obs_mean.device
            and self.obs_var.device == self.obs_mean.device
            and self.obs_count.device == self.obs_mean.device
            and mean.dtype == torch.float32
            and var.dtype == torch.float32
            and cnt.dtype == torch.float64
            and feat_dim <= 128
            and self.obs_mean.dtype == torch.float32
            and self.obs_var.dtype == torch.float32
            and self.obs_count.dtype == torch.float32
            and self.obs_mean.is_contiguous()
            and self.obs_var.is_contiguous()
            and self.obs_count.is_contiguous()
            and _ensure_wp_norm()
        )
        if use_wp:
            with torch.no_grad():
                dev = self.obs_mean.device
                wp_dev = f"cuda:{dev.index or 0}"
                bdim = 96 if feat_dim <= 96 else 128
                def _launch_norm_commit() -> None:
                    wp_stream = _wp.stream_from_torch(torch.cuda.current_stream(dev))
                    _wp.launch(
                        _norm_merge_stats_kernel,
                        dim=bdim,
                        block_dim=bdim,
                        inputs=[
                            feat_dim,
                            _wp.from_torch(mean.contiguous(), requires_grad=False),
                            _wp.from_torch(var.contiguous(), requires_grad=False),
                            _wp.from_torch(cnt.reshape(1).contiguous(), requires_grad=False),
                            _wp.from_torch(self.obs_mean, requires_grad=False),
                            _wp.from_torch(self.obs_var, requires_grad=False),
                            _wp.from_torch(self.obs_count.reshape(1), requires_grad=False),
                        ],
                        device=wp_dev,
                        stream=wp_stream,
                    )

                if "norm_commit" in _wp_norm_verified_ops:
                    _launch_norm_commit()
                    self._obs_inv_std = None
                    return
                if _wp_call_first("norm_commit", _launch_norm_commit) is not _WP_FAILED:
                    self._obs_inv_std = None
                    return
        with torch.no_grad():
            b_count = float(cnt.detach().reshape(-1)[0].item())
            if b_count <= 0.0:
                return
            mean_d = mean.to(device=self.obs_mean.device, dtype=self.obs_mean.dtype)
            var_d = var.to(device=self.obs_var.device, dtype=self.obs_var.dtype)
            if not (bool(torch.isfinite(mean_d).all().item()) and bool(torch.isfinite(var_d).all().item())):
                return
            total = self.obs_count + b_count
            delta = mean_d - self.obs_mean
            self.obs_mean += delta * (b_count / total)
            m2 = self.obs_var * self.obs_count + var_d * b_count + delta.pow(2) * (self.obs_count * b_count / total)
            self.obs_var = (m2 / total).clamp(min=1e-4)
            self.obs_count = total
            self._obs_inv_std = None

    def precompute_obs_inv_std(self) -> torch.Tensor:
        """Refresh and return cached 1.0 / (obs_var.sqrt() + 1e-6)."""
        inv_std = 1.0 / (self.obs_var.sqrt() + 1e-6)
        self._obs_inv_std = inv_std
        self._obs_inv_std_src = self.obs_var
        self._obs_inv_std_ver = self.obs_var._version
        return inv_std

    def _get_obs_inv_std(self) -> torch.Tensor:
        cached = self._obs_inv_std
        if (
            cached is not None
            and self._obs_inv_std_src is self.obs_var
            and self._obs_inv_std_ver == self.obs_var._version
            and cached.device == self.obs_var.device
            and cached.dtype == self.obs_var.dtype
        ):
            return cached
        return self.precompute_obs_inv_std()

    def norm_obs_inplace(self, obs_buf: torch.Tensor) -> None:
        """In-place normalize obs_buf using frozen obs_mean/obs_var (dyn_obs_slots == 0 only)."""
        if self.dyn_obs_slots > 0:
            raise ValueError("norm_obs_inplace is only supported when dyn_obs_slots == 0")
        with torch.no_grad():
            inv_std = self._get_obs_inv_std().to(device=obs_buf.device, dtype=obs_buf.dtype)
            mean = self.obs_mean.to(device=obs_buf.device, dtype=obs_buf.dtype)
            obs_buf.sub_(mean).mul_(inv_std).clamp_(-8.0, 8.0)
            torch.nan_to_num(obs_buf, nan=0.0, posinf=8.0, neginf=-8.0, out=obs_buf)

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        inv_std = self._get_obs_inv_std()
        if self.dyn_obs_slots <= 0:
            out = ((x - self.obs_mean) * inv_std).clamp(-8.0, 8.0)
            return torch.nan_to_num(out, nan=0.0, posinf=8.0, neginf=-8.0)
        base = x[..., :self.norm_dim]
        base_out = ((base - self.obs_mean) * inv_std).clamp(-8.0, 8.0)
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

    def _forward_trunk(
        self,
        h: torch.Tensor,
        blocks: nn.ModuleList,
        final_norm: nn.LayerNorm,
    ) -> torch.Tensor:
        if len(blocks) == 0:
            return _fast_layer_norm_bf16out(h, final_norm)
        b0 = blocks[0]
        h_ln = _fast_layer_norm_bf16out(h, b0.norm)
        res = b0.fc2(_fast_linear_bias_silu(h_ln, b0.fc1, b0.act))
        for idx in range(1, len(blocks)):
            blk = blocks[idx]
            h, h_ln = _fast_add_layer_norm_bf16out(h, res, blk.norm, need_sum=True)
            res = blk.fc2(_fast_linear_bias_silu(h_ln, blk.fc1, blk.act))
        _, h_out = _fast_add_layer_norm_bf16out(h, res, final_norm, need_sum=False)
        return h_out

    def _actor_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self._forward_trunk(self.actor_stem(x), self.actor_blocks, self.actor_norm)
        return self.actor_head(h)

    def _critic_raw(self, x: torch.Tensor, *, as_tuple: bool = False):
        h = self._forward_trunk(self.critic_stem(x), self.critic_blocks, self.critic_norm)
        if self.twin_critic:
            v_s = self.critic_head_short(h)
            v_l = self.critic_head_long(h)
            if is_hl_gauss_loss(self.critic_loss):
                if as_tuple:
                    return (v_s, v_l)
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

    def critic_loss_from_logits(
        self,
        raw_out: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if is_hl_gauss_loss(self.critic_loss):
            is_pop = is_popart_hl_gauss_loss(self.critic_loss)
            sigma_ratio = float(getattr(self, "_critic_sigma_ratio", 0.75))
            vmin = float(getattr(self, "_critic_vmin", float(self.critic_edges[0].item())))
            vmax = float(getattr(self, "_critic_vmax", float(self.critic_edges[-1].item())))
            dw = float(getattr(self, "_critic_dw", (vmax - vmin) / float(self.critic_bins)))
            inv_denom = 1.0 / max(1e-6, math.sqrt(2.0) * float(self.critic_sigma))
            can_banded = (
                self.critic_bins >= 16
                and self.critic_bins <= 1024
                and sigma_ratio <= 1.0
                and targets.is_cuda
                and targets.dtype == torch.float32
                and (
                    not is_pop
                    or (
                        self.critic_popart_mean.device == targets.device
                        and self.critic_popart_std.device == targets.device
                        and self.critic_popart_mean.dtype == torch.float32
                        and self.critic_popart_std.dtype == torch.float32
                        and self.critic_popart_mean.is_contiguous()
                        and self.critic_popart_std.is_contiguous()
                    )
                )
                and _ensure_wp_norm()
            )
            half_band = 6 if sigma_ratio <= 0.75 else 9
            if isinstance(raw_out, tuple):
                v_s, v_l = raw_out
                if (
                    can_banded
                    and v_s.device == targets.device
                    and v_l.device == targets.device
                    and v_s.ndim == 2
                    and v_l.ndim == 2
                    and v_s.shape[0] > 0
                    and v_s.dtype in (torch.bfloat16, torch.float32)
                    and v_l.dtype in (torch.bfloat16, torch.float32)
                ):
                    v_sc = v_s.contiguous()
                    v_lc = v_l.contiguous()
                    t_2d = targets.reshape(-1, 2).contiguous()
                    mu_b = self.critic_popart_mean if is_pop else None
                    sd_b = self.critic_popart_std if is_pop else None
                    def _run_hl_tuple():
                        ls = _HLGaussBandedCEFn.apply(
                            v_sc, t_2d, mu_b, sd_b, self.critic_bins, 0, 2, 0, 0,
                            vmin, vmax, dw, inv_denom, half_band, self.critic_bins,
                        )
                        ll = _HLGaussBandedCEFn.apply(
                            v_lc, t_2d, mu_b, sd_b, self.critic_bins, 0, 2, 1, 1,
                            vmin, vmax, dw, inv_denom, half_band, self.critic_bins,
                        )
                        return 0.5 * (ls + ll)

                    if "hl_gauss_tuple" in _wp_norm_verified_ops:
                        return _run_hl_tuple()
                    out = _wp_call_first("hl_gauss_tuple", _run_hl_tuple)
                    if out is not _WP_FAILED:
                        return out
                t = targets.float()
                if is_pop:
                    t = (t - self.critic_popart_mean) / self.critic_popart_std.clamp_min(1e-2)
                tp = hl_gauss_probs(t, self.critic_edges, self.critic_sigma)
                return 0.5 * (
                    F.cross_entropy(v_s.float(), tp[..., 0, :])
                    + F.cross_entropy(v_l.float(), tp[..., 1, :])
                )
            if (
                can_banded
                and raw_out.device == targets.device
                and raw_out.shape[0] > 0
                and raw_out.dtype in (torch.bfloat16, torch.float32)
            ):
                mu_b = self.critic_popart_mean if is_pop else None
                sd_b = self.critic_popart_std if is_pop else None
                if self.twin_critic:
                    logits_c = raw_out.reshape(-1, 2, self.critic_bins).contiguous()
                    t_2d = targets.reshape(-1, 2).contiguous()
                    if "hl_gauss_twin" in _wp_norm_verified_ops:
                        return _HLGaussBandedCETwinFn.apply(
                            logits_c, t_2d, mu_b, sd_b,
                            vmin, vmax, dw, inv_denom, half_band, self.critic_bins,
                        )
                    out = _wp_call_first(
                        "hl_gauss_twin", _HLGaussBandedCETwinFn.apply,
                        logits_c, t_2d, mu_b, sd_b,
                        vmin, vmax, dw, inv_denom, half_band, self.critic_bins,
                    )
                    if out is not _WP_FAILED:
                        return out
                else:
                    logits_c = raw_out.reshape(-1, self.critic_bins).contiguous()
                    t_1d = targets.reshape(-1).contiguous()
                    if "hl_gauss_single" in _wp_norm_verified_ops:
                        return _HLGaussBandedCEFn.apply(
                            logits_c, t_1d, mu_b, sd_b, self.critic_bins, 0, 1, 0, 0,
                            vmin, vmax, dw, inv_denom, half_band, self.critic_bins,
                        )
                    out = _wp_call_first(
                        "hl_gauss_single", _HLGaussBandedCEFn.apply,
                        logits_c, t_1d, mu_b, sd_b, self.critic_bins, 0, 1, 0, 0,
                        vmin, vmax, dw, inv_denom, half_band, self.critic_bins,
                    )
                    if out is not _WP_FAILED:
                        return out
            if self.twin_critic:
                logits = raw_out.reshape(*raw_out.shape[:-2], 2, self.critic_bins).float()
            else:
                logits = raw_out.reshape(*raw_out.shape[:-1], self.critic_bins).float()
            t = targets.float()
            if is_pop:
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

    def evaluate_with_critic_tuple(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        *,
        obs_already_normed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        x = obs if obs_already_normed else self.norm(obs)
        logits = self._actor_logits(x)
        logp, entropy = _multihead_logp_entropy(logits, action, self.heads)
        critic_out = self._critic_raw(x, as_tuple=True)
        return logp, entropy, critic_out

    def evaluate_with_critic_logits(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        *,
        obs_already_normed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = obs if obs_already_normed else self.norm(obs)
        logits = self._actor_logits(x)
        logp, entropy = _multihead_logp_entropy(logits, action, self.heads)
        critic_out = self._critic_raw(x, as_tuple=False)
        return logp, entropy, critic_out

    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logp, entropy, critic_out = self.evaluate_with_critic_logits(obs, action)
        return logp, entropy, self.critic_value_from_logits(critic_out)
