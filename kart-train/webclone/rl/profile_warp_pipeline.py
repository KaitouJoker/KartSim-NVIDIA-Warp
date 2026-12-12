"""Fine-grained CUDA Event, CUPTI, A/B Matrix & Numerical Parity Profiler for KartSim Warp.

Measures:
  1. 2x2 A/B Matrix (FP32/TF32 vs BF16 x Standard LiDAR vs Fast LiDAR) end-to-end FPS & round ms
  2. BF16 numerical parity audit (logp, entropy, value, loss, approx_kl, grad_norm max/mean diff vs FP32)
  3. Fast LiDAR vs Standard LiDAR ray parity audit across all B*11 rays after live driving
  4. Fine-grained Rollout & PPO stage breakdown + Top-20 CUPTI kernels on the fastest mode

Saves reports to:
  webclone/farm/state/warp-profile-report.md
  webclone/farm/state/warp-profile-report.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import warp as wp

RL_DIR = Path(__file__).resolve().parent
WEBCLONE_DIR = RL_DIR.parent
FARM_STATE = WEBCLONE_DIR / "farm" / "state"
GPU_PROFILE_PATH = FARM_STATE / "gpu-profile.json"
REPORT_JSON_PATH = FARM_STATE / "warp-profile-report.json"
REPORT_MD_PATH = FARM_STATE / "warp-profile-report.md"

for _p in (WEBCLONE_DIR, RL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train as train_mod  # noqa: E402
from warp_env.kernels_input_frame import launch_frame_begin, launch_frame_end  # noqa: E402
from warp_env.kernels_rl import (  # noqa: E402
    launch_post_frame,
    launch_rl_auto_reset,
    launch_rl_decision_end,
    launch_rl_decode,
)
from warp_env.kernels_substep import launch_substeps  # noqa: E402
from warp_env.ppo_ops import (  # noqa: E402
    ZeroSyncPpoLearner,
    compute_gae_gpu,
    masked_adam_param_kernel,
    ppo_adam_prepare_kernel,
    ppo_init_round_kernel,
    ppo_kl_latch_and_accum_kernel,
    ppo_pack_summary_kernel,
)
from warp_env.vec_env import (  # noqa: E402
    RolloutGraphRunner,
    WarpKartVecEnv,
    rollout_store_post_step_kernel,
    rollout_store_pre_step_kernel,
)


def _load_active_gpu_profile() -> dict[str, Any]:
    if not GPU_PROFILE_PATH.is_file():
        return {}
    try:
        data = json.loads(GPU_PROFILE_PATH.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    profiles = data.get("profiles") or {}
    active = data.get("activeGpu")
    if active and active in profiles:
        return dict(profiles[active])
    if profiles:
        return dict(next(iter(profiles.values())))
    return {}


class StageTimer:
    """Zero-sync CUDA Event pair accumulator."""

    def __init__(self) -> None:
        self._pairs: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    def start(self, name: str, stream: torch.cuda.Stream) -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return ev

    def stop(self, name: str, start_ev: torch.cuda.Event, stream: torch.cuda.Stream) -> None:
        end_ev = torch.cuda.Event(enable_timing=True)
        end_ev.record(stream)
        self._pairs[name].append((start_ev, end_ev))

    def summarize_ms(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, pairs in self._pairs.items():
            times = [float(s.elapsed_time(e)) for s, e in pairs]
            out[name] = {
                "total_ms": float(sum(times)),
                "avg_ms": float(np.mean(times)) if times else 0.0,
                "calls": len(times),
            }
        return out


def profile_end_to_end(
    runner: RolloutGraphRunner,
    learner: ZeroSyncPpoLearner,
    device: torch.device,
    *,
    T: int,
    B: int,
    epochs: int,
    minibatch: int,
    rounds: int,
) -> dict[str, Any]:
    ev_u0 = torch.cuda.Event(enable_timing=True)
    ev_u1 = torch.cuda.Event(enable_timing=True)

    samples = runner.run_round_async()
    learner.learn_async(
        *samples, gamma=0.997, lam=0.95, epochs=epochs, minibatch=minibatch,
        clip=0.2, entropy_coef=0.01, max_kl=0.03,
    )
    torch.cuda.synchronize(device)
    runner.read_round_stats_after_sync()
    learner.read_metrics_after_sync()

    torch.cuda.reset_peak_memory_stats(device)
    wall_ms_list, sim_ms_list, upd_ms_list, mb_cnt_list = [], [], [], []
    for _ in range(rounds):
        t0 = time.perf_counter()
        samples = runner.run_round_async()
        ev_u0.record()
        learner.learn_async(
            *samples, gamma=0.997, lam=0.95, epochs=epochs, minibatch=minibatch,
            clip=0.2, entropy_coef=0.01, max_kl=0.03,
        )
        ev_u1.record()
        torch.cuda.synchronize(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rstats = runner.read_round_stats_after_sync()
        _, _, _, mb_cnt = learner.read_metrics_after_sync()
        sim_ms = rstats["sim_s"] * 1000.0
        upd_ms = float(ev_u0.elapsed_time(ev_u1))
        wall_ms_list.append(wall_ms)
        sim_ms_list.append(sim_ms)
        upd_ms_list.append(upd_ms)
        mb_cnt_list.append(mb_cnt)

    mean_wall = float(np.mean(wall_ms_list))
    mean_sim = float(np.mean(sim_ms_list))
    mean_upd = float(np.mean(upd_ms_list))
    mean_other = max(0.0, mean_wall - mean_sim - mean_upd)
    steady_fps = (T * B) / (mean_wall / 1000.0)
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return {
        "rounds": rounds,
        "wall_ms": mean_wall,
        "rollout_ms": mean_sim,
        "rollout_pct": 100.0 * mean_sim / mean_wall,
        "ppo_ms": mean_upd,
        "ppo_pct": 100.0 * mean_upd / mean_wall,
        "other_sync_ms": mean_other,
        "other_sync_pct": 100.0 * mean_other / mean_wall,
        "steady_fps": steady_fps,
        "avg_active_minibatches": float(np.mean(mb_cnt_list)),
        "torch_peak_alloc_mb": peak_alloc_mb,
    }


def verify_bf16_parity(
    policy: nn.Module,
    samples: tuple[torch.Tensor, ...],
    device: torch.device,
    *,
    batch_size: int = 262144,
) -> dict[str, float]:
    """Compare FP32(TF32) vs BF16 autocast on the exact same minibatch."""
    obs_buf, act_buf, logp_buf, _, _, val_buf, _ = samples
    n = min(batch_size, obs_buf.shape[0] * obs_buf.shape[1])
    mb_obs = obs_buf.reshape(-1, obs_buf.shape[-1])[:n].detach()
    mb_act = act_buf.reshape(-1, act_buf.shape[-1])[:n].detach()
    mb_old_logp = logp_buf.reshape(-1)[:n].detach()
    mb_ret = val_buf.reshape(-1)[:n].detach()
    mb_adv = torch.randn(n, device=device)

    def _run_one(use_bf16: bool):
        p = copy.deepcopy(policy).to(device)
        p.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logp, ent, val = p.evaluate(mb_obs, mb_act)
        logp, ent, val = logp.float(), ent.float(), val.float()
        a = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
        ratio = (logp - mb_old_logp).exp()
        pi_loss = -torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
        v_loss = 0.5 * (val - mb_ret).pow(2).mean()
        loss = pi_loss + 0.5 * v_loss - 0.01 * ent.mean()
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(p.parameters(), 0.5).item())
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lp2 = p.log_prob(mb_obs, mb_act) if hasattr(p, "log_prob") else p.evaluate(mb_obs, mb_act)[0]
            lr = lp2.float() - mb_old_logp
            kl = float((lr.exp() - 1.0 - lr).mean().item())
        return logp.detach(), ent.detach(), val.detach(), float(loss.item()), kl, grad_norm

    lp32, en32, v32, loss32, kl32, gn32 = _run_one(False)
    lp16, en16, v16, loss16, kl16, gn16 = _run_one(True)
    torch.cuda.synchronize(device)
    return {
        "samples": int(n),
        "logp_mean_abs_diff": float((lp32 - lp16).abs().mean().item()),
        "logp_max_abs_diff": float((lp32 - lp16).abs().max().item()),
        "entropy_mean_abs_diff": float((en32 - en16).abs().mean().item()),
        "value_mean_abs_diff": float((v32 - v16).abs().mean().item()),
        "value_max_abs_diff": float((v32 - v16).abs().max().item()),
        "loss_abs_diff": abs(loss32 - loss16),
        "approx_kl_abs_diff": abs(kl32 - kl16),
        "grad_norm_rel_diff_pct": 100.0 * abs(gn32 - gn16) / max(abs(gn32), 1e-8),
    }


def verify_fast_lidar_parity(
    env: WarpKartVecEnv,
    device: torch.device,
    *,
    drive_steps: int = 20,
) -> dict[str, float]:
    """Compare Standard LiDAR (strict fallback on miss) vs Fast LiDAR (BVH-only) on identical kart poses."""
    saved_fast = env.lidar.fast_lidar
    env.reset_gpu(force_mode=1)
    # Drive with random steering/accel so karts spread across straights, corners, walls, and off-road
    B = env.B
    for _ in range(drive_steps):
        act = torch.stack([
            torch.randint(0, 4, (B,), device=device),
            torch.where(torch.rand(B, device=device) < 0.85, torch.ones(B, dtype=torch.long, device=device), torch.randint(0, 3, (B,), device=device)),
            torch.randint(0, 2, (B,), device=device),
            torch.randint(0, 2, (B,), device=device),
            torch.randint(0, 2, (B,), device=device),
        ], dim=-1)
        env.step_gpu(act)
    torch.cuda.synchronize(device)

    obs_std = torch.zeros_like(env.obs_t)
    obs_fast = torch.zeros_like(env.obs_t)
    wp_std = wp.from_torch(obs_std, requires_grad=False)
    wp_fast = wp.from_torch(obs_fast, requires_grad=False)
    dummy_mask = wp.zeros(B, dtype=int, device=env.wp_device)
    below_std = wp.zeros(B, dtype=float, device=env.wp_device)
    gy_std = wp.zeros(B, dtype=float, device=env.wp_device)
    below_fast = wp.zeros(B, dtype=float, device=env.wp_device)
    gy_fast = wp.zeros(B, dtype=float, device=env.wp_device)

    wp_stream = wp.stream_from_torch(torch.cuda.current_stream(device))

    env.lidar.fast_lidar = 0
    env.lidar.launch_ground_probe(B, env.sim.pos, below_std, gy_std, dummy_mask, use_mask=0, stream=wp_stream)
    env.lidar.launch_lidar(B, env.sim.pos, env.sim.fwd, env.sim.right, gy_std, wp_std, dummy_mask, use_mask=0, stream=wp_stream)

    env.lidar.fast_lidar = 1
    env.lidar.launch_ground_probe(B, env.sim.pos, below_fast, gy_fast, dummy_mask, use_mask=0, stream=wp_stream)
    env.lidar.launch_lidar(B, env.sim.pos, env.sim.fwd, env.sim.right, gy_fast, wp_fast, dummy_mask, use_mask=0, stream=wp_stream)

    torch.cuda.synchronize(device)
    env.lidar.fast_lidar = saved_fast

    dist_diff_m = (obs_std[:, 58:69] - obs_fast[:, 58:69]).abs() * 80.0
    cliff_diff = (obs_std[:, 69:80] != obs_fast[:, 69:80])
    total_rays = int(dist_diff_m.numel())
    dist_mismatch = int((dist_diff_m > 0.01).sum().item())
    cliff_mismatch = int(cliff_diff.sum().item())
    return {
        "total_rays": total_rays,
        "dist_mismatch_gt_1cm_pct": 100.0 * dist_mismatch / max(total_rays, 1),
        "dist_mean_err_m": float(dist_diff_m.mean().item()),
        "dist_max_err_m": float(dist_diff_m.max().item()),
        "cliff_flag_mismatch_pct": 100.0 * cliff_mismatch / max(total_rays, 1),
    }


def profile_rollout_stages(
    runner: RolloutGraphRunner,
    device: torch.device,
    *,
    T: int,
    measure_steps: int,
) -> dict[str, Any]:
    env = runner.env
    stream = runner.stream
    wp_stream = runner.wp_stream
    wp_dev = runner.wp_device
    B = runner.B
    gamma_f64 = float(runner.gamma)
    gamma_f32 = float(runner.gamma)
    base_obs_wp = env.pro_scratch_wp if env.pro_scratch_wp is not None else env.obs_wp
    base_final_obs_wp = env.pro_final_scratch_wp if env.pro_final_scratch_wp is not None else env.final_obs_wp

    timer = StageTimer()
    runner.t_base_t.zero_()
    torch.cuda.synchronize(device)

    with torch.cuda.stream(stream), torch.no_grad():
        for k in range(measure_steps):
            ev = timer.start("policy.act + copy", stream)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=runner.use_bf16):
                act, logp, val = runner.policy.act(env.obs_t)
            env.act_5h_t.copy_(act)
            runner.cur_logp_t.copy_(logp)
            runner.cur_val_t.copy_(val)
            timer.stop("policy.act + copy", ev, stream)

            ev = timer.start("rollout_store_pre_step", stream)
            wp.launch(
                rollout_store_pre_step_kernel,
                dim=B, block_dim=128,
                inputs=[
                    runner.t_base_wp, k,
                    env.obs_wp, env.act_5h_wp, runner.cur_logp_wp, runner.cur_val_wp,
                    runner.obs_buf_wp, runner.act_buf_wp, runner.logp_buf_wp, runner.val_buf_wp,
                ],
                device=wp_dev, stream=wp_stream,
            )
            timer.stop("rollout_store_pre_step", ev, stream)

            ev = timer.start("warp: rl_decode", stream)
            launch_rl_decode(env.rl, env.act_5h_wp, base_obs_wp, stream=wp_stream)
            timer.stop("warp: rl_decode", ev, stream)

            for _ in range(env.repeat):
                ev = timer.start("warp: frame_begin (x repeat)", stream)
                launch_frame_begin(env.sim, env.rl.keys_mask, tick_ms=env.tick_ms, stream=wp_stream)
                timer.stop("warp: frame_begin (x repeat)", ev, stream)

                ev = timer.start("warp: substeps (x repeat)", stream)
                launch_substeps(env.sim, tick_ms=env.tick_ms, stream=wp_stream)
                timer.stop("warp: substeps (x repeat)", ev, stream)

                ev = timer.start("warp: frame_end (x repeat)", stream)
                launch_frame_end(env.sim, stream=wp_stream)
                timer.stop("warp: frame_end (x repeat)", ev, stream)

                ev = timer.start("warp: post_frame (x repeat)", stream)
                launch_post_frame(env.rl, run_rl_follow=1, stream=wp_stream)
                timer.stop("warp: post_frame (x repeat)", ev, stream)

            ev = timer.start("warp: rl_decision_end (obs/lidar/rew)", stream)
            launch_rl_decision_end(
                env.rl, env.lidar,
                base_obs_wp, base_final_obs_wp, env.rew_wp, env.done_wp, env.tail_wp,
                stream=wp_stream,
            )
            timer.stop("warp: rl_decision_end (obs/lidar/rew)", ev, stream)

            ev = timer.start("warp: rl_auto_reset", stream)
            launch_rl_auto_reset(env.rl, env.lidar, base_obs_wp, force_mode=0, stream=wp_stream)
            timer.stop("warp: rl_auto_reset", ev, stream)

            ev = timer.start("policy.value(final_obs) [bootstrap]", stream)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=runner.use_bf16):
                boot_val = runner.policy.value(env.final_obs_t)
            runner.boot_val_t.copy_(boot_val)
            timer.stop("policy.value(final_obs) [bootstrap]", ev, stream)

            ev = timer.start("ret_var_update_f64 [parallel]", stream)
            runner._update_ret_var_parallel(gamma_f64)
            timer.stop("ret_var_update_f64 [parallel]", ev, stream)

            ev = timer.start("rollout_store_post_step", stream)
            wp.launch(
                rollout_store_post_step_kernel,
                dim=B, block_dim=128,
                inputs=[
                    runner.t_base_wp, k, gamma_f32,
                    env.rew_wp, env.done_wp, runner.boot_val_wp,
                    runner.returns_acc_wp, runner.ret_var_wp,
                    runner.rew_buf_wp, runner.done_buf_wp,
                ],
                device=wp_dev, stream=wp_stream,
            )
            timer.stop("rollout_store_post_step", ev, stream)

    stream.synchronize()
    raw = timer.summarize_ms()
    scale = float(T) / float(measure_steps)
    stages = []
    total_scaled_ms = sum(v["total_ms"] * scale for v in raw.values())
    for name, v in raw.items():
        scaled_round_ms = v["total_ms"] * scale
        per_step_ms = v["total_ms"] / float(measure_steps)
        stages.append({
            "stage": name,
            "per_step_ms": per_step_ms,
            "est_round_ms": scaled_round_ms,
            "pct_of_rollout": 100.0 * scaled_round_ms / max(total_scaled_ms, 1e-9),
        })
    stages.sort(key=lambda x: x["est_round_ms"], reverse=True)
    return {
        "measured_steps": measure_steps,
        "scaled_to_T": T,
        "est_eager_round_ms": total_scaled_ms,
        "stages": stages,
    }


def profile_ppo_stages(
    learner: ZeroSyncPpoLearner,
    samples: tuple[torch.Tensor, ...],
    device: torch.device,
    *,
    gamma: float = 0.997,
    lam: float = 0.95,
    epochs: int = 4,
    minibatch: int = 2097152,
    clip: float = 0.2,
    entropy_coef: float = 0.01,
    max_kl: float = 0.03,
    max_grad_norm: float = 0.5,
) -> dict[str, Any]:
    obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value = samples
    stream = torch.cuda.current_stream(device)
    wp_stream = wp.stream_from_torch(stream)
    timer = StageTimer()
    torch.cuda.synchronize(device)

    ev = timer.start("gae_cuda_kernel", stream)
    compute_gae_gpu(
        rew_buf, done_buf, val_buf, last_value,
        gamma=gamma, lam=lam,
        adv_out=learner.adv_buf, ret_out=learner.ret_buf,
        wp_stream=wp_stream,
    )
    timer.stop("gae_cuda_kernel", ev, stream)

    T, B, D = obs_buf.shape
    n_heads = act_buf.shape[-1]
    flat_obs = obs_buf.reshape(T * B, D)
    flat_act = act_buf.reshape(T * B, n_heads)
    flat_logp = logp_buf.reshape(-1)
    flat_adv = learner.adv_buf.reshape(-1)
    flat_ret = learner.ret_buf.reshape(-1)

    wp.launch(
        ppo_init_round_kernel,
        dim=1, block_dim=128,
        inputs=[learner.active_latch_wp, learner.metrics_wp],
        device=learner.wp_dev, stream=wp_stream,
    )

    group0 = learner.optim.param_groups[0]
    lr = float(group0["lr"])
    beta1, beta2 = float(group0["betas"][0]), float(group0["betas"][1])
    eps = float(group0["eps"])
    n_samples = T * B

    for _ in range(epochs):
        ev = timer.start("torch.randperm", stream)
        perm = torch.randperm(n_samples, device=device)
        timer.stop("torch.randperm", ev, stream)

        for idx in perm.split(minibatch):
            ev = timer.start("minibatch_gather (flat_*[idx])", stream)
            mb_obs = flat_obs[idx]
            mb_act = flat_act[idx]
            mb_old_logp = flat_logp[idx]
            mb_adv = flat_adv[idx]
            mb_ret = flat_ret[idx]
            timer.stop("minibatch_gather (flat_*[idx])", ev, stream)

            ev = timer.start("ppo_forward + loss", stream)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=learner.use_bf16):
                logp, entropy, value = learner.policy.evaluate(mb_obs, mb_act)
            logp, entropy, value = logp.float(), entropy.float(), value.float()
            a = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            ratio = (logp - mb_old_logp).exp()
            pi_loss = -torch.min(ratio * a, ratio.clamp(1.0 - clip, 1.0 + clip) * a).mean()
            v_loss = 0.5 * (value - mb_ret).pow(2).mean()
            ent_mean = entropy.mean()
            loss = pi_loss + 0.5 * v_loss - entropy_coef * ent_mean
            timer.stop("ppo_forward + loss", ev, stream)

            ev = timer.start("ppo_backward + grad_clip", stream)
            learner.optim.zero_grad(set_to_none=False)
            loss.backward()
            total_norm = nn.utils.clip_grad_norm_(learner.policy.parameters(), max_grad_norm)
            timer.stop("ppo_backward + grad_clip", ev, stream)

            ev = timer.start("warp_masked_adam", stream)
            total_norm_1d = total_norm.detach().reshape(1)
            wp.launch(
                ppo_adam_prepare_kernel,
                dim=1, block_dim=128,
                inputs=[
                    learner.active_latch_wp,
                    wp.from_torch(total_norm_1d, requires_grad=False),
                    learner.adam_step_wp,
                    learner.step_ok_wp,
                ],
                device=learner.wp_dev, stream=wp_stream,
            )
            for p, numel, p_wp, m_wp, v_wp in learner._param_bindings:
                g = p.grad
                if g is None:
                    continue
                wp.launch(
                    masked_adam_param_kernel,
                    dim=numel, block_dim=128,
                    inputs=[
                        learner.step_ok_wp, learner.adam_step_wp,
                        lr, beta1, beta2, eps,
                        p_wp, wp.from_torch(g.detach().view(-1), requires_grad=False),
                        m_wp, v_wp,
                    ],
                    device=learner.wp_dev, stream=wp_stream,
                )
            timer.stop("warp_masked_adam", ev, stream)

            ev = timer.start("ppo_post_step_kl_eval (actor-only)", stream)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=learner.use_bf16):
                    updated_logp = learner.policy.log_prob(mb_obs, mb_act)
                updated_logp = updated_logp.float()
                log_ratio = updated_logp - mb_old_logp
                approx_kl_1d = (log_ratio.exp() - 1.0 - log_ratio).mean().reshape(1)
                v_loss_1d = v_loss.detach().reshape(1)
                ent_1d = ent_mean.detach().reshape(1)
                wp.launch(
                    ppo_kl_latch_and_accum_kernel,
                    dim=1, block_dim=128,
                    inputs=[
                        learner.active_latch_wp, float(max_kl),
                        wp.from_torch(approx_kl_1d, requires_grad=False),
                        wp.from_torch(v_loss_1d, requires_grad=False),
                        wp.from_torch(ent_1d, requires_grad=False),
                        learner.metrics_wp,
                    ],
                    device=learner.wp_dev, stream=wp_stream,
                )
            timer.stop("ppo_post_step_kl_eval (actor-only)", ev, stream)

    ev = timer.start("policy.update_norm + pack", stream)
    learner.policy.update_norm(flat_obs)
    wp.launch(
        ppo_pack_summary_kernel,
        dim=1, block_dim=128,
        inputs=[learner.metrics_wp, learner.adam_step_wp, learner.pack_wp],
        device=learner.wp_dev, stream=wp_stream,
    )
    learner.pack_pin.copy_(learner.pack_gpu, non_blocking=True)
    timer.stop("policy.update_norm + pack", ev, stream)

    torch.cuda.synchronize(device)
    learner.read_metrics_after_sync()

    raw = timer.summarize_ms()
    total_ms = sum(v["total_ms"] for v in raw.values())
    stages = []
    for name, v in raw.items():
        stages.append({
            "stage": name,
            "total_ms": v["total_ms"],
            "calls": v["calls"],
            "avg_ms": v["avg_ms"],
            "pct_of_ppo": 100.0 * v["total_ms"] / max(total_ms, 1e-9),
        })
    stages.sort(key=lambda x: x["total_ms"], reverse=True)
    return {"total_ppo_ms": total_ms, "stages": stages}


def profile_top_cuda_kernels(
    runner: RolloutGraphRunner,
    learner: ZeroSyncPpoLearner,
    device: torch.device,
    *,
    epochs: int,
    minibatch: int,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception:
        return []

    torch.cuda.synchronize(device)
    try:
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            samples = runner.run_round_async()
            learner.learn_async(
                *samples, gamma=0.997, lam=0.95, epochs=epochs, minibatch=minibatch,
                clip=0.2, entropy_coef=0.01, max_kl=0.03,
            )
            torch.cuda.synchronize(device)
    except Exception as exc:
        print(f"[참고] torch.profiler CUPTI 캡처를 건너뛰었습니다: {exc}", flush=True)
        return []

    runner.read_round_stats_after_sync()
    learner.read_metrics_after_sync()

    rows = []
    total_cuda_us = 0.0
    for item in prof.key_averages():
        dev_us = float(getattr(item, "self_device_time_total", getattr(item, "self_cuda_time_total", 0.0)))
        if dev_us <= 0.0:
            continue
        total_cuda_us += dev_us
        rows.append({
            "kernel": str(item.key),
            "cuda_ms": dev_us / 1000.0,
            "calls": int(item.count),
            "avg_us": dev_us / max(1, int(item.count)),
        })
    rows.sort(key=lambda r: r["cuda_ms"], reverse=True)
    for r in rows:
        r["pct"] = 100.0 * (r["cuda_ms"] * 1000.0) / max(total_cuda_us, 1e-9)
    return rows[:top_n]


def format_markdown_report(report: dict[str, Any]) -> str:
    cfg = report["config"]
    ab = report["ab_matrix"]
    bf16_p = report["bf16_parity"]
    lidar_p = report["lidar_parity"]
    roll = report["rollout_stages"]
    ppo = report["ppo_stages"]
    kernels = report.get("top_cuda_kernels") or []

    base_fps = ab[0]["steady_fps"] if ab else 1.0
    lines = [
        "# KartSim Warp 2차 최적화 A/B & 수치 정합성 프로파일 리포트",
        "",
        f"- **GPU**: {cfg['gpu']} ({cfg['total_vram_mib']} MiB)",
        f"- **설정**: track=`{cfg['track']}`, envs=`{cfg['envs']}`, rollout=`{cfg['rollout']}`, "
        f"minibatch=`{cfg['minibatch']}`, graph-steps=`{cfg['graph_steps']}`, epochs=`{cfg['epochs']}`",
        "",
        "## 1. 2×2 A/B 속도 비교 (FP32/TF32 vs BF16 × 표준 vs 고속 LiDAR)",
        "",
        "| 조합 | 안정 FPS (dec/s) | 기준 대비 | 라운드 (ms) | Rollout (ms) | PPO (ms) | VRAM (MiB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ab:
        gain = 100.0 * (row["steady_fps"] / max(base_fps, 1e-9) - 1.0)
        gain_str = "기준" if row is ab[0] else f"{gain:+.1f}%"
        lines.append(
            f"| **{row['label']}** | {row['steady_fps']:,.1f} | {gain_str} | {row['wall_ms']:.1f} | "
            f"{row['rollout_ms']:.1f} | {row['ppo_ms']:.1f} | {row['torch_peak_alloc_mb']:.0f} |"
        )

    lines.extend([
        "",
        f"## 2. BF16 수치 정합성 검증 (동일 배치 {bf16_p['samples']:,} 샘플, FP32/TF32 대비 오차)",
        "",
        "| 지표 | 오차 | 판정 참고 |",
        "| :--- | ---: | :--- |",
        f"| `logp` 평균 / 최대 절대 오차 | {bf16_p['logp_mean_abs_diff']:.6f} / {bf16_p['logp_max_abs_diff']:.6f} | `1e-2` 미만이면 정책 확률 차이 미미 |",
        f"| `entropy` 평균 절대 오차 | {bf16_p['entropy_mean_abs_diff']:.6f} | - |",
        f"| `value` 평균 / 최대 절대 오차 | {bf16_p['value_mean_abs_diff']:.6f} / {bf16_p['value_max_abs_diff']:.6f} | - |",
        f"| `loss` 절대 오차 | {bf16_p['loss_abs_diff']:.6f} | - |",
        f"| `approx_kl` 절대 오차 | {bf16_p['approx_kl_abs_diff']:.6f} | `max_kl=0.03` 대비 비중 확인 |",
        f"| `grad_norm` 상대 오차 | {bf16_p['grad_norm_rel_diff_pct']:.3f}% | 1% 미만이면 매우 안정적 |",
        "",
        f"## 3. 고속 LiDAR 정합성 검증 (실제 주행 후 전체 {lidar_p['total_rays']:,} 레이 비교)",
        "",
        "| 지표 | 측정값 | 판정 참고 |",
        "| :--- | ---: | :--- |",
        f"| 거리 오차 1cm 초과 레이 비율 | **{lidar_p['dist_mismatch_gt_1cm_pct']:.4f}%** | 0.1% 미만이면 주행 관측 차이 거의 없음 |",
        f"| 평균 거리 오차 | {lidar_p['dist_mean_err_m']:.5f} m | - |",
        f"| 최대 거리 오차 | {lidar_p['dist_max_err_m']:.4f} m | - |",
        f"| 절벽 플래그 불일치 비율 | **{lidar_p['cliff_flag_mismatch_pct']:.4f}%** | - |",
        "",
        f"## 4. 최고속 모드(BF16 + 고속 LiDAR) Rollout 세부 구간 ({roll['measured_steps']}스텝 → T={roll['scaled_to_T']} 환산)",
        "",
        "| 순위 | 구간 | 스텝당 (ms) | 라운드 환산 (ms) | Rollout 내 비중 (%) |",
        "| ---: | :--- | ---: | ---: | ---: |",
    ])
    for i, s in enumerate(roll["stages"], 1):
        lines.append(
            f"| {i} | `{s['stage']}` | {s['per_step_ms']:.3f} | {s['est_round_ms']:.2f} | {s['pct_of_rollout']:.1f}% |"
        )
    lines.extend([
        "",
        "## 5. 최고속 모드(BF16 + 고속 LiDAR) PPO 세부 구간",
        "",
        "| 순위 | 구간 | 합계 (ms) | 호출 횟수 | 호출당 평균 (ms) | PPO 내 비중 (%) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: |",
    ])
    for i, s in enumerate(ppo["stages"], 1):
        lines.append(
            f"| {i} | `{s['stage']}` | {s['total_ms']:.2f} | {s['calls']} | {s['avg_ms']:.3f} | {s['pct_of_ppo']:.1f}% |"
        )
    if kernels:
        lines.extend([
            "",
            "## 6. 최고속 모드 CUPTI GPU 커널 Top-20",
            "",
            "| 순위 | 커널명 | 합계 (ms) | 비중 (%) | 호출 수 | 평균 (us) |",
            "| ---: | :--- | ---: | ---: | ---: | ---: |",
        ])
        for i, k in enumerate(kernels, 1):
            kname = k["kernel"].replace("|", "/")
            if len(kname) > 78:
                kname = kname[:75] + "..."
            lines.append(
                f"| {i} | `{kname}` | {k['cuda_ms']:.2f} | {k['pct']:.1f}% | {k['calls']} | {k['avg_us']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    prof = _load_active_gpu_profile()
    ap = argparse.ArgumentParser(description="KartSim Warp 2차 최적화 A/B 및 수치 정합성 프로파일러")
    ap.add_argument("--track", default=str(prof.get("benchmarkTrack") or "village_R01"))
    ap.add_argument("--envs", type=int, default=int(prof.get("envs") or 32768))
    ap.add_argument("--rollout", type=int, default=int(prof.get("rollout") or 256))
    ap.add_argument("--minibatch", type=int, default=int(prof.get("minibatch") or 2097152))
    ap.add_argument("--graph-steps", type=int, default=int(prof.get("graph_steps") or 64))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--no-cupti", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU를 사용할 수 없습니다.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    gpu_name = props.name
    total_vram_mib = int(round(props.total_memory / (1024 * 1024)))

    print(
        f"=== KartSim Warp 2차 최적화 A/B + 정합성 프로파일러 ===\n"
        f"GPU: {gpu_name} ({total_vram_mib} MiB)\n"
        f"설정: track={args.track} | envs={args.envs} | rollout={args.rollout} | "
        f"minibatch={args.minibatch} | graph-steps={args.graph_steps} | epochs={args.epochs}",
        flush=True,
    )

    env = WarpKartVecEnv(
        args.track, num_envs=args.envs, seed=1, mode="train",
        repeat=2, max_steps=1000, fast_lidar=False, device=device,
    )
    policy = train_mod.Policy(env.obs_dim, heads=[4, 3, 2, 2, 2]).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

    # 1. LiDAR parity check first on dispersed driving poses
    print("\n[1/5] 고속 LiDAR vs 표준 LiDAR 레이 정합성 검증 중...", flush=True)
    lidar_parity = verify_fast_lidar_parity(env, device, drive_steps=20)
    print(
        f"  -> 전체 {lidar_parity['total_rays']:,} 레이 | 1cm 초과 불일치={lidar_parity['dist_mismatch_gt_1cm_pct']:.4f}% "
        f"| 최대 오차={lidar_parity['dist_max_err_m']:.4f} m | 절벽 플래그 불일치={lidar_parity['cliff_flag_mismatch_pct']:.4f}%",
        flush=True,
    )

    # 2. 2x2 A/B speed matrix
    combos = [
        ("FP32(TF32) + 표준 LiDAR", False, False),
        ("BF16 + 표준 LiDAR", True, False),
        ("FP32(TF32) + 고속 LiDAR", False, True),
        ("BF16 + 고속 LiDAR", True, True),
    ]
    ab_matrix = []
    runner = learner = None
    print("\n[2/5] 2x2 A/B 속도 매트릭스 측정 중...", flush=True)
    for idx, (label, use_bf16, fast_lidar) in enumerate(combos, 1):
        if runner is not None:
            del runner, learner
            torch.cuda.empty_cache()
        env.lidar.fast_lidar = 1 if fast_lidar else 0
        env.reset_gpu(force_mode=1)
        torch.cuda.synchronize(device)
        runner = RolloutGraphRunner(
            env, policy, T=args.rollout, gamma=0.997,
            graph_steps=args.graph_steps, use_bf16=use_bf16,
        )
        learner = ZeroSyncPpoLearner(
            policy, optim, T=args.rollout, B=args.envs,
            device=device, use_bf16=use_bf16,
        )
        res = profile_end_to_end(
            runner, learner, device,
            T=args.rollout, B=args.envs, epochs=args.epochs, minibatch=args.minibatch, rounds=args.rounds,
        )
        res["label"] = label
        res["use_bf16"] = use_bf16
        res["fast_lidar"] = fast_lidar
        ab_matrix.append(res)
        print(
            f"  [{idx}/4] {label:26s} -> {res['steady_fps']:10,.1f} dec/s | "
            f"round={res['wall_ms']:.1f}ms (rollout={res['rollout_ms']:.1f}ms, ppo={res['ppo_ms']:.1f}ms)",
            flush=True,
        )

    # 3. BF16 numerical parity on real rollout samples
    print("\n[3/5] BF16 수치 정합성 검증 중 (FP32/TF32 대비)...", flush=True)
    samples = runner.run_round_async()
    torch.cuda.synchronize(device)
    bf16_parity = verify_bf16_parity(policy, samples, device)
    print(
        f"  -> logp 평균오차={bf16_parity['logp_mean_abs_diff']:.6f} | value 평균오차={bf16_parity['value_mean_abs_diff']:.6f} "
        f"| KL 오차={bf16_parity['approx_kl_abs_diff']:.6f} | grad_norm 상대오차={bf16_parity['grad_norm_rel_diff_pct']:.3f}%",
        flush=True,
    )

    # 4. Detailed rollout & PPO stages on fastest combo (runner/learner currently BF16 + Fast LiDAR)
    print("\n[4/5] 최고속 모드(BF16 + 고속 LiDAR) 세부 구간 측정 중...", flush=True)
    rollout_stages = profile_rollout_stages(runner, device, T=args.rollout, measure_steps=args.rollout_steps)
    ppo_stages = profile_ppo_stages(learner, samples, device, epochs=args.epochs, minibatch=args.minibatch)

    top_kernels: list[dict[str, Any]] = []
    if not args.no_cupti:
        print("\n[5/5] 최고속 모드 CUPTI GPU 커널 Top-20 수집 중...", flush=True)
        top_kernels = profile_top_cuda_kernels(
            runner, learner, device,
            epochs=args.epochs, minibatch=args.minibatch, top_n=20,
        )
    else:
        print("\n[5/5] CUPTI 수집 건너뜀 (--no-cupti)", flush=True)

    report = {
        "config": {
            "gpu": gpu_name,
            "total_vram_mib": total_vram_mib,
            "track": args.track,
            "envs": args.envs,
            "rollout": args.rollout,
            "minibatch": args.minibatch,
            "graph_steps": args.graph_steps,
            "epochs": args.epochs,
        },
        "ab_matrix": ab_matrix,
        "bf16_parity": bf16_parity,
        "lidar_parity": lidar_parity,
        "rollout_stages": rollout_stages,
        "ppo_stages": ppo_stages,
        "top_cuda_kernels": top_kernels,
    }

    FARM_STATE.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD_PATH.write_text(format_markdown_report(report), encoding="utf-8")
    print(f"\n[완료] 리포트 저장됨:\n  - {REPORT_MD_PATH}\n  - {REPORT_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
