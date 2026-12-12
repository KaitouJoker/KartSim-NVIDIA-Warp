"""Fine-grained CUDA Event & CUPTI Profiler for KartSim NVIDIA Warp Training Pipeline.

Measures:
  1. End-to-end CUDA Graph Rollout vs ZeroSyncPpoLearner round breakdown (exact train.py config)
  2. Per-stage Rollout breakdown (policy.act, each Warp physics/obs/reset kernel, final_obs bootstrap, ret_var_update_f64, buffer stores)
  3. Per-stage PPO update breakdown (GAE, randperm/gather, forward+loss, backward+clip, Warp Adam, post-step KL evaluate, update_norm)
  4. Top-20 hardware CUDA kernels via torch.profiler (CUPTI) on actual CUDA Graph replay + PPO update

Saves reports to:
  webclone/farm/state/warp-profile-report.md
  webclone/farm/state/warp-profile-report.json
"""
from __future__ import annotations

import argparse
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
    ret_var_update_f64_kernel,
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

    # Warmup 1 full round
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
    peak_resv_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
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
        "torch_peak_reserved_mb": peak_resv_mb,
    }


def profile_rollout_stages(
    runner: RolloutGraphRunner,
    device: torch.device,
    *,
    T: int,
    measure_steps: int,
) -> dict[str, Any]:
    """Measure each sub-stage of 1 rollout decision on eager CUDA stream, scaled to full T steps."""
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
            boot_val = runner.policy.value(env.final_obs_t)
            runner.boot_val_t.copy_(boot_val)
            timer.stop("policy.value(final_obs) [bootstrap]", ev, stream)

            ev = timer.start("ret_var_update_f64 [parallel]", stream)
            if hasattr(runner, "_update_ret_var_parallel"):
                runner._update_ret_var_parallel(gamma_f64)
            else:
                wp.launch(
                    ret_var_update_f64_kernel,
                    dim=1, block_dim=128,
                    inputs=[
                        B, gamma_f64, env.rew_wp,
                        runner.returns_acc_wp, runner.ret_var_wp, runner.ret_count_wp,
                    ],
                    device=wp_dev, stream=wp_stream,
                )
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
    """Measure each sub-stage of ZeroSyncPpoLearner.learn_async with CUDA Events."""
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
            logp, entropy, value = learner.policy.evaluate(mb_obs, mb_act)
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

            ev = timer.start("ppo_post_step_kl_eval (2nd evaluate)", stream)
            with torch.no_grad():
                if hasattr(learner.policy, "log_prob"):
                    updated_logp = learner.policy.log_prob(mb_obs, mb_act)
                else:
                    updated_logp = learner.policy.evaluate(mb_obs, mb_act)[0]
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
            timer.stop("ppo_post_step_kl_eval (2nd evaluate)", ev, stream)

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
    return {
        "total_ppo_ms": total_ms,
        "stages": stages,
    }


def profile_top_cuda_kernels(
    runner: RolloutGraphRunner,
    learner: ZeroSyncPpoLearner,
    device: torch.device,
    *,
    epochs: int,
    minibatch: int,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Capture hardware-level CUDA kernel times inside actual CUDA Graph replay + PPO update."""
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

    avgs = prof.key_averages()
    rows = []
    total_cuda_us = 0.0
    for item in avgs:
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
    e2e = report["end_to_end"]
    roll = report["rollout_stages"]
    ppo = report["ppo_stages"]
    kernels = report.get("top_cuda_kernels") or []

    lines = [
        "# KartSim Warp 정밀 병목 프로파일 리포트",
        "",
        f"- **GPU**: {cfg['gpu']} ({cfg['total_vram_mib']} MiB)",
        f"- **설정**: track=`{cfg['track']}`, envs=`{cfg['envs']}`, rollout=`{cfg['rollout']}`, "
        f"minibatch=`{cfg['minibatch']}`, graph-steps=`{cfg['graph_steps']}`, epochs=`{cfg['epochs']}`",
        "",
        "## 1. 라운드 전체 비중 (CUDA Graph 실제 학습 모드)",
        "",
        "| 구간 | 평균 시간 (ms) | 비중 (%) | 비고 |",
        "| :--- | ---: | ---: | :--- |",
        f"| **Rollout (CUDA Graph)** | {e2e['rollout_ms']:.2f} | {e2e['rollout_pct']:.1f}% | `T={cfg['rollout']}`, `K={cfg['graph_steps']}` |",
        f"| **PPO Update (ZeroSync)** | {e2e['ppo_ms']:.2f} | {e2e['ppo_pct']:.1f}% | 활성 미니배치 평균 {e2e['avg_active_minibatches']:.1f}개 |",
        f"| **기타 / 동기화 오버헤드** | {e2e['other_sync_ms']:.2f} | {e2e['other_sync_pct']:.1f}% | 스트림 대기 + 라운드 종료 sync |",
        f"| **라운드 합계** | **{e2e['wall_ms']:.2f}** | **100.0%** | **안정 FPS: {e2e['steady_fps']:,.1f} dec/s** (VRAM 할당 {e2e['torch_peak_alloc_mb']:.0f} MiB) |",
        "",
        f"## 2. Rollout 세부 구간 분해 ({roll['measured_steps']}스텝 실측 → T={roll['scaled_to_T']} 환산)",
        "",
        "| 순위 | 구간 | 스텝당 (ms) | 라운드 환산 (ms) | Rollout 내 비중 (%) |",
        "| ---: | :--- | ---: | ---: | ---: |",
    ]
    for i, s in enumerate(roll["stages"], 1):
        lines.append(
            f"| {i} | `{s['stage']}` | {s['per_step_ms']:.3f} | {s['est_round_ms']:.2f} | {s['pct_of_rollout']:.1f}% |"
        )
    lines.extend([
        f"| - | **Rollout 세부 합계 (eager)** | **{roll['est_eager_round_ms']/roll['scaled_to_T']:.3f}** | **{roll['est_eager_round_ms']:.2f}** | **100.0%** |",
        "",
        "## 3. PPO Update 세부 구간 분해 (1라운드 전체)",
        "",
        "| 순위 | 구간 | 합계 (ms) | 호출 횟수 | 호출당 평균 (ms) | PPO 내 비중 (%) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: |",
    ])
    for i, s in enumerate(ppo["stages"], 1):
        lines.append(
            f"| {i} | `{s['stage']}` | {s['total_ms']:.2f} | {s['calls']} | {s['avg_ms']:.3f} | {s['pct_of_ppo']:.1f}% |"
        )
    lines.append(f"| - | **PPO 세부 합계** | **{ppo['total_ppo_ms']:.2f}** | - | - | **100.0%** |")

    if kernels:
        lines.extend([
            "",
            "## 4. 실제 CUDA Graph + PPO 전체 GPU 커널 Top-20 (CUPTI)",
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
    ap = argparse.ArgumentParser(description="KartSim Warp 정밀 병목 프로파일러")
    ap.add_argument("--track", default=str(prof.get("benchmarkTrack") or "village_R01"))
    ap.add_argument("--envs", type=int, default=int(prof.get("envs") or 32768))
    ap.add_argument("--rollout", type=int, default=int(prof.get("rollout") or 256))
    ap.add_argument("--minibatch", type=int, default=int(prof.get("minibatch") or 2097152))
    ap.add_argument("--graph-steps", type=int, default=int(prof.get("graph_steps") or 64))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3, help="CUDA Graph 종단간 측정 라운드 수")
    ap.add_argument("--rollout-steps", type=int, default=32, help="세부 Rollout CUDA Event 측정 스텝 수")
    ap.add_argument("--no-cupti", action="store_true", help="torch.profiler CUPTI Top-20 수집 비활성화")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU를 사용할 수 없습니다.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    gpu_name = props.name
    total_vram_mib = int(round(props.total_memory / (1024 * 1024)))

    print(
        f"=== KartSim Warp 정밀 프로파일러 ===\n"
        f"GPU: {gpu_name} ({total_vram_mib} MiB)\n"
        f"설정: track={args.track} | envs={args.envs} | rollout={args.rollout} | "
        f"minibatch={args.minibatch} | graph-steps={args.graph_steps} | epochs={args.epochs}",
        flush=True,
    )

    env = WarpKartVecEnv(
        args.track, num_envs=args.envs, seed=1, mode="train",
        repeat=2, max_steps=1000, device=device,
    )
    policy = train_mod.Policy(env.obs_dim, heads=[4, 3, 2, 2, 2]).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

    env.reset_gpu(force_mode=1)
    torch.cuda.synchronize(device)

    print("\n[1/4] CUDA Graph 캡처 및 종단간(End-to-End) 기준 성능 측정 중...", flush=True)
    runner = RolloutGraphRunner(env, policy, T=args.rollout, gamma=0.997, graph_steps=args.graph_steps)
    learner = ZeroSyncPpoLearner(policy, optim, T=args.rollout, B=args.envs, device=device)
    e2e = profile_end_to_end(
        runner, learner, device,
        T=args.rollout, B=args.envs, epochs=args.epochs, minibatch=args.minibatch, rounds=args.rounds,
    )
    print(
        f"  -> 라운드={e2e['wall_ms']:.2f}ms | Rollout={e2e['rollout_ms']:.2f}ms ({e2e['rollout_pct']:.1f}%) "
        f"| PPO={e2e['ppo_ms']:.2f}ms ({e2e['ppo_pct']:.1f}%) | 기타={e2e['other_sync_ms']:.2f}ms "
        f"| 안정 FPS={e2e['steady_fps']:,.1f} dec/s",
        flush=True,
    )

    print(f"\n[2/4] Rollout 세부 구간 측정 중 ({args.rollout_steps}스텝 CUDA Event)...", flush=True)
    rollout_stages = profile_rollout_stages(runner, device, T=args.rollout, measure_steps=args.rollout_steps)
    for s in rollout_stages["stages"][:6]:
        print(
            f"  -> {s['stage']:38s} : {s['est_round_ms']:7.2f} ms/round ({s['pct_of_rollout']:5.1f}%)",
            flush=True,
        )

    print("\n[3/4] PPO Update 세부 구간 측정 중 (1라운드 전체 CUDA Event)...", flush=True)
    samples = runner.run_round_async()
    torch.cuda.synchronize(device)
    ppo_stages = profile_ppo_stages(
        learner, samples, device,
        epochs=args.epochs, minibatch=args.minibatch,
    )
    for s in ppo_stages["stages"]:
        print(
            f"  -> {s['stage']:38s} : {s['total_ms']:7.2f} ms/round ({s['pct_of_ppo']:5.1f}%, {s['calls']}회)",
            flush=True,
        )

    top_kernels: list[dict[str, Any]] = []
    if not args.no_cupti:
        print("\n[4/4] CUPTI 하드웨어 GPU 커널 Top-20 수집 중 (실제 CUDA Graph + PPO 1라운드)...", flush=True)
        top_kernels = profile_top_cuda_kernels(
            runner, learner, device,
            epochs=args.epochs, minibatch=args.minibatch, top_n=20,
        )
        for i, k in enumerate(top_kernels[:8], 1):
            print(f"  #{i:2d} {k['cuda_ms']:7.2f} ms ({k['pct']:5.1f}%, {k['calls']:5d}회) | {k['kernel'][:72]}", flush=True)
    else:
        print("\n[4/4] CUPTI 수집 건너뜀 (--no-cupti)", flush=True)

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
        "end_to_end": e2e,
        "rollout_stages": rollout_stages,
        "ppo_stages": ppo_stages,
        "top_cuda_kernels": top_kernels,
    }

    FARM_STATE.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD_PATH.write_text(format_markdown_report(report), encoding="utf-8")

    print(
        f"\n[완료] 프로파일 리포트 저장됨:\n"
        f"  - {REPORT_MD_PATH}\n"
        f"  - {REPORT_JSON_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
