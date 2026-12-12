"""BF16 High-Env Scaling Benchmark (envs=32768 / 49152 / 65536) for KartSim Warp.

Runs each (envs, minibatch) trial in a clean subprocess so Warp + CUDA Graph VRAM
pools are 100% released between trials, polls nvidia-smi for true total GPU peak VRAM,
saves bf16-scale-report.md/.json, and optionally applies the chosen rank to gpu-profile.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

RL_DIR = Path(__file__).resolve().parent
WEBCLONE_DIR = RL_DIR.parent
FARM_STATE = WEBCLONE_DIR / "farm" / "state"
GPU_PROFILE_PATH = FARM_STATE / "gpu-profile.json"
REPORT_JSON_PATH = FARM_STATE / "bf16-scale-report.json"
REPORT_MD_PATH = FARM_STATE / "bf16-scale-report.md"


def _query_vram_mib() -> tuple[int, int]:
    """Return (used_mib, total_mib) from nvidia-smi, or (0, 0) if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        line = out.splitlines()[0]
        used_s, total_s = [p.strip() for p in line.split(",")[:2]]
        return int(float(used_s)), int(float(total_s))
    except Exception:
        return 0, 0


def default_bf16_matrix_for_vram(total_gib: float, rollout: int) -> tuple[list[int], list[int], int, str]:
    """Select calibrated BF16 (envs, minibatch, graph_steps, tier_label) candidates by GPU VRAM."""
    if total_gib <= 9.5:
        tier = "8GB급"
        envs = [2048, 4096, 8192]
        minibatches = [262144, 524288]
        graph_steps = 32
    elif total_gib <= 13.5:
        tier = "12GB급"
        envs = [4096, 8192, 16384]
        minibatches = [524288, 1048576]
        graph_steps = 64
    elif total_gib <= 18.5:
        tier = "16GB급"
        envs = [8192, 16384, 32768]
        minibatches = [524288, 1048576, 2097152]
        graph_steps = 64
    elif total_gib <= 26.5:
        tier = "24GB급"
        envs = [16384, 32768, 49152]
        minibatches = [1048576, 2097152]
        graph_steps = 64
    elif total_gib <= 36.5:
        tier = "32GB급"
        envs = [32768, 49152, 65536]
        minibatches = [2097152, 4194304]
        graph_steps = 64
    else:
        tier = "48GB+급"
        envs = [32768, 49152, 65536, 98304]
        minibatches = [2097152, 4194304]
        graph_steps = 64

    if graph_steps > rollout or rollout % graph_steps != 0:
        valid_g = [g for g in (64, 32, 16, 8, 4, 2, 1) if g <= rollout and rollout % g == 0]
        graph_steps = valid_g[0] if valid_g else 0
    return envs, minibatches, graph_steps, tier


def _run_worker_trial(args: argparse.Namespace) -> None:
    """Single-trial subprocess entry point: prints JSON line prefixed with SCALE_RESULT:."""
    import numpy as np
    import torch

    for _p in (WEBCLONE_DIR, RL_DIR):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    import train as train_mod
    from warp_env.ppo_ops import ZeroSyncPpoLearner
    from warp_env.vec_env import RolloutGraphRunner, WarpKartVecEnv

    device = torch.device("cuda:0")
    B, T, K = int(args.envs), int(args.rollout), int(args.graph_steps)
    mb, epochs, rounds = int(args.minibatch), int(args.epochs), int(args.rounds)

    try:
        env = WarpKartVecEnv(
            args.track, num_envs=B, seed=1, mode="train",
            repeat=2, max_steps=1000, fast_lidar=bool(args.fast_lidar), device=device,
        )
        policy = train_mod.Policy(env.obs_dim, heads=[4, 3, 2, 2, 2]).to(device)
        optim = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

        env.reset_gpu(force_mode=1)
        torch.cuda.synchronize(device)

        runner = RolloutGraphRunner(
            env, policy, T=T, gamma=0.997,
            graph_steps=K, use_bf16=bool(args.bf16),
        )
        learner = ZeroSyncPpoLearner(
            policy, optim, T=T, B=B,
            device=device, use_bf16=bool(args.bf16),
        )

        ev_u0 = torch.cuda.Event(enable_timing=True)
        ev_u1 = torch.cuda.Event(enable_timing=True)

        # Warmup 1 full round
        samples = runner.run_round_async()
        learner.learn_async(
            *samples, gamma=0.997, lam=0.95, epochs=epochs, minibatch=mb,
            clip=0.2, entropy_coef=0.01, max_kl=0.03,
        )
        torch.cuda.synchronize(device)
        runner.read_round_stats_after_sync()
        learner.read_metrics_after_sync()

        torch.cuda.reset_peak_memory_stats(device)
        wall_ms_list, sim_ms_list, upd_ms_list = [], [], []
        for _ in range(rounds):
            t0 = time.perf_counter()
            samples = runner.run_round_async()
            ev_u0.record()
            learner.learn_async(
                *samples, gamma=0.997, lam=0.95, epochs=epochs, minibatch=mb,
                clip=0.2, entropy_coef=0.01, max_kl=0.03,
            )
            ev_u1.record()
            torch.cuda.synchronize(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            rstats = runner.read_round_stats_after_sync()
            learner.read_metrics_after_sync()
            wall_ms_list.append(wall_ms)
            sim_ms_list.append(rstats["sim_s"] * 1000.0)
            upd_ms_list.append(float(ev_u0.elapsed_time(ev_u1)))

        mean_wall = float(np.mean(wall_ms_list))
        mean_sim = float(np.mean(sim_ms_list))
        mean_upd = float(np.mean(upd_ms_list))
        steady_fps = (T * B) / (mean_wall / 1000.0)
        torch_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        res = {
            "ok": True,
            "envs": B,
            "rollout": T,
            "minibatch": mb,
            "graph_steps": K,
            "steady_fps": round(steady_fps, 1),
            "wall_ms": round(mean_wall, 2),
            "rollout_ms": round(mean_sim, 2),
            "ppo_ms": round(mean_upd, 2),
            "torch_peak_mib": round(torch_peak_mb, 1),
        }
    except Exception as exc:
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        is_oom = ("out of memory" in msg.lower()) or ("cuda error" in msg.lower()) or ("alloc" in msg.lower())
        res = {
            "ok": False,
            "oom": is_oom,
            "envs": B,
            "rollout": T,
            "minibatch": mb,
            "graph_steps": K,
            "error": msg[:180],
        }
    print("SCALE_RESULT:" + json.dumps(res, ensure_ascii=False), flush=True)


def _run_subprocess_trial(
    track: str,
    envs: int,
    rollout: int,
    minibatch: int,
    graph_steps: int,
    epochs: int,
    rounds: int,
    bf16: bool,
    fast_lidar: bool,
) -> dict[str, Any]:
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--worker",
        "--track", track,
        "--envs", str(envs),
        "--rollout", str(rollout),
        "--minibatch", str(minibatch),
        "--graph-steps", str(graph_steps),
        "--epochs", str(epochs),
        "--rounds", str(rounds),
    ]
    if bf16:
        cmd.append("--bf16")
    if fast_lidar:
        cmd.append("--fast-lidar")

    peak_vram = [0]
    total_vram = [0]
    stop_evt = threading.Event()

    def _poll():
        while not stop_evt.is_set():
            u, t = _query_vram_mib()
            if u > peak_vram[0]:
                peak_vram[0] = u
            if t > total_vram[0]:
                total_vram[0] = t
            stop_evt.wait(0.2)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(RL_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed_s = time.perf_counter() - t0
    stop_evt.set()
    th.join(timeout=1.0)

    parsed = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("SCALE_RESULT:"):
            try:
                parsed = json.loads(line[len("SCALE_RESULT:"):])
                break
            except ValueError:
                pass

    if parsed is None:
        tail = " | ".join(l.strip() for l in proc.stdout.splitlines()[-4:] if l.strip())
        parsed = {
            "ok": False,
            "oom": "out of memory" in tail.lower(),
            "envs": envs,
            "rollout": rollout,
            "minibatch": minibatch,
            "graph_steps": graph_steps,
            "error": tail[:200] or f"exit={proc.returncode}",
        }

    parsed["peak_vram_mib"] = peak_vram[0]
    parsed["total_vram_mib"] = total_vram[0]
    parsed["peak_vram_pct"] = round(100.0 * peak_vram[0] / total_vram[0], 1) if total_vram[0] > 0 else 0.0
    parsed["elapsed_s"] = round(elapsed_s, 1)
    return parsed


def _apply_to_gpu_profile(chosen: dict[str, Any], gpu_name: str, track: str, *, bf16: bool = True) -> None:
    FARM_STATE.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"version": 1, "profiles": {}, "activeGpu": gpu_name}
    if GPU_PROFILE_PATH.is_file():
        try:
            data = json.loads(GPU_PROFILE_PATH.read_text("utf-8"))
        except (OSError, ValueError):
            pass
    profiles = data.setdefault("profiles", {})
    slot = {
        "gpu": gpu_name,
        "totalVramMib": int(chosen.get("total_vram_mib") or 0),
        "workers": 1,
        "envs": int(chosen["envs"]),
        "rollout": int(chosen["rollout"]),
        "minibatch": int(chosen["minibatch"]),
        "graph_steps": int(chosen["graph_steps"]),
        "steadyFps": float(chosen["steady_fps"]),
        "peakVramMib": int(chosen.get("peak_vram_mib") or 0),
        "peakVramPct": float(chosen.get("peak_vram_pct") or 0.0),
        "selectedRank": int(chosen["rank"]),
        "benchmarkTrack": track,
        "updatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if bf16:
        existing = profiles.get(gpu_name)
        if not isinstance(existing, dict):
            existing = dict(slot)
        existing["bf16"] = slot
        profiles[gpu_name] = existing
    else:
        existing = profiles.get(gpu_name)
        if isinstance(existing, dict) and isinstance(existing.get("bf16"), dict):
            slot["bf16"] = existing["bf16"]
        profiles[gpu_name] = slot
    data["activeGpu"] = gpu_name
    tmp = GPU_PROFILE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, GPU_PROFILE_PATH)


def _format_md(gpu_name: str, total_vram_mib: int, args: argparse.Namespace, ranked: list[dict[str, Any]], failed: list[dict[str, Any]]) -> str:
    base = next((r for r in ranked if r["envs"] == 32768 and r["minibatch"] == 2097152), None)
    if base is None and ranked:
        base = min(ranked, key=lambda r: (r["envs"], r["minibatch"]))
    base_fps = float(base["steady_fps"]) if base else 1.0
    base_key = (base["envs"], base["minibatch"]) if base else None
    mode_str = ("BF16" if args.bf16 else "FP32(TF32)") + (" + 고속 LiDAR" if args.fast_lidar else " + 표준 LiDAR")
    lines = [
        "# KartSim BF16 고병렬 스케일링 테스트 리포트",
        "",
        f"- **GPU**: {gpu_name} ({total_vram_mib} MiB)",
        f"- **모드**: {mode_str} | track=`{args.track}` | rollout=`{args.rollout}` | graph-steps=`{args.graph_steps}` | epochs=`{args.epochs}`",
        "",
        "## 결과 순위",
        "",
        "| 순위 | envs | minibatch | 안정 FPS (dec/s) | 기준 대비 | 라운드 (ms) | Rollout (ms) | PPO (ms) | 피크 VRAM | 상태 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in ranked:
        gain = 100.0 * (r["steady_fps"] / max(base_fps, 1e-9) - 1.0)
        gain_s = "기준" if (r["envs"], r["minibatch"]) == base_key else f"{gain:+.1f}%"
        status = "안전" if r["peak_vram_pct"] < 88.0 else "주의(VRAM 높음)"
        lines.append(
            f"| #{r['rank']} | {r['envs']} | {r['minibatch']} | **{r['steady_fps']:,.1f}** | {gain_s} | "
            f"{r['wall_ms']:.1f} | {r['rollout_ms']:.1f} | {r['ppo_ms']:.1f} | "
            f"{r['peak_vram_mib']} MiB ({r['peak_vram_pct']:.1f}%) | {status} |"
        )
    for f in failed:
        tag = "OOM" if f.get("oom") else "실패"
        lines.append(
            f"| - | {f['envs']} | {f['minibatch']} | - | - | - | - | - | "
            f"{f.get('peak_vram_mib', 0)} MiB ({f.get('peak_vram_pct', 0.0):.1f}%) | {tag}: {f.get('error', '')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="KartSim BF16 고병렬(32k/48k/64k) 스케일링 테스트")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--track", default="village_R01")
    ap.add_argument("--envs", type=int, default=32768, help=argparse.SUPPRESS)
    ap.add_argument("--minibatch", type=int, default=2097152, help=argparse.SUPPRESS)
    ap.add_argument("--envs-list", default="", help="쉼표 구분 envs 후보 (미지정 시 GPU VRAM 구간별 자동 선택)")
    ap.add_argument("--minibatch-list", default="", help="쉼표 구분 minibatch 후보 (미지정 시 GPU VRAM 구간별 자동 선택)")
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--graph-steps", type=int, default=0, help="CUDA Graph 스텝 수 (0이면 GPU VRAM 구간별 자동 선택)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--fast-lidar", action="store_true", default=False)
    ap.add_argument("--no-prompt", action="store_true", help="종료 후 gpu-profile.json 적용 프롬프트 생략")
    ap.add_argument("--apply-from-report", type=int, default=0, help="재측정 없이 기존 bf16-scale-report.json의 N순위를 BF16 슬롯에 즉시 적용")
    args = ap.parse_args()

    if args.worker:
        _run_worker_trial(args)
        return

    if args.apply_from_report > 0:
        if not REPORT_JSON_PATH.is_file():
            raise SystemExit(f"리포트 파일이 없습니다: {REPORT_JSON_PATH}")
        rep = json.loads(REPORT_JSON_PATH.read_text("utf-8"))
        ranked = rep.get("ranked") or []
        idx = args.apply_from_report - 1
        if idx < 0 or idx >= len(ranked):
            raise SystemExit(f"유효하지 않은 순위입니다: {args.apply_from_report} (1~{len(ranked)})")
        chosen = ranked[idx]
        gpu_name = str(rep.get("gpu") or "")
        _apply_to_gpu_profile(chosen, gpu_name, args.track, bf16=bool(args.bf16))
        slot_name = "BF16 전용 슬롯" if args.bf16 else "FP32 기본 슬롯"
        print(f"[적용 완료] #{chosen['rank']} (envs={chosen['envs']}, minibatch={chosen['minibatch']}, "
              f"graph-steps={chosen['graph_steps']}, FPS={chosen['steady_fps']:,.1f}) → {GPU_PROFILE_PATH} ({slot_name})", flush=True)
        return

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU를 사용할 수 없습니다.")
    gpu_name = torch.cuda.get_device_name(0)
    _, total_vram_mib = _query_vram_mib()
    if total_vram_mib <= 0:
        total_vram_mib = int(round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)))

    total_gib = total_vram_mib / 1024.0 if total_vram_mib > 0 else 0.0
    auto_envs, auto_mbs, auto_g, vram_tier = default_bf16_matrix_for_vram(total_gib, args.rollout)
    envs_list = [int(x.strip()) for x in args.envs_list.split(",") if x.strip()] if args.envs_list.strip() else auto_envs
    mb_list = [int(x.strip()) for x in args.minibatch_list.split(",") if x.strip()] if args.minibatch_list.strip() else auto_mbs
    if args.graph_steps <= 0:
        args.graph_steps = auto_g
    combos = [(e, m) for e in envs_list for m in mb_list if m <= e * args.rollout]
    if not combos:
        raise SystemExit(f"유효한 (envs, minibatch) 조합이 없습니다 (minibatch <= envs * rollout={args.rollout} 조건 확인).")

    mode_str = ("BF16" if args.bf16 else "FP32(TF32)") + (" + 고속 LiDAR" if args.fast_lidar else " + 표준 LiDAR")
    auto_note = f"VRAM 자동 구간({vram_tier})" if (not args.envs_list.strip() and not args.minibatch_list.strip()) else "사용자 지정"
    print(
        f"=== KartSim BF16 고병렬 스케일링 테스트 ===\n"
        f"GPU: {gpu_name} ({total_vram_mib} MiB / {total_gib:.1f} GiB, {auto_note})\n"
        f"모드: {mode_str} | 트랙: {args.track} | rollout={args.rollout} | graph-steps={args.graph_steps}\n"
        f"후보: envs={envs_list} × minibatch={mb_list} (유효 {len(combos)}개 조합)\n",
        flush=True,
    )

    results = []
    for idx, (e, m) in enumerate(combos, 1):
        print(f"[{idx}/{len(combos)}] 측정 중: envs={e} minibatch={m} graph-steps={args.graph_steps} ...", flush=True)
        r = _run_subprocess_trial(
            track=args.track, envs=e, rollout=args.rollout, minibatch=m,
            graph_steps=args.graph_steps, epochs=args.epochs, rounds=args.rounds,
            bf16=args.bf16, fast_lidar=args.fast_lidar,
        )
        results.append(r)
        if r["ok"]:
            print(
                f"    -> 안정 FPS={r['steady_fps']:,.1f} dec/s | 라운드={r['wall_ms']:.1f}ms "
                f"(Rollout={r['rollout_ms']:.1f}ms, PPO={r['ppo_ms']:.1f}ms) | "
                f"피크 VRAM={r['peak_vram_mib']} MiB ({r['peak_vram_pct']:.1f}%) | 소요={r['elapsed_s']}s",
                flush=True,
            )
        else:
            tag = "OOM" if r.get("oom") else "실패"
            print(
                f"    -> [{tag}] 피크 VRAM={r['peak_vram_mib']} MiB ({r['peak_vram_pct']:.1f}%) | {r.get('error', '')}",
                flush=True,
            )

    ok_rows = sorted([r for r in results if r["ok"]], key=lambda x: x["steady_fps"], reverse=True)
    fail_rows = [r for r in results if not r["ok"]]
    for i, r in enumerate(ok_rows, 1):
        r["rank"] = i

    print("\n=== 스케일링 결과 순위 ===", flush=True)
    for r in ok_rows:
        print(
            f"  #{r['rank']} | envs={r['envs']:5d} | mb={r['minibatch']:7d} | "
            f"FPS={r['steady_fps']:10,.1f} | VRAM={r['peak_vram_mib']:5d}MiB({r['peak_vram_pct']:4.1f}%)",
            flush=True,
        )

    FARM_STATE.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(
        json.dumps({"gpu": gpu_name, "total_vram_mib": total_vram_mib, "ranked": ok_rows, "failed": fail_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_MD_PATH.write_text(_format_md(gpu_name, total_vram_mib, args, ok_rows, fail_rows), encoding="utf-8")
    print(f"\n[저장 완료]\n  - {REPORT_MD_PATH}\n  - {REPORT_JSON_PATH}", flush=True)

    if ok_rows and not args.no_prompt and sys.stdin.isatty():
        print(
            f"\n원하는 순위를 gpu-profile.json에 적용할 수 있습니다 (1~{len(ok_rows)}, Enter=적용 안 함, 0=건너뛰기): ",
            end="",
            flush=True,
        )
        ans = input().strip()
        if ans.isdigit() and 1 <= int(ans) <= len(ok_rows):
            chosen = ok_rows[int(ans) - 1]
            _apply_to_gpu_profile(chosen, gpu_name, args.track, bf16=bool(args.bf16))
            print(
                f"[적용 완료] #{chosen['rank']} (envs={chosen['envs']}, minibatch={chosen['minibatch']}, "
                f"graph-steps={chosen['graph_steps']}) → {GPU_PROFILE_PATH}",
                flush=True,
            )
        else:
            print("gpu-profile.json은 기존 설정을 유지했습니다.", flush=True)


if __name__ == "__main__":
    main()
