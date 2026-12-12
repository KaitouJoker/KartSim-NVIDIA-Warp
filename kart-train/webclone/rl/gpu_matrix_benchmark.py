#!/usr/bin/env python3
"""GPU Matrix Benchmark, Evaluator & Auto-Applier for KartSim Warp RL Training.

Benchmarks (--minibatch, --envs, --graph-steps) combinations at a fixed --rollout (default 256)
against the real `train.py` Warp CUDA backend, evaluates steady-state FPS, peak VRAM headroom,
and PPO stability, and optionally writes the winning per-GPU profile to
`webclone/farm/state/gpu-profile.json` so `farm.py` applies it automatically.

Usage:
  python webclone/rl/gpu_matrix_benchmark.py --rollout 256 --apply
  python webclone/rl/gpu_matrix_benchmark.py --rollout 256 --envs-list 2048,4096,8192 --minibatch-list 65536,131072 --graph-steps-list 16,32,64 --apply
  python webclone/rl/gpu_matrix_benchmark.py --dry-run
  python webclone/rl/gpu_matrix_benchmark.py --show-profile
  python webclone/rl/gpu_matrix_benchmark.py --reset-profile
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WEBCLONE = HERE.parent
KART_TRAIN = WEBCLONE.parent
FARM_STATE = WEBCLONE / "farm" / "state"
GPU_PROFILE_PATH = FARM_STATE / "gpu-profile.json"
REPORT_JSON_PATH = FARM_STATE / "gpu-benchmark-report.json"
REPORT_MD_PATH = FARM_STATE / "gpu-benchmark-report.md"
TRAIN_SCRIPT = HERE / "train.py"

OOM_PATTERNS = (
    "out of memory",
    "cuda error: out of memory",
    "cudaerrormemoryallocation",
    "warp error",
    "cuMemAlloc",
)


def now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def detect_gpu() -> dict[str, Any]:
    """Detect active CUDA GPU name and total VRAM (MiB / GiB)."""
    name = ""
    total_mib = 0
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = props.name or ""
            total_mib = int(round(props.total_memory / (1024 * 1024)))
    except Exception:
        pass
    if not name or total_mib <= 0:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                first = out.splitlines()[0]
                parts = [p.strip() for p in first.rsplit(",", 1)]
                if len(parts) == 2:
                    name = name or parts[0]
                    total_mib = total_mib or int(float(parts[1]))
        except Exception:
            pass
    return {
        "name": name or "Unknown GPU",
        "totalMib": total_mib,
        "totalGib": round(total_mib / 1024.0, 2) if total_mib > 0 else 0.0,
        "cuda": bool(total_mib > 0),
    }


def default_matrix_for_vram(total_gib: float, rollout: int) -> tuple[list[int], list[int], list[int]]:
    """Select sensible default (envs, minibatch, graph_steps) candidates by GPU VRAM tier."""
    if total_gib <= 10.5:
        envs = [512, 1024, 2048]
        minibatches = [16384, 32768, 65536]
        graph_steps = [16, 32, 64]
    elif total_gib <= 18.5:
        envs = [1024, 2048, 4096]
        minibatches = [32768, 65536, 131072]
        graph_steps = [16, 32, 64]
    elif total_gib <= 28.5:
        envs = [2048, 4096, 8192]
        minibatches = [32768, 65536, 131072]
        graph_steps = [32, 64, 128]
    else:
        envs = [2048, 4096, 8192, 16384, 32768]
        minibatches = [65536, 131072, 262144, 524288, 1048576, 2097152]
        graph_steps = [32, 64, 128]
    graph_steps = [g for g in graph_steps if g == 0 or (g <= rollout and rollout % g == 0)]
    return envs, minibatches, graph_steps


def parse_int_list(raw: str) -> list[int]:
    vals = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        vals.append(int(tok))
    if not vals:
        raise ValueError("Empty integer list")
    return sorted(set(vals))


def build_candidates(
    rollout: int,
    envs_list: list[int],
    minibatch_list: list[int],
    graph_steps_list: list[int],
) -> list[dict[str, int]]:
    """Generate valid (envs, minibatch, graph_steps) matrix entries for the given rollout."""
    candidates: list[dict[str, int]] = []
    for envs, minibatch, gsteps in itertools.product(envs_list, minibatch_list, graph_steps_list):
        if envs <= 0 or minibatch <= 0 or gsteps < 0:
            continue
        if gsteps > 0 and (gsteps > rollout or rollout % gsteps != 0):
            continue
        batch = envs * rollout
        if minibatch > batch or batch % minibatch != 0:
            continue
        candidates.append({
            "rollout": rollout,
            "envs": envs,
            "minibatch": minibatch,
            "graph_steps": gsteps,
            "batch_size": batch,
            "num_minibatches": batch // minibatch,
        })
    return candidates


class VramMonitor:
    """Polls `nvidia-smi` in the background to capture peak GPU memory usage during a trial."""

    def __init__(self, interval_s: float = 0.4) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.peak_mib

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                ).strip()
                if out:
                    used = int(float(out.splitlines()[0].strip()))
                    if used > self.peak_mib:
                        self.peak_mib = used
            except Exception:
                return
            self._stop.wait(self.interval_s)


def parse_progress_csv(csv_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if not csv_path.is_file():
        return rows
    with csv_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in csv.DictReader(handle):
            try:
                rows.append({
                    "round": float(raw.get("round") or 0),
                    "fps": float(raw.get("fps") or 0),
                    "kl": float(raw.get("kl") or 0),
                    "value_loss": float(raw.get("value_loss") or 0),
                })
            except ValueError:
                continue
    return rows


def parse_stdout_fps(stdout: str) -> list[float]:
    return [float(m.group(1)) for m in re.finditer(r"\bfps=\s*(\d+(?:\.\d+)?)", stdout)]


def extract_failure_reason(stdout: str, stderr: str, rc: int) -> tuple[str, list[str]]:
    """Extract the real exception/error from train.py output, ignoring trailing RESULT shortcutEntries lines."""
    combined = "\n".join(part for part in (stderr, stdout) if part)
    lines = [ln.rstrip() for ln in combined.splitlines() if ln.strip()]
    if not lines:
        return f"exit code {rc}", []

    # 1) Prefer the final exception line from a Python Traceback
    tb_starts = [i for i, ln in enumerate(lines) if ln.startswith("Traceback (most recent call last)")]
    if tb_starts:
        tb_block = lines[tb_starts[-1]:]
        for ln in reversed(tb_block[1:]):
            stripped = ln.strip()
            if stripped.startswith((
                "Traceback (most recent call last)",
                "During handling of the above exception",
                "The above exception was the direct cause",
                "RESULT ",
            )):
                continue
            if not ln[:1].isspace():
                return stripped[:240], tb_block[-12:]

    # 2) Otherwise scan stderr first, then stdout, skipping trailing RESULT shortcutEntries= lines
    for stream in (stderr, stdout):
        s_lines = [ln.strip() for ln in stream.splitlines() if ln.strip()]
        for ln in reversed(s_lines):
            if ln.startswith("RESULT shortcutEntries="):
                continue
            return ln[:240], lines[-12:]

    return f"exit code {rc}", lines[-12:]


def build_trial_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    tools_node = KART_TRAIN / ".tools" / "node"
    if tools_node.is_dir():
        cur_path = env.get("PATH", "")
        if str(tools_node) not in cur_path:
            env["PATH"] = str(tools_node) + os.pathsep + cur_path
    return env


def run_single_trial(
    python_exe: str,
    track: str,
    candidate: dict[str, int],
    rounds: int,
    timeout_s: float,
    total_vram_mib: int,
    tmp_root: Path,
    trial_idx: int,
) -> dict[str, Any]:
    run_name = f"bench_r{candidate['rollout']}_e{candidate['envs']}_mb{candidate['minibatch']}_g{candidate['graph_steps']}_{trial_idx}"
    cmd = [
        python_exe,
        "-u",
        str(TRAIN_SCRIPT),
        "--map", track,
        "--name", run_name,
        "--env-backend", "warp",
        "--device", "cuda",
        "--workers", "1",
        "--envs", str(candidate["envs"]),
        "--rollout", str(candidate["rollout"]),
        "--minibatch", str(candidate["minibatch"]),
        "--graph-steps", str(candidate["graph_steps"]),
        "--max-rounds", str(rounds),
        "--eval-every", "999999",
        "--no-evolution",
        "--models-dir", str(tmp_root),
    ]
    monitor = VramMonitor()
    monitor.start()
    t0 = time.perf_counter()
    status = "ok"
    error_msg = ""
    stdout = ""
    stderr = ""
    rc = 0
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(HERE),
            env=build_trial_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        rc = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        error_msg = f"timeout after {timeout_s:.0f}s"
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        rc = -1
    finally:
        wall_s = round(time.perf_counter() - t0, 2)
        peak_mib = monitor.stop()

    error_tail: list[str] = []
    combined_low = (stdout + "\n" + stderr).lower()
    if status == "ok" and rc != 0:
        if any(pat in combined_low for pat in OOM_PATTERNS):
            status = "oom"
            error_msg = "CUDA/Warp Out of Memory"
        else:
            status = "error"
            error_msg, error_tail = extract_failure_reason(stdout, stderr, rc)

    csv_path = tmp_root / run_name / "output" / "progress.csv"
    rows = parse_progress_csv(csv_path)
    fps_series = [r["fps"] for r in rows if r["fps"] > 0]
    if not fps_series:
        fps_series = parse_stdout_fps(stdout)

    # Exclude round 1 (CUDA graph capture & JIT warmup) when >= 2 rounds completed
    steady_fps_list = fps_series[1:] if len(fps_series) >= 2 else fps_series
    steady_fps = round(statistics.median(steady_fps_list), 1) if steady_fps_list else 0.0
    fps_cv = (
        round(statistics.pstdev(steady_fps_list) / steady_fps, 4)
        if len(steady_fps_list) >= 2 and steady_fps > 0
        else 0.0
    )
    warmup_fps = round(fps_series[0], 1) if fps_series else 0.0
    peak_vram_pct = round((peak_mib / total_vram_mib) * 100.0, 1) if total_vram_mib > 0 and peak_mib > 0 else 0.0

    if status == "ok" and steady_fps <= 0:
        status = "no_metrics"
        error_msg = "progress.csv/stdout에서 FPS를 읽지 못했습니다"

    # Cleanup trial directory immediately to keep disk usage tiny
    shutil.rmtree(tmp_root / run_name, ignore_errors=True)

    return {
        **candidate,
        "status": status,
        "error": error_msg,
        "errorTail": error_tail,
        "roundsCompleted": len(fps_series),
        "steadyFps": steady_fps,
        "warmupFps": warmup_fps,
        "fpsCv": fps_cv,
        "peakVramMib": peak_mib,
        "peakVramPct": peak_vram_pct,
        "wallSec": wall_s,
    }


def evaluate_results(results: list[dict[str, Any]], max_vram_pct: float = 92.0) -> list[dict[str, Any]]:
    """Score and rank all trials. Higher composite score is better."""
    evaluated: list[dict[str, Any]] = []
    for item in results:
        row = dict(item)
        if row["status"] != "ok" or row["steadyFps"] <= 0:
            row["eligible"] = False
            row["score"] = 0.0
            row["note"] = row.get("error") or row["status"]
            evaluated.append(row)
            continue

        vram_pct = float(row.get("peakVramPct") or 0.0)
        if vram_pct > 95.0:
            row["eligible"] = False
            row["score"] = 0.0
            row["note"] = f"VRAM 과다 ({vram_pct:.1f}% > 95%)"
            evaluated.append(row)
            continue

        # Primary metric: steady-state FPS; mild safety penalty above max_vram_pct and high jitter
        vram_factor = 1.0 if vram_pct <= max_vram_pct else max(0.85, 1.0 - (vram_pct - max_vram_pct) * 0.03)
        stability_factor = max(0.92, 1.0 - min(0.25, float(row.get("fpsCv") or 0.0)) * 0.25)
        row["eligible"] = True
        row["score"] = round(row["steadyFps"] * vram_factor * stability_factor, 1)
        row["note"] = "안전" if vram_pct <= max_vram_pct else f"VRAM 주의 ({vram_pct:.1f}%)"
        evaluated.append(row)

    evaluated.sort(key=lambda r: (r["eligible"], r["score"], r["steadyFps"]), reverse=True)
    for rank, row in enumerate(evaluated, 1):
        row["rank"] = rank if row["eligible"] else 0
    return evaluated


def format_table(evaluated: list[dict[str, Any]]) -> str:
    header = (
        f"{'순위':>4} | {'envs':>6} | {'minibatch':>9} | {'gsteps':>6} | "
        f"{'안정 FPS':>9} | {'VRAM':>13} | {'소요':>6} | {'평가 점수':>9} | 상태"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in evaluated:
        rank_s = f"#{r['rank']}" if r["rank"] else "-"
        vram_s = f"{r['peakVramMib']}MiB({r['peakVramPct']:.0f}%)" if r["peakVramMib"] else "-"
        lines.append(
            f"{rank_s:>4} | {r['envs']:>6} | {r['minibatch']:>9} | {r['graph_steps']:>6} | "
            f"{r['steadyFps']:>9.1f} | {vram_s:>13} | {r['wallSec']:>5.1f}s | {r['score']:>9.1f} | {r['note']}"
        )
    return "\n".join(lines)


def write_reports(gpu: dict[str, Any], args: argparse.Namespace, evaluated: list[dict[str, Any]], winner: dict[str, Any] | None) -> None:
    FARM_STATE.mkdir(parents=True, exist_ok=True)
    payload = {
        "generatedAt": now_str(),
        "gpu": gpu,
        "track": args.map,
        "rollout": args.rollout,
        "rounds": args.rounds,
        "winner": winner,
        "results": evaluated,
    }
    REPORT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        f"# KartSim GPU 매트릭스 벤치마크 리포트",
        "",
        f"- **생성 시각**: {payload['generatedAt']}",
        f"- **GPU**: {gpu['name']} ({gpu['totalGib']} GiB / {gpu['totalMib']} MiB)",
        f"- **기준 설정**: `--map {args.map} --rollout {args.rollout} --rounds {args.rounds}`",
    ]
    if winner:
        md.append(
            f"- **최적 조합**: `--workers 1 --envs {winner['envs']} --rollout {winner['rollout']} "
            f"--minibatch {winner['minibatch']} --graph-steps {winner['graph_steps']}` "
            f"(안정 FPS **{winner['steadyFps']:.1f}**, VRAM **{winner['peakVramMib']} MiB / {winner['peakVramPct']:.1f}%**)"
        )
    md += [
        "",
        "| 순위 | envs | minibatch | graph-steps | 안정 FPS | 피크 VRAM | 소요(초) | 점수 | 비고 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in evaluated:
        rank_s = f"#{r['rank']}" if r["rank"] else "-"
        vram_s = f"{r['peakVramMib']} MiB ({r['peakVramPct']:.1f}%)" if r["peakVramMib"] else "-"
        md.append(
            f"| {rank_s} | {r['envs']} | {r['minibatch']} | {r['graph_steps']} | "
            f"{r['steadyFps']:.1f} | {vram_s} | {r['wallSec']:.1f} | {r['score']:.1f} | {r['note']} |"
        )
    REPORT_MD_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")


def save_gpu_profile(gpu: dict[str, Any], winner: dict[str, Any], track: str) -> dict[str, Any]:
    FARM_STATE.mkdir(parents=True, exist_ok=True)
    store: dict[str, Any] = {"version": 1, "profiles": {}}
    if GPU_PROFILE_PATH.is_file():
        try:
            existing = json.loads(GPU_PROFILE_PATH.read_text("utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("profiles"), dict):
                store = existing
        except (OSError, ValueError):
            pass

    entry = {
        "gpu": gpu["name"],
        "totalVramMib": gpu["totalMib"],
        "workers": 1,
        "envs": int(winner["envs"]),
        "rollout": int(winner["rollout"]),
        "minibatch": int(winner["minibatch"]),
        "graph_steps": int(winner["graph_steps"]),
        "steadyFps": float(winner["steadyFps"]),
        "peakVramMib": int(winner["peakVramMib"]),
        "peakVramPct": float(winner["peakVramPct"]),
        "selectedRank": int(winner.get("rank") or 1),
        "benchmarkTrack": track,
        "updatedAt": now_str(),
    }
    store["version"] = 1
    store["activeGpu"] = gpu["name"]
    prev_entry = store.setdefault("profiles", {}).get(gpu["name"])
    if isinstance(prev_entry, dict) and isinstance(prev_entry.get("bf16"), dict):
        entry["bf16"] = prev_entry["bf16"]
    store["profiles"][gpu["name"]] = entry
    tmp = GPU_PROFILE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, GPU_PROFILE_PATH)
    return entry


def choose_result_to_apply(
    evaluated: list[dict[str, Any]],
    *,
    select_rank: int | None = None,
    auto_apply: bool = False,
) -> dict[str, Any] | None:
    """Let the user pick an eligible ranked benchmark result to apply (or honor --select-rank / --auto-apply)."""
    eligible = [r for r in evaluated if r.get("eligible") and int(r.get("rank") or 0) > 0]
    if not eligible:
        return None
    by_rank = {int(r["rank"]): r for r in eligible}

    if select_rank is not None:
        if select_rank == 0:
            print("선택된 순위가 0이므로 프로파일을 적용하지 않았습니다.")
            return None
        chosen = by_rank.get(select_rank)
        if chosen is None:
            valid = ", ".join(str(k) for k in sorted(by_rank))
            raise ValueError(f"유효하지 않은 순위 번호입니다: {select_rank} (선택 가능: {valid})")
        return chosen

    if auto_apply or not sys.stdin.isatty():
        return eligible[0]

    max_rank = max(by_rank)
    print(f"\n적용할 벤치마크 결과의 순위 번호를 선택하세요 (1~{max_rank}, Enter=1위, 0=적용 안 함).")
    while True:
        try:
            raw = input(f"순위 번호 입력 [1~{max_rank} / Enter=1 / 0=취소]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n입력이 취소되어 프로파일을 적용하지 않았습니다.")
            return None
        if raw == "":
            return eligible[0]
        if raw in ("0", "q", "quit", "n", "no", "cancel"):
            print("프로파일 적용을 건너뛰었습니다.")
            return None
        if raw.startswith("#"):
            raw = raw[1:].strip()
        try:
            num = int(raw)
        except ValueError:
            print(f"숫자로 입력해 주세요 (1~{max_rank}, 또는 0=취소).")
            continue
        chosen = by_rank.get(num)
        if chosen is None:
            print(f"선택 가능한 순위는 1~{max_rank}입니다. 다시 입력해 주세요.")
            continue
        return chosen


def apply_from_saved_report(select_rank: int | None = None, auto_apply: bool = False) -> int:
    if not REPORT_JSON_PATH.is_file():
        print(f"저장된 벤치마크 리포트가 없습니다: {REPORT_JSON_PATH}", file=sys.stderr)
        print("먼저 benchmark-gpu.bat을 실행해 벤치마크를 완료해 주세요.", file=sys.stderr)
        return 1
    try:
        report = json.loads(REPORT_JSON_PATH.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        print(f"리포트 파일을 읽지 못했습니다: {exc}", file=sys.stderr)
        return 1
    gpu = report.get("gpu") or detect_gpu()
    evaluated = report.get("results") or []
    track = str(report.get("track") or "village_R01")
    print(f"=== 저장된 벤치마크 결과 선택 ({report.get('generatedAt', '')}) ===")
    print(f"GPU: {gpu.get('name', 'Unknown GPU')} ({gpu.get('totalGib', 0)} GiB) | 트랙: {track}")
    print(format_table(evaluated))
    try:
        chosen = choose_result_to_apply(evaluated, select_rank=select_rank, auto_apply=auto_apply)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    if not chosen:
        return 0
    saved = save_gpu_profile(gpu, chosen, track)
    print(
        f"\n[적용 완료] #{chosen['rank']} 조합이 {GPU_PROFILE_PATH} 에 저장되었습니다 "
        f"(GPU: {saved['gpu']}, envs={saved['envs']}, rollout={saved['rollout']}, "
        f"minibatch={saved['minibatch']}, graph-steps={saved['graph_steps']})."
    )
    print("허브(start.bat)를 재시작하거나 새 작업을 시작하면 선택한 설정이 자동 적용됩니다.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="KartSim GPU별 --minibatch/--envs/--graph-steps 매트릭스 벤치마크 및 자동 적용 도구")
    ap.add_argument("--map", default="village_R01", help="벤치마크 기준 트랙 ID (기본: village_R01)")
    ap.add_argument("--rollout", type=int, default=256, help="고정 rollout 스텝 수 (기본: 256)")
    ap.add_argument("--envs-list", default="", help="테스트할 --envs 쉼표 구분 목록 (비우면 GPU VRAM에 맞춰 자동 선택)")
    ap.add_argument("--minibatch-list", default="", help="테스트할 --minibatch 쉼표 구분 목록 (비우면 자동 선택)")
    ap.add_argument("--graph-steps-list", default="", help="테스트할 --graph-steps 쉼표 구분 목록 (비우면 자동 선택)")
    ap.add_argument("--rounds", type=int, default=6, help="조합당 PPO 라운드 수 (1라운드는 워밍업 제외, 기본: 6)")
    ap.add_argument("--timeout", type=float, default=180.0, help="조합당 최대 제한 시간(초, 기본: 180)")
    ap.add_argument("--max-vram-pct", type=float, default=92.0, help="안전 VRAM 상한 백분율 (기본: 92.0)")
    ap.add_argument("--prune-oom", action=argparse.BooleanOptionalAction, default=True,
                    help="특정 envs에서 OOM 발생 시 그 이상 envs 조합 자동 건너뛰기 (기본: 켜짐)")
    ap.add_argument("--apply", action="store_true", help="벤치마크 완료 후 선택한 조합을 webclone/farm/state/gpu-profile.json에 적용")
    ap.add_argument("--auto-apply", action="store_true", help="대화형 선택 없이 1위 조합을 즉시 자동 적용")
    ap.add_argument("--select-rank", type=int, default=None, help="대화형 입력 대신 지정한 순위 번호(예: 1, 2, 3 / 0=미적용)를 바로 적용")
    ap.add_argument("--select-from-report", action="store_true", help="벤치마크를 다시 돌리지 않고 마지막 리포트에서 순위를 골라 적용")
    ap.add_argument("--dry-run", action="store_true", help="실제 실행 없이 테스트 대상 매트릭스 조합만 출력")
    ap.add_argument("--show-profile", action="store_true", help="현재 저장된 GPU 프로파일 출력 후 종료")
    ap.add_argument("--reset-profile", action="store_true", help="저장된 GPU 프로파일 삭제(기본 자동 설정 복원)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.show_profile:
        if not GPU_PROFILE_PATH.is_file():
            print("저장된 GPU 최적화 프로파일이 없습니다. (--apply 옵션으로 벤치마크를 실행하세요)")
            return 0
        print(GPU_PROFILE_PATH.read_text("utf-8"))
        return 0
    if args.reset_profile:
        if GPU_PROFILE_PATH.is_file():
            GPU_PROFILE_PATH.unlink()
            print(f"GPU 프로파일을 초기화했습니다: {GPU_PROFILE_PATH}")
        else:
            print("삭제할 GPU 프로파일이 없습니다.")
        return 0
    if args.select_from_report:
        return apply_from_saved_report(select_rank=args.select_rank, auto_apply=args.auto_apply)

    gpu = detect_gpu()
    if not gpu["cuda"] and not args.dry_run:
        print("오류: CUDA GPU를 감지하지 못했습니다. NVIDIA GPU 환경(.venv)에서 실행해 주세요.", file=sys.stderr)
        return 1

    def_envs, def_mb, def_gs = default_matrix_for_vram(gpu["totalGib"] or 24.0, args.rollout)
    envs_list = parse_int_list(args.envs_list) if args.envs_list else def_envs
    mb_list = parse_int_list(args.minibatch_list) if args.minibatch_list else def_mb
    gs_list = parse_int_list(args.graph_steps_list) if args.graph_steps_list else def_gs
    candidates = build_candidates(args.rollout, envs_list, mb_list, gs_list)

    print(f"=== KartSim GPU 매트릭스 벤치마크 (rollout={args.rollout}) ===")
    print(f"GPU: {gpu['name']} ({gpu['totalGib']} GiB / {gpu['totalMib']} MiB)")
    print(f"트랙: {args.map} | 라운드: {args.rounds} (1라운드 워밍업 제외) | 조합 수: {len(candidates)}개")
    print(f"envs={envs_list} | minibatch={mb_list} | graph-steps={gs_list}")

    if not candidates:
        print("오류: 유효한 조합이 없습니다. rollout % graph_steps == 0 및 (envs * rollout) % minibatch == 0 조건을 확인하세요.", file=sys.stderr)
        return 2

    if args.dry_run:
        for idx, c in enumerate(candidates, 1):
            print(f"  [{idx:2d}] envs={c['envs']:5d}  minibatch={c['minibatch']:6d}  graph-steps={c['graph_steps']:3d}  (batch={c['batch_size']}, mb_cnt={c['num_minibatches']})")
        return 0

    results: list[dict[str, Any]] = []
    oom_envs_ceiling: int | None = None
    consecutive_errors = 0
    printed_detail_errors: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="kart_gpu_bench_") as td:
        tmp_root = Path(td)
        for idx, cand in enumerate(candidates, 1):
            if args.prune_oom and oom_envs_ceiling is not None and cand["envs"] >= oom_envs_ceiling:
                results.append({
                    **cand,
                    "status": "skipped_oom",
                    "error": f"envs>={oom_envs_ceiling} OOM으로 자동 건너뜀",
                    "roundsCompleted": 0,
                    "steadyFps": 0.0,
                    "warmupFps": 0.0,
                    "fpsCv": 0.0,
                    "peakVramMib": 0,
                    "peakVramPct": 0.0,
                    "wallSec": 0.0,
                })
                continue
            print(
                f"[{idx}/{len(candidates)}] 측정 중: envs={cand['envs']} minibatch={cand['minibatch']} "
                f"graph-steps={cand['graph_steps']} ...",
                flush=True,
            )
            res = run_single_trial(
                sys.executable,
                args.map,
                cand,
                args.rounds,
                args.timeout,
                gpu["totalMib"],
                tmp_root,
                idx,
            )
            results.append(res)
            if res["status"] == "ok":
                consecutive_errors = 0
                print(
                    f"    -> 안정 FPS={res['steadyFps']:.1f} | 피크 VRAM={res['peakVramMib']} MiB ({res['peakVramPct']:.1f}%) "
                    f"| 소요={res['wallSec']:.1f}s",
                    flush=True,
                )
            else:
                print(f"    -> 실패 ({res['status']}): {res['error']}", flush=True)
                if res["status"] == "oom":
                    consecutive_errors = 0
                    if oom_envs_ceiling is None or cand["envs"] < oom_envs_ceiling:
                        oom_envs_ceiling = cand["envs"]
                else:
                    tail_lines = res.get("errorTail") or []
                    err_key = res["error"]
                    if tail_lines and err_key not in printed_detail_errors:
                        printed_detail_errors.add(err_key)
                        print("    --- train.py 상세 로그 (마지막 12줄) ---", flush=True)
                        for tl in tail_lines:
                            print(f"    | {tl}", flush=True)
                        print("    ---------------------------------------", flush=True)
                    consecutive_errors += 1
                    if consecutive_errors >= 3 and not any(r["status"] == "ok" for r in results):
                        print(
                            "\n[중단] 연속 3회 일반 오류가 발생해 나머지 조합을 중단합니다. "
                            "위 상세 로그를 확인해 환경을 점검한 뒤 다시 실행해 주세요.",
                            file=sys.stderr,
                            flush=True,
                        )
                        break

    evaluated = evaluate_results(results, max_vram_pct=args.max_vram_pct)
    winner = evaluated[0] if evaluated and evaluated[0]["eligible"] else None
    write_reports(gpu, args, evaluated, winner)

    print("\n=== 벤치마크 결과 순위 ===")
    print(format_table(evaluated))
    print(f"\n리포트 저장 완료: {REPORT_MD_PATH}")

    if not winner:
        print("경고: 적용 가능한 유효 조합이 없습니다. VRAM 상한이나 조합 범위를 낮춰 다시 시도하세요.", file=sys.stderr)
        return 3

    print(
        f"\n추천 최적 설정: --workers 1 --envs {winner['envs']} --rollout {winner['rollout']} "
        f"--minibatch {winner['minibatch']} --graph-steps {winner['graph_steps']} "
        f"(안정 FPS {winner['steadyFps']:.1f}, 피크 VRAM {winner['peakVramMib']} MiB / {winner['peakVramPct']:.1f}%)"
    )

    if args.apply or args.auto_apply or args.select_rank is not None:
        try:
            chosen = choose_result_to_apply(
                evaluated,
                select_rank=args.select_rank,
                auto_apply=args.auto_apply,
            )
        except ValueError as exc:
            print(f"오류: {exc}", file=sys.stderr)
            return 2
        if chosen:
            saved = save_gpu_profile(gpu, chosen, args.map)
            print(
                f"\n[적용 완료] #{chosen['rank']} 조합이 {GPU_PROFILE_PATH} 에 저장되었습니다 "
                f"(GPU: {saved['gpu']}, envs={saved['envs']}, rollout={saved['rollout']}, "
                f"minibatch={saved['minibatch']}, graph-steps={saved['graph_steps']})."
            )
            print("허브(start.bat)를 재시작하거나 새 작업을 시작하면 선택한 설정이 자동 적용됩니다.")
    else:
        print("원하는 순위를 적용하려면 --apply 또는 --select-from-report 옵션을 사용해 주세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
