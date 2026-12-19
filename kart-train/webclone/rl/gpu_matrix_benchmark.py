#!/usr/bin/env python3
"""GPU Matrix Benchmark, VRAM Ceiling Calibrator & Auto-Applier for KartSim Warp RL Training.

Supports all 9 registered model backbones (`mlp_82`, `mlp_82_wide`, `resmlp_82_silu`, `resmlp_82_twin`,
`pro_137_gru_lite`, `pro_137`, `pro_137_xl`, `foundation_base`, `foundation_xl`) across BOTH FP32 and BF16 precisions in a two-phase workflow:
  Phase 1 (VRAM Ceiling Pre-Measurement):
    Probes each (model, precision) pair with fast trials to find the maximum (`envs`, `minibatch`)
    that fits within the GPU's VRAM limit without OOM.
  Phase 2 (Calibrated Upper-Bound Matrix Benchmark):
    Calibrates the matrix upper bound directly from the measured VRAM ceiling, benchmarks
    steady-state FPS, peak VRAM headroom, and stability, and optionally writes per-architecture
    FP32 & BF16 profiles to `webclone/farm/state/gpu-profile.json` so `farm.py` applies them automatically.

Usage:
  python webclone/rl/gpu_matrix_benchmark.py --rollout 256 --apply
  python webclone/rl/gpu_matrix_benchmark.py --rollout 256 --archs mlp,mlp_xl,pro_137,pro_137_xl,foundation,foundation_xl --precisions fp32,bf16 --apply
  python webclone/rl/gpu_matrix_benchmark.py --rollout 256 --archs pro_137_xl --bf16 --apply
  python webclone/rl/gpu_matrix_benchmark.py --dry-run
  python webclone/rl/gpu_matrix_benchmark.py --show-profile
  python webclone/rl/gpu_matrix_benchmark.py --reset-profile
"""
from __future__ import annotations

import argparse
import csv
import ctypes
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
    "cumemalloc",
)

DEFAULT_PRECISIONS: tuple[str, ...] = ("fp32", "bf16")

DEFAULT_MAX_VRAM_PCT: float = 80.0

BENCHMARK_ARCHS: tuple[dict[str, Any], ...] = (
    {
        "id": "foundation_xl",
        "label": "Foundation XL (56.6M)",
        "aliases": ("foundation_xl", "foundation-xl", "foundation xl", "foundationxl"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 256), (18.5, 512), (28.5, 1024), (9999.0, 2048)),
        "probe_hard_max_envs": 16384,
        "min_envs": 64,
        "max_probe_minibatch": 524288,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "foundation_base",
        "label": "Foundation (18.1M)",
        "aliases": ("foundation", "foundation_base", "foundation-base", "foundation base"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 512), (18.5, 1024), (28.5, 2048), (9999.0, 4096)),
        "probe_hard_max_envs": 16384,
        "min_envs": 64,
        "max_probe_minibatch": 524288,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "pro_137_xl",
        "label": "Pro 137 XL (137차원 · 768/1024)",
        "aliases": ("pro_xl", "pro-xl", "pro xl", "pro_137_xl", "pro137xl"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 2048), (18.5, 4096), (28.5, 8192), (9999.0, 16384)),
        "probe_hard_max_envs": 65536,
        "min_envs": 128,
        "max_probe_minibatch": 2097152,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "pro_137",
        "label": "Pro 137 (137차원)",
        "aliases": ("pro", "pro_137", "pro137"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 2048), (18.5, 4096), (28.5, 8192), (9999.0, 16384)),
        "probe_hard_max_envs": 65536,
        "min_envs": 128,
        "max_probe_minibatch": 2097152,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "pro_137_gru_lite",
        "label": "Pro 경량 GRU (137차원)",
        "aliases": ("pro_gru", "pro-gru", "pro_137_gru_lite", "pro_gru_lite", "gru_lite", "gru"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 1024), (18.5, 2048), (28.5, 4096), (9999.0, 8192)),
        "probe_hard_max_envs": 65536,
        "min_envs": 128,
        "max_probe_minibatch": 2097152,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "resmlp_82_twin",
        "label": "잔차 MLP Twin-Gamma (82차원 · SiLU)",
        "aliases": ("resmlp_twin", "resmlp-twin", "resmlp_82_twin", "res_twin"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 8192), (18.5, 16384), (28.5, 32768), (9999.0, 65536)),
        "probe_hard_max_envs": 262144,
        "min_envs": 256,
        "max_probe_minibatch": 4194304,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "resmlp_82_silu",
        "label": "잔차 MLP (82차원 · SiLU)",
        "aliases": ("resmlp", "resmlp_silu", "resmlp-silu", "resmlp_82_silu", "res_silu"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 8192), (18.5, 16384), (28.5, 32768), (9999.0, 65536)),
        "probe_hard_max_envs": 262144,
        "min_envs": 256,
        "max_probe_minibatch": 4194304,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "mlp_82_wide",
        "label": "MLP XL (82차원 · 512×3)",
        "aliases": ("mlp_xl", "mlp-xl", "mlp xl", "mlp_82_wide", "mlp_wide", "mlpxl"),
        "uses_graph_steps": False,
        "probe_seed_envs": ((10.5, 16384), (18.5, 32768), (28.5, 65536), (9999.0, 131072)),
        "probe_hard_max_envs": 262144,
        "min_envs": 256,
        "max_probe_minibatch": 4194304,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
    {
        "id": "mlp_82",
        "label": "MLP (82차원)",
        "aliases": ("mlp", "mlp_82", "mlp82"),
        "uses_graph_steps": True,
        "probe_seed_envs": ((10.5, 32768), (18.5, 65536), (28.5, 98304), (9999.0, 131072)),
        "probe_hard_max_envs": 262144,
        "min_envs": 256,
        "max_probe_minibatch": 4194304,
        "probe_timeout_s": 300.0,
        "trial_timeout_s": 300.0,
    },
)

ARCH_BY_ID: dict[str, dict[str, Any]] = {spec["id"]: spec for spec in BENCHMARK_ARCHS}
ARCH_ALIAS_MAP: dict[str, str] = {}
for _spec in BENCHMARK_ARCHS:
    ARCH_ALIAS_MAP[_spec["id"].lower()] = _spec["id"]
    for _alias in _spec["aliases"]:
        ARCH_ALIAS_MAP[_alias.lower()] = _spec["id"]
        ARCH_ALIAS_MAP[_alias.lower().replace("-", "_").replace(" ", "_")] = _spec["id"]

DEFAULT_ARCH_IDS: tuple[str, ...] = tuple(spec["id"] for spec in BENCHMARK_ARCHS)


def now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resolve_timeouts_for_arch(
    arch_id: str,
    *,
    timeout_override: float = 0.0,
    probe_timeout_override: float = 0.0,
) -> tuple[float, float]:
    """Return (probe_timeout_s, trial_timeout_s) for an architecture, honoring explicit CLI overrides."""
    meta = ARCH_BY_ID.get(arch_id) or BENCHMARK_ARCHS[0]
    trial_t = float(timeout_override) if float(timeout_override) > 0 else float(meta.get("trial_timeout_s", 300.0))
    probe_t = (
        float(probe_timeout_override)
        if float(probe_timeout_override) > 0
        else float(meta.get("probe_timeout_s", 300.0))
    )
    return min(trial_t, probe_t), trial_t


def resolve_arch_id(raw: str) -> str:
    norm = re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower())
    if norm in ARCH_ALIAS_MAP:
        return ARCH_ALIAS_MAP[norm]
    valid = ", ".join(DEFAULT_ARCH_IDS)
    raise ValueError(f"지원하지 않는 모델 아키텍처입니다: {raw!r} (지원 목록: {valid})")


def parse_arch_list(raw: str) -> list[str]:
    text = str(raw or "").strip()
    if not text or text.lower() in ("all", "a", "*"):
        return list(DEFAULT_ARCH_IDS)
    out: list[str] = []
    n_archs = len(DEFAULT_ARCH_IDS)
    tokens = [t for t in re.split(r"[\s,]+", text) if t]
    for tok in tokens:
        low = tok.lower()
        if low in ("all", "a", "*"):
            for arch_id in DEFAULT_ARCH_IDS:
                if arch_id not in out:
                    out.append(arch_id)
            continue
        m_range = re.fullmatch(r"(\d+)-(\d+)", tok)
        if m_range:
            lo, hi = int(m_range.group(1)), int(m_range.group(2))
            if lo > hi:
                lo, hi = hi, lo
            if lo < 1 or hi > n_archs:
                raise ValueError(f"모델 번호 범위가 올바르지 않습니다: {tok!r} (유효 범위: 1~{n_archs})")
            for idx in range(lo, hi + 1):
                aid = DEFAULT_ARCH_IDS[idx - 1]
                if aid not in out:
                    out.append(aid)
            continue
        if tok.isdigit():
            idx = int(tok)
            if idx < 1 or idx > n_archs:
                raise ValueError(f"모델 번호가 올바르지 않습니다: {tok!r} (유효 범위: 1~{n_archs})")
            aid = DEFAULT_ARCH_IDS[idx - 1]
            if aid not in out:
                out.append(aid)
            continue
        arch_id = resolve_arch_id(tok)
        if arch_id not in out:
            out.append(arch_id)
    if not out:
        return list(DEFAULT_ARCH_IDS)
    return out


def _load_existing_report_archs(gpu_name: str = "") -> dict[str, dict[str, Any]]:
    """Load previously benchmarked arch reports from gpu-benchmark-report.json if compatible."""
    if not REPORT_JSON_PATH.is_file():
        return {}
    try:
        data = json.loads(REPORT_JSON_PATH.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    prev_gpu = str((data.get("gpu") or {}).get("name") or "")
    if gpu_name and prev_gpu and prev_gpu != gpu_name and prev_gpu != "Unknown GPU":
        return {}
    archs = data.get("archs")
    return dict(archs) if isinstance(archs, dict) else {}


def _format_saved_status_badge(arch_id: str, existing_archs: dict[str, dict[str, Any]], gpu_name: str = "") -> str:
    parts: list[str] = []
    rep = existing_archs.get(arch_id)
    if isinstance(rep, dict):
        prec_map = rep.get("precisions") if isinstance(rep.get("precisions"), dict) else {}
        for prec in ("fp32", "bf16"):
            p_rep = prec_map.get(prec)
            win = p_rep.get("winner") if isinstance(p_rep, dict) else None
            if isinstance(win, dict) and float(win.get("steadyFps") or 0) > 0:
                fps_k = float(win["steadyFps"]) / 1000.0
                parts.append(f"{prec.upper()} {fps_k:.1f}k")
    if not parts and GPU_PROFILE_PATH.is_file():
        try:
            prof = json.loads(GPU_PROFILE_PATH.read_text("utf-8"))
            g_ent = (prof.get("profiles") or {}).get(gpu_name or prof.get("activeGpu") or "") or {}
            a_ent = (g_ent.get("archs") or {}).get(arch_id) or {}
            if isinstance(a_ent, dict):
                if float(a_ent.get("steadyFps") or 0) > 0:
                    parts.append(f"FP32 {float(a_ent['steadyFps']) / 1000.0:.1f}k")
                bf = a_ent.get("bf16")
                if isinstance(bf, dict) and float(bf.get("steadyFps") or 0) > 0:
                    parts.append(f"BF16 {float(bf['steadyFps']) / 1000.0:.1f}k")
        except (OSError, ValueError):
            pass
    if parts:
        return f"[저장됨: {' / '.join(parts)}]"
    return "[미측정]"


def prompt_arch_selection(gpu: dict[str, Any]) -> list[str] | None:
    """Interactive 1~6 model selection menu showing already saved benchmark status."""
    gpu_name = str(gpu.get("name") or "")
    existing_archs = _load_existing_report_archs(gpu_name)
    print("\n=== 벤치마크 대상 모델 선택 (기존 미선택 모델 데이터는 자동 유지) ===", flush=True)
    for idx, spec in enumerate(BENCHMARK_ARCHS, 1):
        badge = _format_saved_status_badge(spec["id"], existing_archs, gpu_name)
        print(f"  {idx}. {spec['id']:<15} — {spec['label']:<30} {badge}", flush=True)
    print("  a. 전체 모델 (1~6 모두 실행)", flush=True)
    print("  0. 취소 (종료)", flush=True)
    while True:
        try:
            raw = input("실행할 모델 번호 입력 (예: 1 / 1,2 / 1-3 / a, Enter=전체): ").strip()
        except EOFError:
            return list(DEFAULT_ARCH_IDS)
        if raw.lower() in ("0", "q", "quit", "exit"):
            return None
        try:
            return parse_arch_list(raw)
        except ValueError as exc:
            print(f"  입력 오류: {exc}", flush=True)


def parse_precision_list(raw: str, *, bf16_flag: bool = False) -> list[str]:
    text = str(raw or "").strip().lower()
    if not text:
        return ["bf16"] if bf16_flag else list(DEFAULT_PRECISIONS)
    if text == "all":
        return list(DEFAULT_PRECISIONS)
    out: list[str] = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok == "all":
            for p in DEFAULT_PRECISIONS:
                if p not in out:
                    out.append(p)
            continue
        if tok not in DEFAULT_PRECISIONS:
            raise ValueError(f"지원하지 않는 정밀도입니다: {tok!r} (지원: fp32, bf16, all)")
        if tok not in out:
            out.append(tok)
    if not out:
        return list(DEFAULT_PRECISIONS)
    return out


def get_arch_meta(arch_id: str) -> dict[str, Any]:
    return ARCH_BY_ID[resolve_arch_id(arch_id)]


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


def seed_envs_for_arch(arch_id: str, total_gib: float) -> int:
    meta = get_arch_meta(arch_id)
    gib = float(total_gib or 24.0)
    for max_gib, seed in meta["probe_seed_envs"]:
        if gib <= max_gib:
            return int(seed)
    return int(meta["probe_seed_envs"][-1][1])


def envs_step_granularity(envs: int) -> int:
    if envs >= 16384:
        return 2048
    if envs >= 8192:
        return 1024
    if envs >= 2048:
        return 512
    if envs >= 512:
        return 256
    return 64


def snap_envs(value: int, *, floor: int = 64, ceiling: int | None = None) -> int:
    val = max(int(floor), int(value))
    step = envs_step_granularity(val)
    snapped = max(int(floor), (val // step) * step)
    if ceiling is not None:
        snapped = min(snapped, int(ceiling))
        if snapped < floor:
            snapped = max(64, int(ceiling))
    return max(64, snapped)


def choose_probe_graph_steps(arch_id: str, rollout: int) -> int:
    for g in (64, 32, 16, 8, 4, 2, 1):
        if g <= rollout and rollout % g == 0:
            return g
    return 0


def choose_probe_minibatch(envs: int, rollout: int, max_mb: int | None = None) -> int:
    """Pick a safe, valid power-of-2 minibatch dividing (envs * rollout) for VRAM ceiling probing."""
    batch = max(1, int(envs) * int(rollout))
    target = max(4096, batch // 16)
    if max_mb is not None:
        target = min(target, int(max_mb))
    mb = 1
    while mb * 2 <= target:
        mb *= 2
    while mb > 256 and batch % mb != 0:
        mb //= 2
    if batch % mb != 0:
        return batch
    return mb


def default_graph_steps_for_arch(arch_id: str, total_gib: float, rollout: int) -> list[int]:
    meta = get_arch_meta(arch_id)
    if not meta["uses_graph_steps"]:
        return [choose_probe_graph_steps(arch_id, rollout)]
    if total_gib <= 18.5:
        raw = [64, 32, 16]
    else:
        raw = [128, 64, 32]
    valid = [g for g in raw if g == 0 or (g <= rollout and rollout % g == 0)]
    return valid or [choose_probe_graph_steps(arch_id, rollout)]


def default_matrix_for_vram(
    total_gib: float,
    rollout: int,
    arch_id: str = "mlp_82",
) -> tuple[list[int], list[int], list[int]]:
    """Fallback (envs, minibatch, graph_steps) candidates when VRAM probing is disabled."""
    seed = seed_envs_for_arch(arch_id, total_gib)
    meta = get_arch_meta(arch_id)
    min_e = int(meta["min_envs"])
    envs = sorted({
        max(min_e, snap_envs(seed // 2, floor=min_e)),
        max(min_e, snap_envs(int(seed * 0.75), floor=min_e)),
        min(int(meta["probe_hard_max_envs"]), snap_envs(seed, floor=min_e)),
    }, reverse=True)
    max_batch = max(envs) * rollout
    min_batch = min(envs) * rollout
    mb_cap = min(int(meta["max_probe_minibatch"]), max_batch // 4 if max_batch >= 16384 else max_batch)
    mb_floor = max(4096, min_batch // 32)
    minibatches = build_calibrated_minibatches(envs, rollout, mb_cap, min_mb=mb_floor)
    graph_steps = default_graph_steps_for_arch(arch_id, total_gib, rollout)
    return envs, minibatches, graph_steps


def build_calibrated_minibatches(
    envs_list: list[int],
    rollout: int,
    max_vram_minibatch: int,
    *,
    min_mb: int = 4096,
    max_count: int = 4,
) -> list[int]:
    """Generate clean power-of-2 minibatch candidates bounded by max_vram_minibatch."""
    if not envs_list:
        return []
    max_batch = max(envs_list) * rollout
    cap = min(max_batch, max(1024, int(max_vram_minibatch)))
    pows: list[int] = []
    cur = 1024
    while cur <= cap:
        if cur >= min_mb or cur * 2 > cap:
            if any((e * rollout) % cur == 0 for e in envs_list):
                pows.append(cur)
        cur *= 2
    if not pows:
        p = choose_probe_minibatch(max(envs_list), rollout, max_mb=cap)
        pows = [p]
    if len(pows) > max_count:
        pows = pows[-max_count:]
    return sorted(set(pows), reverse=True)


def calibrate_matrix_from_ceiling(
    *,
    arch_id: str,
    rollout: int,
    total_gib: float,
    max_vram_envs: int,
    max_vram_minibatch: int,
    headroom_scale: float = 1.0,
    user_envs_list: list[int] | None = None,
    user_mb_list: list[int] | None = None,
    user_gs_list: list[int] | None = None,
) -> tuple[list[int], list[int], list[int], int]:
    """Calibrate (envs, minibatch, graph_steps) upper bounds from the measured VRAM ceiling."""
    meta = get_arch_meta(arch_id)
    min_e = min(int(meta["min_envs"]), max(64, int(max_vram_envs)))
    scale = max(0.5, min(1.0, float(headroom_scale)))
    calibrated_max_envs = snap_envs(int(max_vram_envs * scale), floor=min_e, ceiling=max_vram_envs)

    if user_envs_list:
        envs_list = sorted({e for e in user_envs_list if e <= calibrated_max_envs}, reverse=True)
        if not envs_list:
            envs_list = [calibrated_max_envs]
    else:
        # High-to-low tiers: 100%, 75%, 50% (skipping 25% low-load tier to cut benchmark time)
        raw_levels = (
            calibrated_max_envs,
            snap_envs(int(calibrated_max_envs * 0.75), floor=min_e, ceiling=calibrated_max_envs),
            snap_envs(int(calibrated_max_envs * 0.50), floor=min_e, ceiling=calibrated_max_envs),
        )
        envs_list = sorted({e for e in raw_levels if min_e <= e <= calibrated_max_envs}, reverse=True)
        if not envs_list:
            envs_list = [calibrated_max_envs]

    max_mb_cap = min(int(max_vram_minibatch), max(envs_list) * rollout)
    if user_mb_list:
        mb_list = sorted({m for m in user_mb_list if m <= max_mb_cap}, reverse=True)
        if not mb_list:
            mb_list = [choose_probe_minibatch(max(envs_list), rollout, max_mb=max_mb_cap)]
    else:
        min_batch = min(envs_list) * rollout
        mb_floor = max(4096, min_batch // 32)
        mb_list = build_calibrated_minibatches(envs_list, rollout, max_mb_cap, min_mb=mb_floor, max_count=4)

    if user_gs_list:
        gs_list = sorted(
            {g for g in user_gs_list if g == 0 or (g <= rollout and rollout % g == 0)},
            reverse=True,
        )
        if not gs_list:
            gs_list = [choose_probe_graph_steps(arch_id, rollout)]
    else:
        gs_list = default_graph_steps_for_arch(arch_id, total_gib, rollout)

    return envs_list, mb_list, gs_list, calibrated_max_envs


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
    *,
    arch: str = "mlp_82",
    bf16: bool = False,
) -> list[dict[str, Any]]:
    """Generate valid (arch, precision, envs, minibatch, graph_steps) matrix entries for the given rollout."""
    candidates: list[dict[str, Any]] = []
    precision = "bf16" if bf16 else "fp32"
    for envs, minibatch, gsteps in itertools.product(envs_list, minibatch_list, graph_steps_list):
        if envs <= 0 or minibatch <= 0 or gsteps < 0:
            continue
        if gsteps > 0 and (gsteps > rollout or rollout % gsteps != 0):
            continue
        batch = envs * rollout
        if minibatch > batch or batch % minibatch != 0:
            continue
        candidates.append({
            "arch": arch,
            "precision": precision,
            "bf16": bool(bf16),
            "rollout": rollout,
            "envs": envs,
            "minibatch": minibatch,
            "graph_steps": gsteps,
            "batch_size": batch,
            "num_minibatches": batch // minibatch,
        })
    return candidates


class _NvmlMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlVramReader:
    """Fast, zero-subprocess NVML VRAM reader via nvml.dll / libnvidia-ml.so.1."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = None
        self._handle = ctypes.c_void_p()
        self._initialized = False
        lib_names = ("nvml.dll",) if os.name == "nt" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
        for name in lib_names:
            try:
                lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
                if lib.nvmlInit_v2() == 0:
                    if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(device_index), ctypes.byref(self._handle)) == 0:
                        self._lib = lib
                        self._initialized = True
                        break
                    lib.nvmlShutdown()
            except Exception:
                continue

    @property
    def available(self) -> bool:
        return self._initialized and self._lib is not None

    def read_used_mib(self) -> int | None:
        if not self.available:
            return None
        info = _NvmlMemoryInfo()
        try:
            rc = self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(info))
            if rc == 0:
                return int(info.used // (1024 * 1024))
        except Exception:
            return None
        return None

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
        self._initialized = False
        self._lib = None


def _kill_proc_tree(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass


class VramMonitor:
    """Polls GPU VRAM (NVML direct first, nvidia-smi fallback) and aborts trials exceeding abort_mib."""

    def __init__(
        self,
        interval_s: float = 0.3,
        *,
        abort_mib: int = 0,
        total_mib: int = 0,
        abort_pct: float = 0.0,
        abort_streak: int = 2,
        on_abort=None,
        reader_fn=None,
    ) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0
        self.abort_mib = int(abort_mib or 0)
        self.total_mib = int(total_mib or 0)
        self.abort_pct = float(abort_pct or 0.0)
        self.abort_streak = max(1, int(abort_streak))
        self.on_abort = on_abort
        self.aborted = False
        self._over_count = 0
        self._reader_fn = reader_fn
        self._nvml: _NvmlVramReader | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=3.0)
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None
        return self.peak_mib

    def _read_used_mib(self) -> int | None:
        if self._reader_fn is not None:
            return self._reader_fn()
        if self._nvml is None:
            self._nvml = _NvmlVramReader(0)
        if self._nvml.available:
            val = self._nvml.read_used_mib()
            if val is not None:
                return val
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            if out:
                return int(float(out.splitlines()[0].strip()))
        except Exception:
            return None
        return None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used = self._read_used_mib()
                if used is not None and used > 0:
                    if used > self.peak_mib:
                        self.peak_mib = used
                    if self.abort_mib > 0 and not self.aborted:
                        if used > self.abort_mib:
                            self._over_count += 1
                            if self._over_count >= self.abort_streak:
                                self.aborted = True
                                pct_now = (used / self.total_mib * 100.0) if self.total_mib > 0 else 0.0
                                lim_str = f"{self.abort_pct:.1f}%" if self.abort_pct > 0 else f"{self.abort_mib} MiB"
                                print(
                                    f"    [VRAM 감시] {used} MiB ({pct_now:.1f}% > {lim_str}) 초과 감지 -> 프로세스 즉시 종료",
                                    flush=True,
                                )
                                if self.on_abort is not None:
                                    try:
                                        self.on_abort()
                                    except Exception:
                                        pass
                                return
                        else:
                            self._over_count = 0
            except Exception:
                # Never terminate the monitor thread on transient polling failures
                pass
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

    stderr_lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    for ln in reversed(stderr_lines):
        if ln.startswith("RESULT shortcutEntries="):
            continue
        return f"exit code {rc}: {ln[:200]}", (stderr_lines[-15:] or lines[-15:])

    stdout_lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for ln in reversed(stdout_lines):
        if ln.startswith("RESULT shortcutEntries="):
            continue
        return f"exit code {rc} (no stderr; last stdout: {ln[:160]})", lines[-15:]

    return f"exit code {rc}", lines[-15:]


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
    candidate: dict[str, Any],
    rounds: int,
    timeout_s: float,
    total_vram_mib: int,
    tmp_root: Path,
    trial_idx: int,
    *,
    vram_abort_pct: float = 0.0,
) -> dict[str, Any]:
    arch = str(candidate.get("arch") or "mlp_82")
    bf16 = bool(candidate.get("bf16", False))
    prec = "bf16" if bf16 else "fp32"
    run_name = (
        f"bench_{arch}_{prec}_r{candidate['rollout']}_e{candidate['envs']}"
        f"_mb{candidate['minibatch']}_g{candidate['graph_steps']}_{trial_idx}"
    )
    cmd = [
        python_exe,
        "-u",
        str(TRAIN_SCRIPT),
        "--arch", arch,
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
    if bf16:
        cmd.append("--bf16")

    abort_mib = (
        int(round(total_vram_mib * (float(vram_abort_pct) / 100.0)))
        if (total_vram_mib > 0 and float(vram_abort_pct) > 0.0)
        else 0
    )
    proc_holder: list[subprocess.Popen[str] | None] = [None]

    def _kill_proc() -> None:
        _kill_proc_tree(proc_holder[0])

    monitor = VramMonitor(
        interval_s=0.3,
        abort_mib=abort_mib,
        total_mib=total_vram_mib,
        abort_pct=float(vram_abort_pct),
        abort_streak=2,
        on_abort=_kill_proc,
    )
    t0 = time.perf_counter()
    status = "ok"
    error_msg = ""
    stdout = ""
    stderr = ""
    rc = 0
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(HERE),
            env=build_trial_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        proc_holder[0] = proc
        monitor.start()
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            _kill_proc()
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except Exception:
                stdout, stderr = "", ""
            status = "timeout"
            error_msg = f"timeout after {timeout_s:.0f}s"
            rc = -1
    finally:
        wall_s = round(time.perf_counter() - t0, 2)
        peak_mib = monitor.stop()

    error_tail: list[str] = []
    combined_low = (stdout + "\n" + stderr).lower()
    if monitor.aborted:
        status = "vram_exceeded"
        pct_now = round((peak_mib / total_vram_mib) * 100.0, 1) if total_vram_mib > 0 else 0.0
        error_msg = f"VRAM 상한 초과 조기 중단 ({peak_mib} MiB / {pct_now:.1f}% > {vram_abort_pct:.1f}%)"
    elif status == "ok" and rc != 0:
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

    shutil.rmtree(tmp_root / run_name, ignore_errors=True)

    stderr_tail = [ln.rstrip() for ln in stderr.splitlines() if ln.strip()][-15:]
    return {
        **candidate,
        "arch": arch,
        "precision": prec,
        "bf16": bf16,
        "status": status,
        "returnCode": rc,
        "error": error_msg,
        "errorTail": error_tail,
        "stderrTail": stderr_tail,
        "roundsCompleted": len(fps_series),
        "steadyFps": steady_fps,
        "warmupFps": warmup_fps,
        "fpsCv": fps_cv,
        "peakVramMib": peak_mib,
        "peakVramPct": peak_vram_pct,
        "wallSec": wall_s,
    }


def _probe_fits_vram(
    res: dict[str, Any],
    vram_limit_pct: float,
    max_wall_s: float = 0.0,
) -> bool:
    if res.get("status") != "ok":
        return False
    pct = float(res.get("peakVramPct") or 0.0)
    if pct > 0.0 and pct > vram_limit_pct:
        return False
    wall_s = float(res.get("wallSec") or 0.0)
    if max_wall_s > 0.0 and wall_s > max_wall_s:
        return False
    return True


def probe_vram_ceiling(
    *,
    arch_id: str,
    python_exe: str,
    track: str,
    rollout: int,
    bf16: bool,
    gpu: dict[str, Any],
    probe_rounds: int,
    probe_timeout_s: float,
    vram_limit_pct: float,
    tmp_root: Path,
    max_probe_envs: int | None = None,
    trial_rounds: int = 6,
    trial_timeout_s: float = 0.0,
    trial_runner=run_single_trial,
) -> dict[str, Any]:
    """Phase 1: Pre-measure the maximum (envs, minibatch) that VRAM and Phase 2 time budget can accommodate for `(arch_id, bf16)`."""
    meta = get_arch_meta(arch_id)
    prec = "bf16" if bf16 else "fp32"
    prec_u = prec.upper()
    total_mib = int(gpu.get("totalMib") or 0)
    total_gib = float(gpu.get("totalGib") or 24.0)
    hard_max = int(meta["probe_hard_max_envs"])
    if max_probe_envs is not None and max_probe_envs > 0:
        hard_max = min(hard_max, int(max_probe_envs))
    min_e = min(int(meta["min_envs"]), hard_max)
    gsteps = choose_probe_graph_steps(arch_id, rollout)
    mb_cap = int(meta["max_probe_minibatch"])

    max_probe_wall_s = 0.0
    effective_probe_timeout_s = float(probe_timeout_s)
    if trial_timeout_s > 0.0 and trial_rounds > 0 and probe_rounds > 0:
        projected_cap = (
            float(trial_timeout_s) * 0.90 * (float(probe_rounds) / float(max(1, trial_rounds))) + 15.0
        )
        max_probe_wall_s = min(float(probe_timeout_s), max(35.0, projected_cap))
        effective_probe_timeout_s = min(float(probe_timeout_s), max_probe_wall_s + 10.0)

    def _fits(r: dict[str, Any]) -> bool:
        return _probe_fits_vram(r, vram_limit_pct, max_wall_s=max_probe_wall_s)

    history: list[dict[str, Any]] = []
    tested: dict[tuple[int, int], dict[str, Any]] = {}
    probe_idx = 0
    consecutive_non_oom = 0

    def _run_probe(envs: int, minibatch: int, phase_tag: str) -> dict[str, Any]:
        nonlocal probe_idx, consecutive_non_oom
        key = (int(envs), int(minibatch))
        if key in tested:
            return tested[key]
        probe_idx += 1
        cand = {
            "arch": arch_id,
            "precision": prec,
            "bf16": bool(bf16),
            "rollout": rollout,
            "envs": int(envs),
            "minibatch": int(minibatch),
            "graph_steps": gsteps,
            "batch_size": int(envs) * rollout,
            "num_minibatches": (int(envs) * rollout) // int(minibatch),
        }
        print(
            f"  [선측정/{phase_tag}] arch={arch_id} ({prec_u}) envs={envs} minibatch={minibatch} gsteps={gsteps} ...",
            flush=True,
        )
        abort_pct = float(vram_limit_pct) if float(vram_limit_pct) > 0 else 0.0
        if trial_runner is run_single_trial:
            res = trial_runner(
                python_exe,
                track,
                cand,
                probe_rounds,
                effective_probe_timeout_s,
                total_mib,
                tmp_root,
                9000 + probe_idx,
                vram_abort_pct=abort_pct,
            )
        else:
            res = trial_runner(
                python_exe,
                track,
                cand,
                probe_rounds,
                effective_probe_timeout_s,
                total_mib,
                tmp_root,
                9000 + probe_idx,
            )
        fits = _fits(res)
        res_summary = {
            "phase": phase_tag,
            "precision": prec,
            "envs": int(envs),
            "minibatch": int(minibatch),
            "graph_steps": gsteps,
            "status": res["status"],
            "fitsVram": fits,
            "steadyFps": res["steadyFps"],
            "peakVramMib": res["peakVramMib"],
            "peakVramPct": res["peakVramPct"],
            "wallSec": res["wallSec"],
            "error": res.get("error") or "",
        }
        history.append(res_summary)
        tested[key] = res
        if fits:
            consecutive_non_oom = 0
            print(
                f"    -> 수용 가능 (FPS={res['steadyFps']:.1f}, VRAM={res['peakVramMib']} MiB / {res['peakVramPct']:.1f}%, 소요={res['wallSec']:.1f}s)",
                flush=True,
            )
        else:
            if res["status"] == "ok":
                pct = float(res.get("peakVramPct") or 0.0)
                if pct > vram_limit_pct:
                    reason = f"VRAM 상한 초과 ({pct:.1f}% > {vram_limit_pct:.1f}%)"
                else:
                    reason = (
                        f"본측정 시간 초과 예상 ({res['wallSec']:.1f}s > {max_probe_wall_s:.1f}s, "
                        f"{probe_rounds}r->{trial_rounds}r/{trial_timeout_s:.0f}s)"
                    )
            else:
                reason = f"{res['status']}: {res.get('error', '')}"
            print(f"    -> 상한 도달/실패 ({reason})", flush=True)
            if res["status"] not in ("ok", "oom", "timeout", "vram_exceeded"):
                consecutive_non_oom += 1
            else:
                consecutive_non_oom = 0
        return res

    # Step 1A: Exponential bracket search on envs
    cur = min(hard_max, max(min_e, seed_envs_for_arch(arch_id, total_gib)))
    low_ok: int | None = None
    high_fail: int | None = None
    best_ok_res: dict[str, Any] | None = None

    first_mb = choose_probe_minibatch(cur, rollout, max_mb=mb_cap)
    res = _run_probe(cur, first_mb, "envs-seed")
    if _fits(res):
        low_ok = cur
        best_ok_res = res
        while low_ok < hard_max and consecutive_non_oom < 2:
            nxt = min(hard_max, low_ok * 2)
            if nxt <= low_ok:
                break
            mb = choose_probe_minibatch(nxt, rollout, max_mb=mb_cap)
            r = _run_probe(nxt, mb, "envs-up")
            if _fits(r):
                low_ok = nxt
                best_ok_res = r
            else:
                high_fail = nxt
                break
    else:
        high_fail = cur
        while cur > 64 and consecutive_non_oom < 2:
            nxt = max(64, cur // 2)
            if nxt >= cur:
                break
            cur = nxt
            mb = choose_probe_minibatch(cur, rollout, max_mb=mb_cap)
            r = _run_probe(cur, mb, "envs-down")
            if _fits(r):
                low_ok = cur
                best_ok_res = r
                break
            high_fail = cur

    # Step 1B: Binary search refinement between low_ok and high_fail
    if low_ok is not None and high_fail is not None and consecutive_non_oom < 2:
        while (high_fail - low_ok) > envs_step_granularity(low_ok):
            mid = snap_envs((low_ok + high_fail) // 2, floor=low_ok, ceiling=high_fail)
            if mid <= low_ok or mid >= high_fail:
                break
            mb = choose_probe_minibatch(mid, rollout, max_mb=mb_cap)
            r = _run_probe(mid, mb, "envs-refine")
            if _fits(r):
                low_ok = mid
                best_ok_res = r
            else:
                high_fail = mid
            if consecutive_non_oom >= 2:
                break

    if low_ok is None or best_ok_res is None:
        return {
            "arch": arch_id,
            "precision": prec,
            "bf16": bool(bf16),
            "enabled": True,
            "ok": False,
            "vramLimitPct": vram_limit_pct,
            "maxProbeWallSec": round(max_probe_wall_s, 1),
            "maxVramEnvs": 0,
            "maxVramMinibatch": 0,
            "peakVramMib": 0,
            "peakVramPct": 0.0,
            "probeFps": 0.0,
            "trials": history,
        }

    # Step 1C: Top-down probe for maximum VRAM-fitting minibatch at low_ok (largest -> smallest)
    max_vram_envs = int(low_ok)
    batch = max_vram_envs * rollout
    max_vram_mb = int(best_ok_res["minibatch"])
    mb_upper = min(mb_cap, batch // 2 if batch >= 8192 else batch)
    cand_mbs: list[int] = []
    cur_mb = max_vram_mb * 2
    while cur_mb <= mb_upper:
        if batch % cur_mb == 0:
            cand_mbs.append(cur_mb)
        cur_mb *= 2
    for test_mb in reversed(cand_mbs):
        if consecutive_non_oom >= 2:
            break
        r = _run_probe(max_vram_envs, test_mb, "mb-down")
        if _fits(r):
            max_vram_mb = test_mb
            best_ok_res = r
            break

    return {
        "arch": arch_id,
        "precision": prec,
        "bf16": bool(bf16),
        "enabled": True,
        "ok": True,
        "vramLimitPct": vram_limit_pct,
        "maxProbeWallSec": round(max_probe_wall_s, 1),
        "maxVramEnvs": max_vram_envs,
        "maxVramMinibatch": max_vram_mb,
        "peakVramMib": int(best_ok_res.get("peakVramMib") or 0),
        "peakVramPct": float(best_ok_res.get("peakVramPct") or 0.0),
        "probeFps": float(best_ok_res.get("steadyFps") or 0.0),
        "trials": history,
    }


def evaluate_results(results: list[dict[str, Any]], max_vram_pct: float = DEFAULT_MAX_VRAM_PCT) -> list[dict[str, Any]]:
    """Score and rank trials. Strictly disqualifies trials exceeding max_vram_pct."""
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
        if vram_pct > max_vram_pct:
            row["eligible"] = False
            row["score"] = 0.0
            row["note"] = f"VRAM 상한 초과 ({vram_pct:.1f}% > {max_vram_pct:.1f}%)"
            evaluated.append(row)
            continue

        stability_factor = max(0.92, 1.0 - min(0.25, float(row.get("fpsCv") or 0.0)) * 0.25)
        row["eligible"] = True
        row["score"] = round(row["steadyFps"] * stability_factor, 1)
        row["note"] = "안전"
        evaluated.append(row)

    evaluated.sort(key=lambda r: (r["eligible"], r["score"], r["steadyFps"]), reverse=True)
    for rank, row in enumerate(evaluated, 1):
        row["rank"] = rank if row["eligible"] else 0
    return evaluated


def format_table(evaluated: list[dict[str, Any]], *, show_arch: bool = False) -> str:
    if show_arch:
        header = (
            f"{'순위':>4} | {'모델':<15} | {'정밀도':>4} | {'envs':>6} | {'minibatch':>9} | {'gsteps':>6} | "
            f"{'안정 FPS':>9} | {'VRAM':>13} | {'소요':>6} | {'평가 점수':>9} | 상태"
        )
    else:
        header = (
            f"{'순위':>4} | {'envs':>6} | {'minibatch':>9} | {'gsteps':>6} | "
            f"{'안정 FPS':>9} | {'VRAM':>13} | {'소요':>6} | {'평가 점수':>9} | 상태"
        )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in evaluated:
        rank_s = f"#{r['rank']}" if r["rank"] else "-"
        vram_s = f"{r['peakVramMib']}MiB({r['peakVramPct']:.0f}%)" if r["peakVramMib"] else "-"
        if show_arch:
            arch_s = str(r.get("arch") or "mlp_82")
            prec_s = "BF16" if r.get("bf16") else "FP32"
            lines.append(
                f"{rank_s:>4} | {arch_s:<15} | {prec_s:>4} | {r['envs']:>6} | {r['minibatch']:>9} | {r['graph_steps']:>6} | "
                f"{r['steadyFps']:>9.1f} | {vram_s:>13} | {r['wallSec']:>5.1f}s | {r['score']:>9.1f} | {r['note']}"
            )
        else:
            lines.append(
                f"{rank_s:>4} | {r['envs']:>6} | {r['minibatch']:>9} | {r['graph_steps']:>6} | "
                f"{r['steadyFps']:>9.1f} | {vram_s:>13} | {r['wallSec']:>5.1f}s | {r['score']:>9.1f} | {r['note']}"
            )
    return "\n".join(lines)


def _iter_arch_precision_reports(arch_reports: dict[str, dict[str, Any]]):
    """Yield `(arch_id, label, precision, prec_report)` for both v2 and v3 report shapes."""
    for arch_id, rep in arch_reports.items():
        label = rep.get("label") or arch_id
        prec_map = rep.get("precisions")
        if isinstance(prec_map, dict) and prec_map:
            for prec, p_rep in prec_map.items():
                if isinstance(p_rep, dict):
                    yield arch_id, label, str(prec).lower(), p_rep
        else:
            prec = "bf16" if (rep.get("probe") or {}).get("bf16") else "fp32"
            yield arch_id, label, prec, rep


def format_arch_summary_table(arch_reports: dict[str, dict[str, Any]]) -> str:
    header = (
        f"{'모델':<15} | {'정밀도':>4} | {'선측정 최대 envs':>15} | {'최대 mb':>9} | {'보정 상한 envs':>13} | "
        f"{'최적 envs':>9} | {'최적 mb':>9} | {'안정 FPS':>9} | {'피크 VRAM':>14}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for arch_id, _label, prec, p_rep in _iter_arch_precision_reports(arch_reports):
        probe = p_rep.get("probe") or {}
        cal = p_rep.get("calibratedMatrix") or {}
        win = p_rep.get("winner")
        max_e = str(probe.get("maxVramEnvs") or "-")
        max_mb = str(probe.get("maxVramMinibatch") or "-")
        cal_e = str(cal.get("calibratedMaxEnvs") or (max(cal["envs"]) if cal.get("envs") else "-"))
        if win:
            win_e = str(win["envs"])
            win_mb = str(win["minibatch"])
            fps_s = f"{win['steadyFps']:.1f}"
            vram_s = f"{win['peakVramMib']}MiB({win['peakVramPct']:.0f}%)" if win.get("peakVramMib") else "-"
        else:
            win_e = win_mb = fps_s = vram_s = "-"
        lines.append(
            f"{arch_id:<15} | {prec.upper():>4} | {max_e:>15} | {max_mb:>9} | {cal_e:>13} | "
            f"{win_e:>9} | {win_mb:>9} | {fps_s:>9} | {vram_s:>14}"
        )
    return "\n".join(lines)


def _merge_arch_reports(
    existing_archs: dict[str, dict[str, Any]],
    new_archs: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Merge newly benchmarked (arch, precision) sets into existing saved reports without wiping untouched models."""
    merged_raw: dict[str, dict[str, Any]] = {}
    reused_count = 0
    for aid, prev_rep in existing_archs.items():
        if isinstance(prev_rep, dict):
            merged_raw[aid] = dict(prev_rep)
            if aid not in new_archs:
                reused_count += 1
    for aid, new_rep in new_archs.items():
        prev_rep = merged_raw.get(aid)
        if isinstance(prev_rep, dict) and isinstance(prev_rep.get("precisions"), dict) and isinstance(new_rep.get("precisions"), dict):
            comb_prec = dict(prev_rep["precisions"])
            comb_prec.update(new_rep["precisions"])
            primary_prec = "fp32" if "fp32" in comb_prec else next(iter(comb_prec))
            primary_rep = comb_prec[primary_prec]
            merged_raw[aid] = {
                **new_rep,
                "precisions": comb_prec,
                "probe": primary_rep.get("probe"),
                "calibratedMatrix": primary_rep.get("calibratedMatrix"),
                "winner": primary_rep.get("winner"),
                "results": primary_rep.get("results"),
            }
        else:
            merged_raw[aid] = dict(new_rep)

    ordered: dict[str, dict[str, Any]] = {}
    for aid in DEFAULT_ARCH_IDS:
        if aid in merged_raw:
            ordered[aid] = merged_raw[aid]
    for aid, rep in merged_raw.items():
        if aid not in ordered:
            ordered[aid] = rep
    return ordered, reused_count


def write_reports(
    gpu: dict[str, Any],
    args: argparse.Namespace,
    precisions: list[str],
    arch_reports: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    FARM_STATE.mkdir(parents=True, exist_ok=True)
    reused_count = 0
    if not bool(getattr(args, "fresh_report", False)):
        existing_archs = _load_existing_report_archs(str(gpu.get("name") or ""))
        if existing_archs:
            arch_reports, reused_count = _merge_arch_reports(existing_archs, arch_reports)
            if reused_count > 0:
                print(
                    f"[기존 데이터 병합] 미실행 모델 {reused_count}종의 기존 벤치마크 리포트를 유지했습니다.",
                    flush=True,
                )

    all_results: list[dict[str, Any]] = []
    for _aid, _lbl, _prec, p_rep in _iter_arch_precision_reports(arch_reports):
        all_results.extend(p_rep.get("results") or [])

    primary_winner = None
    if "mlp_82" in arch_reports and arch_reports["mlp_82"].get("winner"):
        primary_winner = arch_reports["mlp_82"]["winner"]
    else:
        for _aid, _lbl, _prec, p_rep in _iter_arch_precision_reports(arch_reports):
            if p_rep.get("winner"):
                primary_winner = p_rep["winner"]
                break

    payload = {
        "version": 3,
        "generatedAt": now_str(),
        "gpu": gpu,
        "track": args.map,
        "rollout": args.rollout,
        "rounds": args.rounds,
        "precisions": list(precisions),
        "bf16": ("bf16" in precisions and "fp32" not in precisions),
        "maxVramPct": float(args.max_vram_pct),
        "vramHeadroomScale": float(getattr(args, "vram_headroom_scale", 1.0)),
        "winner": primary_winner,
        "archs": arch_reports,
        "results": all_results,
    }
    REPORT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    prec_label = " / ".join(p.upper() for p in precisions)
    md = [
        "# KartSim GPU 매트릭스 벤치마크 리포트 (모델·정밀도별 VRAM 상한 보정)",
        "",
        f"- **생성 시각**: {payload['generatedAt']}",
        f"- **GPU**: {gpu['name']} ({gpu['totalGib']} GiB / {gpu['totalMib']} MiB)",
        f"- **기준 설정**: `--map {args.map} --rollout {args.rollout} --rounds {args.rounds}` · 정밀도 **{prec_label}** · VRAM 상한 **{args.max_vram_pct:.1f}%**",
        "",
        "## 모델·정밀도별 선 측정 VRAM 최대치 & 최적 조합 요약",
        "",
        "| 모델 | 정밀도 | 설명 | 선 측정 최대 envs | 선 측정 최대 mb | 보정 상한 envs | 최적 envs | 최적 minibatch | graph-steps | 안정 FPS | 피크 VRAM |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arch_id, label, prec, p_rep in _iter_arch_precision_reports(arch_reports):
        probe = p_rep.get("probe") or {}
        cal = p_rep.get("calibratedMatrix") or {}
        win = p_rep.get("winner")
        max_e = probe.get("maxVramEnvs") or "-"
        max_mb = probe.get("maxVramMinibatch") or "-"
        cal_e = cal.get("calibratedMaxEnvs") or (max(cal["envs"]) if cal.get("envs") else "-")
        if win:
            vram_s = f"{win['peakVramMib']} MiB ({win['peakVramPct']:.1f}%)" if win.get("peakVramMib") else "-"
            md.append(
                f"| `{arch_id}` | **{prec.upper()}** | {label} | {max_e} | {max_mb} | {cal_e} | "
                f"**{win['envs']}** | **{win['minibatch']}** | {win['graph_steps']} | **{win['steadyFps']:.1f}** | {vram_s} |"
            )
        else:
            md.append(f"| `{arch_id}` | **{prec.upper()}** | {label} | {max_e} | {max_mb} | {cal_e} | - | - | - | - | - |")

    for arch_id, label, prec, p_rep in _iter_arch_precision_reports(arch_reports):
        evaluated = p_rep.get("results") or []
        md += [
            "",
            f"## `{arch_id}` ({prec.upper()}) — {label}",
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
    return arch_reports


def _build_profile_entry(
    gpu: dict[str, Any],
    winner: dict[str, Any],
    track: str,
    *,
    probe: dict[str, Any] | None = None,
    calibrated_max_envs: int | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "gpu": gpu["name"],
        "totalVramMib": int(gpu.get("totalMib") or 0),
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
    if isinstance(probe, dict) and probe.get("maxVramEnvs"):
        entry["maxVramEnvs"] = int(probe["maxVramEnvs"])
    if isinstance(probe, dict) and probe.get("maxVramMinibatch"):
        entry["maxVramMinibatch"] = int(probe["maxVramMinibatch"])
    if calibrated_max_envs:
        entry["calibratedMaxEnvs"] = int(calibrated_max_envs)
    return entry


def save_gpu_profile(
    gpu: dict[str, Any],
    winner: dict[str, Any],
    track: str,
    *,
    arch: str = "mlp_82",
    bf16: bool = False,
    probe: dict[str, Any] | None = None,
    calibrated_max_envs: int | None = None,
) -> dict[str, Any]:
    """Save a benchmarked profile for `(gpu, arch, precision)` while keeping legacy top-level fields compatible."""
    FARM_STATE.mkdir(parents=True, exist_ok=True)
    store: dict[str, Any] = {"version": 2, "profiles": {}}
    if GPU_PROFILE_PATH.is_file():
        try:
            existing = json.loads(GPU_PROFILE_PATH.read_text("utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("profiles"), dict):
                store = existing
        except (OSError, ValueError):
            pass

    arch_id = resolve_arch_id(arch)
    entry = _build_profile_entry(
        gpu, winner, track, probe=probe, calibrated_max_envs=calibrated_max_envs
    )
    store["version"] = 2
    store["activeGpu"] = gpu["name"]
    profiles = store.setdefault("profiles", {})
    gpu_entry = profiles.get(gpu["name"])
    if not isinstance(gpu_entry, dict):
        gpu_entry = {}

    archs_map = gpu_entry.get("archs")
    if not isinstance(archs_map, dict):
        archs_map = {}

    prev_arch = archs_map.get(arch_id)
    if not isinstance(prev_arch, dict):
        prev_arch = {}

    if bf16:
        updated_arch = dict(prev_arch)
        updated_arch["bf16"] = entry
        if "envs" not in updated_arch:
            updated_arch.update({k: v for k, v in entry.items() if k != "bf16"})
        archs_map[arch_id] = updated_arch
        if arch_id == "mlp_82" or "envs" not in gpu_entry:
            if "envs" not in gpu_entry:
                gpu_entry.update(entry)
            gpu_entry["bf16"] = entry
    else:
        updated_arch = dict(entry)
        if isinstance(prev_arch.get("bf16"), dict):
            updated_arch["bf16"] = prev_arch["bf16"]
        archs_map[arch_id] = updated_arch
        if arch_id == "mlp_82" or "envs" not in gpu_entry:
            prev_bf16 = gpu_entry.get("bf16")
            gpu_entry.update(entry)
            if isinstance(prev_bf16, dict):
                gpu_entry["bf16"] = prev_bf16

    gpu_entry["gpu"] = gpu["name"]
    gpu_entry["totalVramMib"] = int(gpu.get("totalMib") or gpu_entry.get("totalVramMib") or 0)
    gpu_entry["archs"] = archs_map
    profiles[gpu["name"]] = gpu_entry

    tmp = GPU_PROFILE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, GPU_PROFILE_PATH)
    return entry


def choose_result_to_apply(
    evaluated: list[dict[str, Any]],
    *,
    select_rank: int | None = None,
    auto_apply: bool = False,
    arch_label: str = "",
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
    prefix = f"[{arch_label}] " if arch_label else ""
    print(f"\n{prefix}적용할 벤치마크 결과의 순위 번호를 선택하세요 (1~{max_rank}, Enter=1위, 0=건너뛰기).")
    while True:
        try:
            raw = input(f"{prefix}순위 번호 입력 [1~{max_rank} / Enter=1 / 0=건너뛰기]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n입력이 취소되어 프로파일을 적용하지 않았습니다.")
            return None
        if raw == "":
            return eligible[0]
        if raw in ("0", "q", "quit", "n", "no", "cancel"):
            print(f"{prefix}프로파일 적용을 건너뛰었습니다.")
            return None
        if raw.startswith("#"):
            raw = raw[1:].strip()
        try:
            num = int(raw)
        except ValueError:
            print(f"숫자로 입력해 주세요 (1~{max_rank}, 또는 0=건너뛰기).")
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
    track = str(report.get("track") or "village_R01")
    precisions = report.get("precisions") or (["bf16"] if report.get("bf16") else ["fp32"])
    arch_reports = report.get("archs")

    print(f"=== 저장된 벤치마크 결과 선택 ({report.get('generatedAt', '')}) ===")
    print(f"GPU: {gpu.get('name', 'Unknown GPU')} ({gpu.get('totalGib', 0)} GiB) | 트랙: {track} | 정밀도: {'/'.join(p.upper() for p in precisions)}")

    if isinstance(arch_reports, dict) and arch_reports:
        print(format_arch_summary_table(arch_reports))
        applied = 0
        for arch_id, label, prec, p_rep in _iter_arch_precision_reports(arch_reports):
            evaluated = p_rep.get("results") or []
            if not any(r.get("eligible") for r in evaluated):
                continue
            tag = f"{arch_id}/{prec.upper()}"
            print(f"\n--- {tag} ({label}) ---")
            print(format_table(evaluated))
            try:
                chosen = choose_result_to_apply(
                    evaluated, select_rank=select_rank, auto_apply=auto_apply, arch_label=tag
                )
            except ValueError as exc:
                print(f"오류: {exc}", file=sys.stderr)
                return 2
            if chosen:
                cal = p_rep.get("calibratedMatrix") or {}
                saved = save_gpu_profile(
                    gpu,
                    chosen,
                    track,
                    arch=arch_id,
                    bf16=(prec == "bf16"),
                    probe=p_rep.get("probe"),
                    calibrated_max_envs=cal.get("calibratedMaxEnvs"),
                )
                applied += 1
                print(
                    f"[적용 완료] {tag} #{chosen['rank']} -> envs={saved['envs']}, "
                    f"minibatch={saved['minibatch']}, graph-steps={saved['graph_steps']}"
                )
        if applied:
            print(f"\n총 {applied}개 모델·정밀도 프로파일이 {GPU_PROFILE_PATH} 에 저장되었습니다.")
            print("허브(start.bat)를 재시작하거나 새 작업을 시작하면 모델·정밀도별 설정이 자동 적용됩니다.")
        return 0

    evaluated = report.get("results") or []
    print(format_table(evaluated))
    try:
        chosen = choose_result_to_apply(evaluated, select_rank=select_rank, auto_apply=auto_apply)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    if not chosen:
        return 0
    saved = save_gpu_profile(
        gpu,
        chosen,
        track,
        arch=str(chosen.get("arch") or "mlp_82"),
        bf16=bool(chosen.get("bf16") or report.get("bf16")),
    )
    print(
        f"\n[적용 완료] #{chosen['rank']} 조합이 {GPU_PROFILE_PATH} 에 저장되었습니다 "
        f"(GPU: {saved['gpu']}, envs={saved['envs']}, rollout={saved['rollout']}, "
        f"minibatch={saved['minibatch']}, graph-steps={saved['graph_steps']})."
    )
    print("허브(start.bat)를 재시작하거나 새 작업을 시작하면 선택한 설정이 자동 적용됩니다.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="KartSim 모델·정밀도별(FP32/BF16 · 9종 전체 백본) VRAM 선 측정 및 GPU 매트릭스 벤치마크 도구"
    )
    ap.add_argument(
        "--archs",
        default="",
        help=(
            "벤치마크할 모델 목록(번호 1~9, 범위 5-7, 쉼표 구분 또는 all; 미지정+대화형 실행 시 1~9 선택 메뉴 표시. "
            "1:foundation_xl, 2:foundation_base, 3:pro_137_xl, 4:pro_137, 5:pro_137_gru_lite, "
            "6:resmlp_82_twin, 7:resmlp_82_silu, 8:mlp_82_wide, 9:mlp_82)"
        ),
    )
    ap.add_argument(
        "--fresh-report",
        action="store_true",
        help="기존 gpu-benchmark-report.json을 병합하지 않고 이번 실행 결과만으로 새로 덮어쓰기",
    )
    ap.add_argument(
        "--precisions",
        default="",
        help="측정할 정밀도 목록(쉼표 구분: fp32, bf16, all; 기본: fp32,bf16 모두 측정)",
    )
    ap.add_argument("--map", default="village_R01", help="벤치마크 기준 트랙 ID (기본: village_R01)")
    ap.add_argument("--rollout", type=int, default=256, help="고정 rollout 스텝 수 (기본: 256)")
    ap.add_argument("--bf16", action="store_true", help="--precisions 미지정 시 BF16만 단독 측정 (호환 옵션)")
    ap.add_argument("--envs-list", default="", help="테스트할 --envs 쉼표 구분 목록 (선 측정 활성화 시 측정 상한으로 자동 보정)")
    ap.add_argument("--minibatch-list", default="", help="테스트할 --minibatch 쉼표 구분 목록 (선 측정 활성화 시 측정 상한으로 자동 보정)")
    ap.add_argument("--graph-steps-list", default="", help="테스트할 --graph-steps 쉼표 구분 목록 (비우면 아키텍처별 자동 선택)")
    ap.add_argument("--rounds", type=int, default=6, help="본 매트릭스 조합당 PPO 라운드 수 (1라운드는 워밍업 제외, 기본: 6)")
    ap.add_argument("--timeout", type=float, default=0.0, help="본 측정 조합당 최대 제한 시간(초, 0=기본 300s)")
    ap.add_argument(
        "--max-vram-pct",
        type=float,
        default=DEFAULT_MAX_VRAM_PCT,
        help="안전 VRAM 상한 백분율 (실학습 시 15~20%% 추가 VRAM 여유 확보, 기본: 80.0)",
    )
    ap.add_argument(
        "--early-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="본 측정(고부하->저부하 역순)에서 하위 envs 최고 FPS가 상위 대비 하락 시 더 낮은 envs 자동 건너뛰기 (기본: 켜짐)",
    )
    ap.add_argument(
        "--early-stop-ratio",
        type=float,
        default=0.97,
        help="조기 중단 기준 비율 (하위 envs 최고 FPS < 전체 최고 FPS * 비율이면 중단, 기본: 0.97)",
    )
    ap.add_argument(
        "--vram-probe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="본 매트릭스 전에 모델·정밀도별 VRAM 최대 수용치를 선 측정하고 상한을 자동 보정 (기본: 켜짐)",
    )
    ap.add_argument("--probe-rounds", type=int, default=2, help="선 측정(VRAM 상한 탐색) 트라이얼당 라운드 수 (기본: 2)")
    ap.add_argument("--probe-timeout", type=float, default=0.0, help="선 측정 트라이얼당 제한 시간(초, 0=기본 300s)")
    ap.add_argument(
        "--vram-headroom-scale",
        type=float,
        default=1.0,
        help="선 측정 최대 envs에 적용할 상한 보정 계수 (0.5~1.0, 기본: 1.0)",
    )
    ap.add_argument("--max-probe-envs", type=int, default=0, help="선 측정 탐색 최대 envs 하드 상한 (0=아키텍처 기본값)")
    ap.add_argument(
        "--prune-oom",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="특정 envs에서 OOM 발생 시 그 이상 envs 조합 자동 건너뛰기 (기본: 켜짐)",
    )
    ap.add_argument("--apply", action="store_true", help="벤치마크 완료 후 선택한 조합을 webclone/farm/state/gpu-profile.json에 적용")
    ap.add_argument("--auto-apply", action="store_true", help="대화형 선택 없이 모델·정밀도별 1위 조합을 즉시 자동 적용")
    ap.add_argument("--select-rank", type=int, default=None, help="대화형 입력 대신 지정한 순위 번호(예: 1, 2, 3 / 0=미적용)를 바로 적용")
    ap.add_argument("--select-from-report", action="store_true", help="벤치마크를 다시 돌리지 않고 마지막 리포트에서 순위를 골라 적용")
    ap.add_argument("--dry-run", action="store_true", help="실제 실행 없이 모델·정밀도별 선 측정 계획 및 예상 매트릭스 출력")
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

    try:
        precisions = parse_precision_list(args.precisions, bf16_flag=bool(args.bf16))
        if str(args.archs or "").strip():
            arch_ids = parse_arch_list(args.archs)
        elif (not args.dry_run) and sys.stdin.isatty():
            chosen_archs = prompt_arch_selection(gpu)
            if chosen_archs is None:
                print("벤치마크를 취소했습니다.")
                return 0
            arch_ids = chosen_archs
        else:
            arch_ids = list(DEFAULT_ARCH_IDS)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2

    user_envs = parse_int_list(args.envs_list) if args.envs_list else None
    user_mb = parse_int_list(args.minibatch_list) if args.minibatch_list else None
    user_gs = parse_int_list(args.graph_steps_list) if args.graph_steps_list else None
    total_gib = float(gpu["totalGib"] or 24.0)
    prec_label = ", ".join(p.upper() for p in precisions)

    print(f"=== KartSim GPU 매트릭스 벤치마크 (rollout={args.rollout}, 정밀도={prec_label}) ===")
    print(f"GPU: {gpu['name']} ({gpu['totalGib']} GiB / {gpu['totalMib']} MiB)")
    print(f"트랙: {args.map} | 본 측정 라운드: {args.rounds} | VRAM 선 측정: {'ON' if args.vram_probe else 'OFF'} (상한 {args.max_vram_pct:.1f}%)")
    print(f"대상 모델 ({len(arch_ids)}종 × {len(precisions)}정밀도 = {len(arch_ids) * len(precisions)}세트): {', '.join(arch_ids)}")

    if args.dry_run:
        for arch_id in arch_ids:
            meta = get_arch_meta(arch_id)
            seed = seed_envs_for_arch(arch_id, total_gib)
            hard_cap = min(meta["probe_hard_max_envs"], args.max_probe_envs) if args.max_probe_envs > 0 else meta["probe_hard_max_envs"]
            def_e, def_mb, def_gs = default_matrix_for_vram(total_gib, args.rollout, arch_id=arch_id)
            envs_preview = user_envs or def_e
            mb_preview = user_mb or def_mb
            gs_preview = user_gs or def_gs
            p_to, t_to = resolve_timeouts_for_arch(
                arch_id, timeout_override=float(args.timeout), probe_timeout_override=float(args.probe_timeout)
            )
            print(f"\n[{arch_id}] {meta['label']} | 정밀도: {prec_label} | 제한시간: 선측정 {p_to:.0f}s / 본측정 {t_to:.0f}s")
            for prec in precisions:
                cands = build_candidates(
                    args.rollout, envs_preview, mb_preview, gs_preview, arch=arch_id, bf16=(prec == "bf16")
                )
                if args.vram_probe:
                    print(
                        f"  ({prec.upper()}) 1단계 선 측정: 시작 envs={seed}, 최대 탐색={hard_cap}, "
                        f"probe-rounds={args.probe_rounds}, VRAM 상한={args.max_vram_pct:.1f}%, "
                        f"상한 보정 계수={args.vram_headroom_scale:.2f} | 예시 매트릭스 {len(cands)}개"
                    )
                else:
                    print(
                        f"  ({prec.upper()}) 예시 매트릭스 ({len(cands)}개): "
                        f"envs={envs_preview} | minibatch={mb_preview} | graph-steps={gs_preview}"
                    )
        return 0

    arch_reports: dict[str, dict[str, Any]] = {}
    total_sets = len(arch_ids) * len(precisions)
    set_num = 0

    with tempfile.TemporaryDirectory(prefix="kart_gpu_bench_") as td:
        tmp_root = Path(td)
        for arch_id in arch_ids:
            meta = get_arch_meta(arch_id)
            arch_probe_timeout_s, arch_trial_timeout_s = resolve_timeouts_for_arch(
                arch_id, timeout_override=float(args.timeout), probe_timeout_override=float(args.probe_timeout)
            )
            prec_reports: dict[str, dict[str, Any]] = {}

            for prec in precisions:
                set_num += 1
                use_bf16 = (prec == "bf16")
                tag = f"{arch_id}/{prec.upper()}"
                print(
                    f"\n================ [{set_num}/{total_sets}] {tag} — {meta['label']} ================",
                    flush=True,
                )

                probe_info: dict[str, Any] = {
                    "arch": arch_id,
                    "precision": prec,
                    "bf16": use_bf16,
                    "enabled": bool(args.vram_probe),
                    "ok": False,
                }
                if args.vram_probe:
                    probe_info = probe_vram_ceiling(
                        arch_id=arch_id,
                        python_exe=sys.executable,
                        track=args.map,
                        rollout=args.rollout,
                        bf16=use_bf16,
                        gpu=gpu,
                        probe_rounds=max(1, int(args.probe_rounds)),
                        probe_timeout_s=arch_probe_timeout_s,
                        vram_limit_pct=float(args.max_vram_pct),
                        tmp_root=tmp_root,
                        max_probe_envs=int(args.max_probe_envs) if args.max_probe_envs > 0 else None,
                        trial_rounds=max(1, int(args.rounds)),
                        trial_timeout_s=arch_trial_timeout_s,
                    )
                    if not probe_info.get("ok"):
                        print(
                            f"  [경고] {tag} 선 측정에서 VRAM 수용 가능한 최소 envs를 찾지 못해 이 세트를 건너뜁니다.",
                            file=sys.stderr,
                            flush=True,
                        )
                        prec_reports[prec] = {
                            "arch": arch_id,
                            "precision": prec,
                            "bf16": use_bf16,
                            "probe": probe_info,
                            "calibratedMatrix": {"envs": [], "minibatch": [], "graph_steps": [], "calibratedMaxEnvs": 0},
                            "winner": None,
                            "results": [],
                        }
                        continue

                    envs_list, mb_list, gs_list, calibrated_max_envs = calibrate_matrix_from_ceiling(
                        arch_id=arch_id,
                        rollout=args.rollout,
                        total_gib=total_gib,
                        max_vram_envs=int(probe_info["maxVramEnvs"]),
                        max_vram_minibatch=int(probe_info["maxVramMinibatch"]),
                        headroom_scale=float(args.vram_headroom_scale),
                        user_envs_list=user_envs,
                        user_mb_list=user_mb,
                        user_gs_list=user_gs,
                    )
                    print(
                        f"  [상한 보정 완료] {tag}: 선 측정 최대 envs={probe_info['maxVramEnvs']} "
                        f"(minibatch={probe_info['maxVramMinibatch']}, VRAM={probe_info['peakVramMib']} MiB / {probe_info['peakVramPct']:.1f}%) "
                        f"-> 보정 상한 envs={calibrated_max_envs}",
                        flush=True,
                    )
                else:
                    def_e, def_mb, def_gs = default_matrix_for_vram(total_gib, args.rollout, arch_id=arch_id)
                    envs_list = user_envs or def_e
                    mb_list = user_mb or def_mb
                    gs_list = user_gs or def_gs
                    calibrated_max_envs = max(envs_list) if envs_list else 0

                candidates = build_candidates(
                    args.rollout, envs_list, mb_list, gs_list, arch=arch_id, bf16=use_bf16
                )
                print(
                    f"  [2단계 본 측정] {tag} 조합 {len(candidates)}개 | "
                    f"envs={envs_list} | minibatch={mb_list} | graph-steps={gs_list}",
                    flush=True,
                )

                results: list[dict[str, Any]] = []
                oom_pairs: set[tuple[int, int]] = set()
                timeout_envs: set[int] = set()
                consecutive_errors = 0
                printed_detail_errors: set[str] = set()
                abort_pct = float(args.max_vram_pct) if float(args.max_vram_pct) > 0 else 0.0
                best_overall_fps = 0.0
                current_tier_envs: int | None = None
                current_tier_best_fps = 0.0
                early_stop_triggered = False
                early_stop_msg = ""

                for idx, cand in enumerate(candidates, 1):
                    cand_envs = int(cand["envs"])
                    cand_mb = int(cand["minibatch"])
                    if current_tier_envs is not None and cand_envs < current_tier_envs:
                        if (
                            args.early_stop
                            and best_overall_fps > 0.0
                            and current_tier_best_fps < best_overall_fps * float(args.early_stop_ratio)
                        ):
                            early_stop_triggered = True
                            early_stop_msg = (
                                f"envs={current_tier_envs} 최고 FPS({current_tier_best_fps:.1f}) < "
                                f"상위 최고 FPS({best_overall_fps:.1f})×{float(args.early_stop_ratio):.2f}로 "
                                f"하위 envs 자동 건너뜀"
                            )
                            print(f"  [조기 중단] {tag}: {early_stop_msg}", flush=True)
                        if current_tier_best_fps > best_overall_fps:
                            best_overall_fps = current_tier_best_fps
                        current_tier_envs = cand_envs
                        current_tier_best_fps = 0.0
                    elif current_tier_envs is None:
                        current_tier_envs = cand_envs

                    if early_stop_triggered:
                        results.append({
                            **cand,
                            "status": "skipped_early_stop",
                            "error": early_stop_msg,
                            "roundsCompleted": 0,
                            "steadyFps": 0.0,
                            "warmupFps": 0.0,
                            "fpsCv": 0.0,
                            "peakVramMib": 0,
                            "peakVramPct": 0.0,
                            "wallSec": 0.0,
                        })
                        continue

                    if args.prune_oom and (cand_envs, cand_mb) in oom_pairs:
                        results.append({
                            **cand,
                            "status": "skipped_oom",
                            "error": f"envs={cand_envs}, mb={cand_mb} OOM/VRAM 초과로 자동 건너뜀",
                            "roundsCompleted": 0,
                            "steadyFps": 0.0,
                            "warmupFps": 0.0,
                            "fpsCv": 0.0,
                            "peakVramMib": 0,
                            "peakVramPct": 0.0,
                            "wallSec": 0.0,
                        })
                        continue

                    if cand_envs in timeout_envs:
                        results.append({
                            **cand,
                            "status": "skipped_timeout",
                            "error": f"envs={cand_envs} 시간 초과({arch_trial_timeout_s:.0f}s)로 동일 envs 조합 자동 건너뜀",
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
                        f"  [{tag} {idx}/{len(candidates)}] 측정 중: envs={cand_envs} minibatch={cand_mb} "
                        f"graph-steps={cand['graph_steps']} ...",
                        flush=True,
                    )
                    res = run_single_trial(
                        sys.executable,
                        args.map,
                        cand,
                        args.rounds,
                        arch_trial_timeout_s,
                        gpu["totalMib"],
                        tmp_root,
                        set_num * 1000 + idx,
                        vram_abort_pct=abort_pct,
                    )
                    results.append(res)
                    if res["status"] == "ok":
                        consecutive_errors = 0
                        vram_ok = float(res.get("peakVramPct") or 0.0) <= float(args.max_vram_pct)
                        if vram_ok and float(res["steadyFps"]) > current_tier_best_fps:
                            current_tier_best_fps = float(res["steadyFps"])
                        vram_tag = "" if vram_ok else f" [VRAM>{args.max_vram_pct:.0f}% 탈락]"
                        print(
                            f"    -> 안정 FPS={res['steadyFps']:.1f} | 피크 VRAM={res['peakVramMib']} MiB ({res['peakVramPct']:.1f}%) "
                            f"| 소요={res['wallSec']:.1f}s{vram_tag}",
                            flush=True,
                        )
                    else:
                        print(f"    -> 실패 ({res['status']}): {res['error']}", flush=True)
                        if res["status"] in ("oom", "vram_exceeded"):
                            consecutive_errors = 0
                            oom_pairs.add((cand_envs, cand_mb))
                        elif res["status"] == "timeout":
                            consecutive_errors = 0
                            timeout_envs.add(cand_envs)
                            print(
                                f"    -> envs={cand_envs} 본측정 시간 초과로 동일 envs 남은 조합을 건너뛰고 하위 envs로 내려갑니다.",
                                flush=True,
                            )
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
                                    f"\n[중단] {tag} 연속 3회 일반 오류로 나머지 조합을 중단합니다.",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break

                evaluated = evaluate_results(results, max_vram_pct=args.max_vram_pct)
                winner = evaluated[0] if evaluated and evaluated[0]["eligible"] else None
                prec_reports[prec] = {
                    "arch": arch_id,
                    "precision": prec,
                    "bf16": use_bf16,
                    "probe": probe_info,
                    "calibratedMatrix": {
                        "envs": envs_list,
                        "minibatch": mb_list,
                        "graph_steps": gs_list,
                        "calibratedMaxEnvs": calibrated_max_envs,
                    },
                    "winner": winner,
                    "results": evaluated,
                }
                print(f"\n  [{tag} 순위]")
                print(format_table(evaluated))

            primary_prec = "fp32" if "fp32" in prec_reports else next(iter(prec_reports))
            primary_rep = prec_reports[primary_prec]
            arch_reports[arch_id] = {
                "arch": arch_id,
                "label": meta["label"],
                "precisions": prec_reports,
                "probe": primary_rep["probe"],
                "calibratedMatrix": primary_rep["calibratedMatrix"],
                "winner": primary_rep["winner"],
                "results": primary_rep["results"],
            }

    merged_reports = write_reports(gpu, args, precisions, arch_reports)

    print("\n================ 모델·정밀도별 GPU 벤치마크 최종 요약 ================")
    print(format_arch_summary_table(merged_reports))
    print(f"\n리포트 저장 완료: {REPORT_MD_PATH}")

    has_any_winner = any(
        p_rep.get("winner") for _aid, _lbl, _prec, p_rep in _iter_arch_precision_reports(arch_reports)
    )
    if not has_any_winner:
        print("경고: 적용 가능한 유효 조합이 없습니다. VRAM 상한이나 조합 범위를 낮춰 다시 시도하세요.", file=sys.stderr)
        return 3

    if args.apply or args.auto_apply or args.select_rank is not None:
        applied_count = 0
        for arch_id, _label, prec, p_rep in _iter_arch_precision_reports(arch_reports):
            evaluated = p_rep.get("results") or []
            if not any(r.get("eligible") for r in evaluated):
                continue
            tag = f"{arch_id}/{prec.upper()}"
            try:
                chosen = choose_result_to_apply(
                    evaluated,
                    select_rank=args.select_rank,
                    auto_apply=args.auto_apply,
                    arch_label=tag,
                )
            except ValueError as exc:
                print(f"오류 ({tag}): {exc}", file=sys.stderr)
                return 2
            if chosen:
                cal = p_rep.get("calibratedMatrix") or {}
                saved = save_gpu_profile(
                    gpu,
                    chosen,
                    args.map,
                    arch=arch_id,
                    bf16=(prec == "bf16"),
                    probe=p_rep.get("probe"),
                    calibrated_max_envs=cal.get("calibratedMaxEnvs"),
                )
                applied_count += 1
                print(
                    f"[적용 완료] {tag} #{chosen['rank']} -> envs={saved['envs']}, "
                    f"rollout={saved['rollout']}, minibatch={saved['minibatch']}, graph-steps={saved['graph_steps']}"
                )
        if applied_count:
            print(f"\n총 {applied_count}개 모델·정밀도 프로파일이 {GPU_PROFILE_PATH} 에 저장되었습니다.")
            print("허브(start.bat)를 재시작하거나 새 작업을 시작하면 모델·정밀도별 설정이 자동 적용됩니다.")
    else:
        print("원하는 순위를 적용하려면 --apply 또는 --select-from-report 옵션을 사용해 주세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
