#!/usr/bin/env python3
"""Unified Multi-Backbone / Base-Model / LoRA PPO Trainer for KartSim.

Supports all three training modes across any backbone registered in `model_registry.py`:
  1. `single` — Single track + kart + garage build + flying pet (any backbone: mlp_82, mlp_82_wide, pro_137, pro_137_xl)
  2. `base`   — Multi-track / multi-kart / multi-build / multi-pet Cohort pretraining with active slot rotation
  3. `lora`   — Low-Rank Adaptation from any Base Model, saving BOTH lightweight `*_lora.pt` adapters and
                merged full checkpoints (`best.pt` / `last.pt`) under `models/<base>/loras/<lora>/`.

Runs seamlessly on both NVIDIA Warp GPU (`--env-backend warp`) and Node V8 (`--env-backend node`),
while always evaluating on authoritative Node V8 (`env-server.mjs`) for official `.ksv` and standard fingering JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for _cand in (HERE, HERE.parent):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import cohort_builder
import fingering
import flying_pet
import kart_build
import lora as lora_mod
import critic_viz
import model_registry
import model_store
import race_options
import shortcut_start
import virtual_walls
import warp_backend
from action_space import HEADS, checkpoint_heads, encode_actions
from foundation_model import (
    FOUNDATION_VEH_DIM,
    FOUNDATION_WINDOW,
    OBS_SCHEMA_BRIDGE,
    OBS_SCHEMA_NATIVE,
    SingleFrameHistoryBuffer,
    extract_veh_phys_84,
)
from pro_model import DEFAULT_WINDOW, HistoryWindowBuffer, verify_fingering_cooldown


def _resolve_cohort_file(raw_path: str) -> Path:
    import train as base
    path = Path(raw_path)
    if path.is_file():
        return path
    candidates = [
        HERE / raw_path,
        base.CLIENT / raw_path,
        HERE.parent / "farm" / "pack" / raw_path,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"학습 매트릭스 파일을 찾을 수 없습니다: {raw_path}")


def _resolve_base_checkpoint(base_model: str, init_arg: str, models_dir: str = "") -> tuple[Path, str]:
    """Return `(checkpoint_path, canonical_base_name)` for LoRA or init loading."""
    import train as base
    candidates: list[tuple[Path, str]] = []
    if init_arg:
        p = Path(init_arg)
        base_name = model_store._normalize_base_name(base_model or init_arg) or "base"
        if p.is_file():
            return p, base_name
        for root in (HERE, base.CLIENT, HERE.parent / "farm" / "pack"):
            cand = root / init_arg
            if cand.is_file():
                return cand, base_name
    if base_model:
        base_name = model_store._normalize_base_name(base_model)
        if base_name:
            for which in ("best.pt", "last.pt"):
                cand = model_store.weight_path(base_name, which, models_dir=models_dir or None)
                if cand.is_file():
                    return cand, base_name
            pack_cand = HERE.parent / "farm" / "pack" / f"base-{base_name}.pt"
            if pack_cand.is_file():
                return pack_cand, base_name
        raw_p = Path(base_model)
        if raw_p.is_file():
            return raw_p, model_store._normalize_base_name(str(raw_p)) or "base"
    raise FileNotFoundError(f"베이스 모델 가중치 파일을 찾을 수 없습니다 (base_model={base_model!r}, init={init_arg!r})")


class _TeeStream:
    """Mirror stdout/stderr into `<model_dir>/output/log.txt` for standalone CLI runs."""

    def __init__(self, primary, log_handle):
        self._primary = primary
        self._log = log_handle

    def write(self, text: str):
        written = self._primary.write(text)
        try:
            self._log.write(text)
            self._log.flush()
        except OSError:
            pass
        return written

    def flush(self) -> None:
        self._primary.flush()
        try:
            self._log.flush()
        except OSError:
            pass

    def isatty(self) -> bool:
        return bool(getattr(self._primary, "isatty", lambda: False)())

    def __getattr__(self, attr: str):
        return getattr(self._primary, attr)


def _split_csv(raw: str | list | tuple | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        items = raw
    else:
        items = [raw]
    out: list[str] = []
    for item in items:
        for part in str(item).split(","):
            text = part.strip()
            if text:
                out.append(text)
    return out


def _load_cli_catalogs(client_dir: Path) -> tuple[dict[str, dict], dict[int, dict]]:
    """Load trainable tracks & valid karts without importing panel.py (safe for standalone CLI & workers)."""
    import newmap

    trainable = {row["track"]: row for row in newmap.maps() if row.get("trainable")}
    shop_names: dict[int, dict] = {}
    shop_path = HERE.parent / "api" / "api_shop_catalog.json"
    if shop_path.is_file():
        try:
            for item in json.loads(shop_path.read_text("utf-8")).get("items", []):
                if item.get("kind") == "kart" and isinstance(item.get("itemId"), int):
                    shop_names[int(item["itemId"])] = item
        except (OSError, ValueError):
            pass

    valid_karts: dict[int, dict] = {
        0: {"id": 0, "name": "연습용 카트 V1", "grade": 8, "type": 2},
    }
    profiles_path = client_dir / "kart-profiles.json"
    if profiles_path.is_file():
        try:
            profiles = json.loads(profiles_path.read_text("utf-8")).get("profiles") or {}
            for raw_id, prof in profiles.items():
                try:
                    kid = int(raw_id)
                except ValueError:
                    continue
                shop = shop_names.get(kid, {})
                valid_karts[kid] = {
                    "id": kid,
                    "name": str(shop.get("name") or (prof.get("name") if isinstance(prof, dict) else "") or f"카트 {kid}"),
                    "grade": shop.get("engineGrade") if shop.get("engineGrade") is not None else (
                        prof.get("engineGrade") if isinstance(prof, dict) else None
                    ),
                    "type": shop.get("kartType") if shop.get("kartType") is not None else 2,
                }
        except (OSError, ValueError):
            pass
    for kid, shop in shop_names.items():
        if kid not in valid_karts:
            valid_karts[kid] = {
                "id": kid,
                "name": str(shop.get("name") or f"카트 {kid}"),
                "grade": shop.get("engineGrade"),
                "type": shop.get("kartType") if shop.get("kartType") is not None else 2,
            }
    return trainable, valid_karts


def resolve_build_or_preset(raw_build: str, kart_id: int, client_dir: Path, kart_row: dict | None = None) -> str:
    """Resolve either a build preset name (`full_max`, `cube_speed`, `stock`) or a raw `kart_build` code."""
    text = str(raw_build or "").strip()
    if not text or text == "stock":
        return ""
    if text in cohort_builder.BUILD_PRESET_IDS:
        able = kart_build.kart_capability(
            client_dir,
            int(kart_id),
            (kart_row or {}).get("grade"),
            (kart_row or {}).get("name", ""),
        )
        code = cohort_builder.preset_build_for_kart(text, int(kart_id), able)
        return code or ""
    if kart_build.catalog(client_dir):
        able = kart_build.kart_capability(
            client_dir,
            int(kart_id),
            (kart_row or {}).get("grade"),
            (kart_row or {}).get("name", ""),
        )
        return kart_build.check(text, able, int(kart_id))
    return kart_build.normalize(text)


def parse_target_spec(raw: str | dict, client_dir: Path, valid_karts: dict[int, dict]) -> dict:
    """Parse `--add-target 'village_R01:kart=1442:build=full_max:pet=1:weight=2'` or a dict."""
    if isinstance(raw, dict):
        item = dict(raw)
    else:
        text = str(raw or "").strip()
        if text.startswith("{"):
            item = json.loads(text)
        else:
            parts = [p.strip() for p in text.split(":") if p.strip()]
            if not parts:
                raise ValueError(f"유효하지 않은 대상 조합 지정입니다: {raw!r}")
            item = {"track": parts[0]}
            for token in parts[1:]:
                if "=" not in token:
                    raise ValueError(f"대상 조합 필드에 '='가 누락되었습니다: {token!r} (형식: track:kart=ID:build=CODE:pet=ID:weight=1)")
                k, v = token.split("=", 1)
                key = k.strip().lower()
                val = v.strip()
                if key in ("kart", "k"):
                    item["kart"] = int(val)
                elif key in ("build", "b"):
                    item["build"] = val
                elif key in ("pet", "p", "flying_pet"):
                    item["pet"] = int(val)
                elif key in ("weight", "w"):
                    item["weight"] = float(val)
                else:
                    raise ValueError(f"대상 조합에 알 수 없는 필드가 있습니다: {k!r}")
    kid = int(item.get("kart") or 0)
    raw_b = str(item.get("build") or "").strip()
    if raw_b:
        item["build"] = resolve_build_or_preset(raw_b, kid, client_dir, valid_karts.get(kid))
    item["kart"] = kid
    item["pet"] = int(item.get("pet") or 0)
    item["weight"] = float(item.get("weight") or 1.0)
    return item


def _load_or_build_cohort(args) -> dict:
    import train as base
    if getattr(args, "cohort_spec", ""):
        spec_path = _resolve_cohort_file(args.cohort_spec)
        data = json.loads(spec_path.read_text("utf-8"))
        if not isinstance(data, dict) or not data.get("entries"):
            raise ValueError(f"학습 매트릭스 파일 {spec_path}이(가) 비어 있거나 entries가 없습니다.")
        return data

    inline_tracks = _split_csv(getattr(args, "tracks", ""))
    inline_karts = _split_csv(getattr(args, "karts", ""))
    inline_presets = _split_csv(getattr(args, "build_presets", ""))
    inline_pets = _split_csv(getattr(args, "pets", ""))
    add_targets = list(getattr(args, "add_target", None) or [])
    excludes = list(getattr(args, "exclude", None) or [])

    if inline_tracks or inline_karts or inline_presets or inline_pets or add_targets:
        trainable, valid_karts = _load_cli_catalogs(base.CLIENT)
        tracks_list = inline_tracks or ([args.map] if getattr(args, "map", "") else [])
        karts_list = [int(k) for k in inline_karts] if inline_karts else [int(getattr(args, "kart", 0) or 0)]
        presets_list = inline_presets or ["stock"]
        pets_list = [int(p) for p in inline_pets] if inline_pets else [int(getattr(args, "flying_pet", 0) or 0)]
        custom_loadouts = [parse_target_spec(spec, base.CLIENT, valid_karts) for spec in add_targets]
        cohort = cohort_builder.build_cohort(
            {
                "mode": getattr(args, "mode", race_options.DEFAULT_MODE),
                "speedVersion": getattr(args, "speed_version", race_options.DEFAULT_VERSION),
                "speedTier": getattr(args, "speed_tier", race_options.DEFAULT_TIER),
                "tracks": tracks_list,
                "karts": karts_list,
                "buildPresets": presets_list,
                "flyingPets": pets_list,
                "customLoadouts": custom_loadouts,
                "excludedKeys": excludes,
            },
            trainable,
            valid_karts,
            base.CLIENT,
        )
        if not cohort["entries"]:
            raise ValueError("CLI 매트릭스 인자로 유효한 학습 조합을 생성하지 못했습니다. 트랙, 카트, 튜닝, 플라잉 펫 파라미터를 확인해 주세요.")
        return cohort

    kart_id = int(getattr(args, "kart", 0) or 0)
    raw_build = str(getattr(args, "kart_build", "") or "").strip()
    if raw_build in cohort_builder.BUILD_PRESET_IDS:
        _, valid_karts = _load_cli_catalogs(base.CLIENT)
        raw_build = resolve_build_or_preset(raw_build, kart_id, base.CLIENT, valid_karts.get(kart_id))
    race_setting = race_options.normalize(
        getattr(args, "mode", race_options.DEFAULT_MODE),
        getattr(args, "speed_version", race_options.DEFAULT_VERSION),
        getattr(args, "speed_tier", race_options.DEFAULT_TIER),
        raw_build,
        getattr(args, "flying_pet", 0),
    )
    _, about = base.prepare(args.map)
    laps = int(getattr(args, "laps", 0) or about.get("laps") or 2)
    return cohort_builder.single_entry_cohort(
        track=args.map,
        kart=kart_id,
        build=race_options.build_of(race_setting),
        pet=race_options.pet_of(race_setting),
        laps=laps,
        race=race_setting,
        track_name=str(about.get("name") or args.map),
        client_dir=base.CLIENT,
    )


def _compute_gae_single(
    rew: torch.Tensor,
    done: torch.Tensor,
    val: torch.Tensor,
    last_val: torch.Tensor,
    trunc_boot: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, B = rew.shape
    r_adj = rew + gamma * trunc_boot
    adv = torch.zeros_like(rew)
    gae = torch.zeros(B, dtype=rew.dtype, device=rew.device)
    for t in range(T - 1, -1, -1):
        next_v = last_val if t == T - 1 else val[t + 1]
        alive = 1.0 - done[t]
        delta = r_adj[t] + gamma * next_v * alive - val[t]
        gae = delta + gamma * lam * alive * gae
        adv[t] = gae
    return adv, adv + val


def _load_compute_gae_gpu():
    """Dynamically load `warp_env.ppo_ops.compute_gae_gpu` when it supports `trunc_boot`."""
    try:
        import importlib
        import inspect
        import warp as wp

        warp_backend._ensure_warp_env_on_path()
        fn = getattr(importlib.import_module("warp_env.ppo_ops"), "compute_gae_gpu", None)
        if fn is not None and "trunc_boot" in inspect.signature(fn).parameters:
            wp.init()
            return fn
    except Exception:
        pass
    return None


_WP_TRUNC_APPEND_CACHE: tuple[Any, Any, Any] | None = None


def _load_trunc_append_kernels():
    """Lazily initialize Warp kernels for zero-sync deferred truncation bootstrap enqueue."""
    global _WP_TRUNC_APPEND_CACHE
    if _WP_TRUNC_APPEND_CACHE is not None:
        return _WP_TRUNC_APPEND_CACHE
    try:
        import warp as wp

        wp.init()

        @wp.kernel
        def _trunc_append_i32_kernel(
            done: wp.array(dtype=wp.int32),
            final_obs: wp.array2d(dtype=float),
            t_step: int,
            B: int,
            D: int,
            cap: int,
            trunc_obs_q: wp.array2d(dtype=float),
            trunc_t_q: wp.array(dtype=wp.int32),
            trunc_b_q: wp.array(dtype=wp.int32),
            trunc_cnt: wp.array(dtype=wp.int32),
        ):
            b = wp.tid()
            if b >= B:
                return
            if done[b] == 2:
                slot = wp.atomic_add(trunc_cnt, 0, 1)
                if slot < cap:
                    trunc_t_q[slot] = t_step
                    trunc_b_q[slot] = b
                    for d in range(D):
                        trunc_obs_q[slot, d] = final_obs[b, d]

        @wp.kernel
        def _trunc_append_i64_kernel(
            done: wp.array(dtype=wp.int64),
            final_obs: wp.array2d(dtype=float),
            t_step: int,
            B: int,
            D: int,
            cap: int,
            trunc_obs_q: wp.array2d(dtype=float),
            trunc_t_q: wp.array(dtype=wp.int32),
            trunc_b_q: wp.array(dtype=wp.int32),
            trunc_cnt: wp.array(dtype=wp.int32),
        ):
            b = wp.tid()
            if b >= B:
                return
            if done[b] == wp.int64(2):
                slot = wp.atomic_add(trunc_cnt, 0, 1)
                if slot < cap:
                    trunc_t_q[slot] = t_step
                    trunc_b_q[slot] = b
                    for d in range(D):
                        trunc_obs_q[slot, d] = final_obs[b, d]

        _WP_TRUNC_APPEND_CACHE = (wp, _trunc_append_i32_kernel, _trunc_append_i64_kernel)
    except Exception:
        _WP_TRUNC_APPEND_CACHE = (None, None, None)
    return _WP_TRUNC_APPEND_CACHE


def _make_adamw(params, device: torch.device, **kwargs) -> torch.optim.AdamW:
    """Create `AdamW`, enabling `fused=True` on CUDA without conflicting with `foreach`."""
    if device.type == "cuda":
        kwargs.pop("foreach", None)
        kwargs["fused"] = True
    return torch.optim.AdamW(params, **kwargs)


def _restore_adamw_fused(optim: torch.optim.AdamW, device: torch.device) -> None:
    """Re-enable `fused=True` after `load_state_dict` and move loaded CPU `step` tensors to CUDA."""
    if device.type != "cuda":
        return
    for group in optim.param_groups:
        group["foreach"] = None
        group["fused"] = True
        for p in group["params"]:
            st = optim.state.get(p)
            if st is not None and isinstance(st.get("step"), torch.Tensor) and st["step"].device != p.device:
                st["step"] = st["step"].to(p.device)


def _resolve_use_native_obs(
    spec: model_registry.BackboneSpec,
    args,
    ckpt_hint: dict | None = None,
) -> bool:
    """Resolve whether to run native 9464-dim `foundation_obs_v1` sensors or 137-dim `pro137_bridge_v1`."""
    if not spec.foundation_obs:
        return False
    mode = str(getattr(args, "obs_mode", "auto") or "auto").strip().lower()
    if mode == "native":
        return True
    if mode == "bridge":
        return False
    if isinstance(ckpt_hint, dict) and ckpt_hint.get("obs_schema") == OBS_SCHEMA_BRIDGE:
        return False
    return True


def _compute_annealed_link_reward(
    base_reward: float,
    anneal: bool,
    round_idx: int,
    max_rounds: int,
    elapsed_hours: float,
    target_hours: float,
) -> float:
    base = float(base_reward)
    if not anneal or base <= 0.0:
        return base
    if max_rounds > 0:
        progress = float(round_idx) / float(max_rounds)
    elif target_hours > 0.0:
        progress = float(elapsed_hours) / float(target_hours)
    else:
        progress = 0.0
    progress = min(1.0, max(0.0, progress))
    return base * max(0.0, 1.0 - progress)


def _check_resume_repeat(ckpt: dict | None, requested_repeat: int) -> None:
    if not isinstance(ckpt, dict):
        return
    saved_args = ckpt.get("args")
    if not isinstance(saved_args, dict) or saved_args.get("repeat") is None:
        base_meta = ckpt.get("base_meta")
        meta_args = base_meta.get("args") if isinstance(base_meta, dict) else None
        if isinstance(meta_args, dict) and meta_args.get("repeat") is not None:
            saved_args = meta_args
    if not isinstance(saved_args, dict) or saved_args.get("repeat") is None:
        return
    ckpt_repeat = int(saved_args["repeat"])
    if ckpt_repeat != int(requested_repeat):
        raise ValueError(
            f"--resume must keep the checkpoint's --repeat (saved={ckpt_repeat}, got={int(requested_repeat)}); "
            "use --init and a new --name to change the decision rhythm"
        )


def _extract_links(did: str) -> int | None:
    if not did:
        return None
    m = re.search(r"(?:^|\s)links=(\d+)(?=\s|\||$)", did)
    return int(m.group(1)) if m else None


def _make_node_env(
    entry: dict,
    num_envs: int,
    seed: int,
    mode: str,
    args,
    spec: model_registry.BackboneSpec,
    ksv_path: Path | None = None,
    traj_path: Path | None = None,
    pose_path: Path | None = None,
    driver_name: str = "AI",
    use_native_obs: bool | None = None,
):
    import train as base
    track_file, about = base.prepare(entry["track"])
    laps = int(entry.get("laps") or about.get("laps") or 2)
    vwall = virtual_walls.wall_file(entry["track"])
    race_setting = race_options.normalize(
        entry.get("mode", race_options.DEFAULT_MODE),
        entry.get("speedVersion", race_options.DEFAULT_VERSION),
        entry.get("speedTier", race_options.DEFAULT_TIER),
        entry.get("build", ""),
        entry.get("pet", 0),
    )
    native_fnd = _resolve_use_native_obs(spec, args) if use_native_obs is None else bool(use_native_obs)
    env_vars = dict(os.environ)
    if native_fnd:
        env_vars["KART_FOUNDATION_OBS"] = "1"
    else:
        env_vars.pop("KART_FOUNDATION_OBS", None)
    _mrt = getattr(args, "min_repress_ticks", None)
    env_vars["KART_MIN_REPRESS_TICKS"] = (
        str(spec.min_repress_ticks if _mrt is None else max(0, int(_mrt)))
        if spec.pro_obs
        else "0"
    )
    env_vars["KART_OBS_TOKENS"] = "1" if spec.dynamic_obs else "0"
    env_vars["KART_LINK_OBS"] = "1" if spec.link_obs else "0"
    if spec.pro_obs:
        env_vars["KART_PRO_OBS"] = "1"
        env_vars["KART_DUAL_BOOST"] = "keys"
        if mode == "train":
            env_vars["KART_TIME_PENALTY"] = str(getattr(args, "time_penalty", 6.0))
            env_vars["KART_KINETIC_SHAPING"] = str(getattr(args, "kinetic_shaping", 0.35))
            env_vars["KART_NITRO_SHAPING"] = str(getattr(args, "nitro_shaping", 14.0))
            env_vars["KART_SHAPING_GAMMA"] = "0.9992"
    look = base.CLIENT / "result_r01.ksv"
    if mode == "eval" and ksv_path is not None and look.is_file():
        env_vars["KART_KSV"] = str(ksv_path.resolve())
        env_vars["KART_KSV_LOOK"] = str(look.resolve())
        env_vars["KART_KSV_NAME"] = driver_name
        env_vars["KART_KSV_KART"] = str(int(entry.get("kart", 0)))
    if mode == "eval" and traj_path is not None:
        env_vars["KART_TRAJECTORY"] = str(traj_path.resolve())
        env_vars["KART_TRAJECTORY_PARTIAL"] = "1"
    if mode == "eval" and pose_path is not None:
        env_vars["KART_EVAL_POSE"] = str(pose_path.resolve())
    if mode == "eval":
        env_vars["KART_LINK_TAIL"] = "1"

    max_steps = int(300.0 / (args.repeat * base.TICK_S)) if mode == "eval" else int(args.episode_steps)
    workers_n = 1 if mode == "eval" else max(1, min(int(args.workers), num_envs))
    envs_per_worker = 1 if mode == "eval" else max(1, num_envs // workers_n)
    workers = [
        base.Worker(
            track_file,
            envs_per_worker,
            seed + i * 31,
            mode,
            args.repeat,
            max_steps,
            1.0 if mode == "eval" else float(args.official),
            laps,
            gauge_reward=float(getattr(args, "gauge_reward", 0.0)),
            flying=False if mode == "eval" else bool(getattr(args, "flying_start", False)),
            wall_penalty=float(getattr(args, "wall_penalty", 0.4)),
            start_section=-1 if mode == "eval" else int(getattr(args, "start_section", -1)),
            kart=int(entry.get("kart", 0)),
            env=env_vars,
            wall_speed_penalty=float(getattr(args, "wall_speed_penalty", 0.0)),
            steer_choices=int(getattr(args, "steer_choices", 4) or 4),
            finish_aware=True,
            finish_drift_guard=bool(getattr(args, "finish_drift_guard", False)),
            race=race_setting,
            virtual_wall_file=str(vwall) if vwall else "",
            link_obs=bool(getattr(spec, "link_obs", False)),
            link_tail=(mode == "eval"),
        )
        for i in range(workers_n)
    ]
    return base.VecEnv(workers)


class CohortEnvPool:
    """Manages M active vectorized environments over an N-entry CohortSpec with optional rotation."""

    def __init__(
        self,
        entries: list[dict],
        total_envs: int,
        max_active_slots: int,
        use_warp: bool,
        device: torch.device,
        args,
        spec: model_registry.BackboneSpec,
        use_native_obs: bool | None = None,
        shortcut_start_cfg: dict | None = None,
        shortcut_start_prob: float = 0.0,
        shortcut_target_progress: bool = False,
    ):
        self.entries = list(entries)
        self.total_requested = max(1, int(total_envs))
        self.max_slots = max(1, min(len(self.entries), int(max_active_slots)))
        self.use_warp = bool(use_warp)
        self.device = device
        self.args = args
        self.spec = spec
        self.use_native_obs = _resolve_use_native_obs(spec, args) if use_native_obs is None else bool(use_native_obs)
        self.shortcut_start_cfg = shortcut_start_cfg
        self.shortcut_start_prob = float(shortcut_start_prob) if shortcut_start_cfg is not None else 0.0
        self.shortcut_target_progress = bool(shortcut_target_progress)
        self.cursor = 0
        self.rotation = 0
        self.slots: list[dict[str, Any]] = []
        self.obs_dim = spec.obs_dim
        self.total = 0
        self.load_active_slots(seed_offset=0)

    def _build_slot(self, entry: dict, slot_envs: int, seed: int):
        import train as base
        track_file, about = base.prepare(entry["track"])
        laps = int(entry.get("laps") or about.get("laps") or 2)
        vwall = virtual_walls.wall_file(entry["track"])
        race_setting = race_options.normalize(
            entry.get("mode", race_options.DEFAULT_MODE),
            entry.get("speedVersion", race_options.DEFAULT_VERSION),
            entry.get("speedTier", race_options.DEFAULT_TIER),
            entry.get("build", ""),
            entry.get("pet", 0),
        )
        if self.use_warp:
            WarpKartVecEnv, _, _ = warp_backend.load_warp_components()
            return WarpKartVecEnv(
                str(base.CLIENT / track_file),
                slot_envs,
                seed=seed,
                mode="train",
                repeat=self.args.repeat,
                max_steps=self.args.episode_steps,
                official_prob=self.args.official,
                laps=laps,
                gauge_reward=float(getattr(self.args, "gauge_reward", 0.0)),
                link_reward=float(getattr(self.args, "link_reward", 0.0)),
                link_min_kmh=float(getattr(self.args, "link_min_kmh", 180.0)),
                flying_start=bool(getattr(self.args, "flying_start", False)),
                wall_penalty=float(getattr(self.args, "wall_penalty", 0.4)),
                start_section=int(getattr(self.args, "start_section", -1)),
                kart=int(entry.get("kart", 0)),
                kart_build=race_options.build_of(race_setting),
                flying_pet=race_options.pet_of(race_setting),
                finish_aware=True,
                finish_drift_guard=bool(getattr(self.args, "finish_drift_guard", False)),
                wall_speed_penalty=float(getattr(self.args, "wall_speed_penalty", 0.0)),
                shortcut_start=self.shortcut_start_cfg,
                shortcut_start_prob=self.shortcut_start_prob,
                shortcut_target_progress=self.shortcut_target_progress,
                race_booster=bool(race_options.booster(race_setting[0])),
                race_speed=int(race_options.speed(*race_setting)),
                race_version=str(race_setting[1]),
                virtual_wall_file=str(vwall) if vwall else "",
                dual_boost="keys" if self.spec.pro_obs else "auto",
                min_repress_ticks=int(self.spec.min_repress_ticks if getattr(self.args, "min_repress_ticks", None) is None else max(0, int(getattr(self.args, "min_repress_ticks")))),
                pro_obs=self.spec.pro_obs,
                foundation_obs=self.use_native_obs,
                obs_dynamic_tokens=self.spec.dynamic_obs,
                link_obs=bool(getattr(self.spec, "link_obs", False)),
                time_penalty=float(getattr(self.args, "time_penalty", 6.0 if self.spec.pro_obs else 0.0)),
                kinetic_shaping=float(getattr(self.args, "kinetic_shaping", 0.35 if self.spec.pro_obs else 0.0)),
                nitro_shaping=float(getattr(self.args, "nitro_shaping", 14.0 if self.spec.pro_obs else 0.0)),
                shaping_gamma=0.9992,
                parity=str(getattr(self.args, "warp_parity", "fast")),
                fast_lidar=bool(getattr(self.args, "fast_lidar", False)),
                physics_ray_mode=0 if bool(getattr(self.args, "fast_physics_rays", False)) else 1,
                device=self.device,
            )
        return _make_node_env(entry, slot_envs, seed, "train", self.args, self.spec, use_native_obs=self.use_native_obs)

    def load_active_slots(self, seed_offset: int = 0) -> None:
        self.close()
        per_slot = max(1, self.total_requested // self.max_slots)
        chosen = []
        for _ in range(self.max_slots):
            chosen.append(self.entries[self.cursor % len(self.entries)])
            self.cursor += 1
        self.slots = []
        total = 0
        veh_parts: list[torch.Tensor] = []
        pres_parts: list[torch.Tensor] = []
        for idx, entry in enumerate(chosen):
            seed = int(self.args.seed) * 1000 + seed_offset * 97 + idx * 17
            env = self._build_slot(entry, per_slot, seed)
            self.slots.append({"entry": entry, "env": env, "size": env.total})
            total += env.total
            sim_obj = getattr(env, "sim", None)
            tuning_obj = getattr(sim_obj, "tuning", None) if sim_obj is not None else None
            if tuning_obj is not None:
                v84 = extract_veh_phys_84(tuning_obj).to(self.device).unsqueeze(0).expand(env.total, FOUNDATION_VEH_DIM)
                veh_parts.append(v84)
                pres_parts.append(torch.ones((env.total,), dtype=torch.bool, device=self.device))
            else:
                veh_parts.append(torch.zeros((env.total, FOUNDATION_VEH_DIM), dtype=torch.float32, device=self.device))
                pres_parts.append(torch.zeros((env.total,), dtype=torch.bool, device=self.device))
        self.total = total
        self.obs_dim = self.slots[0]["env"].obs_dim
        if (self.spec.dynamic_obs or self.spec.link_obs) and self.obs_dim != self.spec.obs_dim:
            raise ValueError(
                f"{self.spec.id} expects obs_dim={self.spec.obs_dim}, got env obs_dim={self.obs_dim}"
            )
        self.veh_phys = torch.cat(veh_parts, dim=0)
        self.veh_present = torch.cat(pres_parts, dim=0)

    def can_rotate(self) -> bool:
        return len(self.entries) > self.max_slots

    def reset_all(self) -> torch.Tensor:
        obs_list = []
        for slot in self.slots:
            env = slot["env"]
            if self.use_warp:
                o = env.reset_gpu(force_mode=1)
                if hasattr(env, "reset_round_stats"):
                    env.reset_round_stats()
            else:
                o = torch.from_numpy(env.reset()).to(self.device)
            obs_list.append(o)
        return torch.cat(obs_list, dim=0)

    def update_reward_weights(self, link_reward: float | None = None) -> None:
        if not self.use_warp:
            return
        gauge_r = float(getattr(self.args, "gauge_reward", 0.0))
        time_p = float(getattr(self.args, "time_penalty", 6.0 if self.spec.pro_obs else 0.0))
        kin_s = float(getattr(self.args, "kinetic_shaping", 0.35 if self.spec.pro_obs else 0.0))
        nit_s = float(getattr(self.args, "nitro_shaping", 14.0 if self.spec.pro_obs else 0.0))
        link_r = float(getattr(self.args, "link_reward", 0.0) if link_reward is None else link_reward)
        for slot in self.slots:
            env = slot["env"]
            if hasattr(env, "update_reward_weights"):
                env.update_reward_weights(gauge_r, time_p, kin_s, nit_s, link_reward=link_r)

    def drain_round_stats(self) -> dict[str, Any]:
        """Drain GPU-accumulated episode stats across all active Warp slots once per round."""
        ep_count = 0
        outcomes = [0] * 6
        ep_m_sum = 0.0
        ep_s_sum = 0.0
        ep_links_sum = 0.0
        has_links = False
        sc_episodes = 0
        sc_passed = 0
        sc_early_fail = 0
        if self.use_warp:
            for slot in self.slots:
                env = slot["env"]
                if not hasattr(env, "drain_round_stats"):
                    continue
                st = env.drain_round_stats()
                ep_count += int(st["ep_count"])
                ep_m_sum += float(st["ep_m_sum"])
                ep_s_sum += float(st["ep_s_sum"])
                if st.get("ep_links_sum") is not None:
                    ep_links_sum += float(st["ep_links_sum"])
                    has_links = True
                sc_episodes += int(st.get("sc_episodes", 0))
                sc_passed += int(st.get("sc_passed", 0))
                sc_early_fail += int(st.get("sc_early_fail", 0))
                for oi in range(min(6, len(st["outcomes"]))):
                    outcomes[oi] += int(st["outcomes"][oi])
        return {
            "ep_count": ep_count,
            "outcomes": outcomes,
            "ep_m_sum": ep_m_sum,
            "ep_s_sum": ep_s_sum,
            "ep_links_sum": ep_links_sum if has_links else None,
            "sc_episodes": sc_episodes,
            "sc_passed": sc_passed,
            "sc_early_fail": sc_early_fail,
        }

    def step_all(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        if len(self.slots) == 1 and self.use_warp:
            nxt_obs, final_obs, rew, done = self.slots[0]["env"].step_gpu(actions)
            return nxt_obs, rew, done, final_obs, []
        nxt_parts, rew_parts, done_parts, final_parts = [], [], [], []
        ep_summaries: list[dict] = []
        offset = 0
        for slot in self.slots:
            n = slot["size"]
            act_slice = actions[offset : offset + n]
            offset += n
            env = slot["env"]
            if self.use_warp:
                nxt_obs, final_obs, rew, done = env.step_gpu(act_slice)
                nxt_parts.append(nxt_obs)
                rew_parts.append(rew)
                done_parts.append(done.to(torch.int64))
                final_parts.append(final_obs)
            else:
                enc = encode_actions(act_slice.detach().cpu().numpy())
                nxt_np, final_np, tail = env.step(enc)
                nxt_parts.append(torch.from_numpy(nxt_np).to(self.device))
                final_parts.append(torch.from_numpy(final_np).to(self.device))
                rew_parts.append(torch.from_numpy(tail[:, 0].copy()).to(self.device))
                done_parts.append(torch.from_numpy(tail[:, 1].astype(np.int64)).to(self.device))
                for i in range(n):
                    if tail[i, 1] != 0:
                        ep_summaries.append({
                            "outcome": int(tail[i, 2]),
                            "progress": float(tail[i, 3]),
                            "steps": float(tail[i, 4]),
                        })
        return (
            torch.cat(nxt_parts, dim=0),
            torch.cat(rew_parts, dim=0),
            torch.cat(done_parts, dim=0),
            torch.cat(final_parts, dim=0),
            ep_summaries,
        )

    def close(self) -> None:
        for slot in self.slots:
            try:
                slot["env"].close()
            except Exception:
                pass
        self.slots = []


def _eval_one_target(
    policy: nn.Module,
    spec: model_registry.BackboneSpec,
    entry: dict,
    device: torch.device,
    args,
    ksv_path: Path | None = None,
    traj_path: Path | None = None,
    trace_path: Path | None = None,
    driver_name: str = "AI",
    round_num: int | None = None,
    ret_std: float = 1.0,
    history_path: Path | None = None,
    history_extra: dict[str, Any] | None = None,
) -> tuple[str, float, float, str]:
    import train as base
    use_native_obs = (
        getattr(policy, "obs_schema", "") == OBS_SCHEMA_NATIVE
        if spec.foundation_obs and hasattr(policy, "obs_schema")
        else _resolve_use_native_obs(spec, args)
    )
    pose_tmp = trace_path.with_suffix(".pose.tmp.json") if trace_path is not None else None
    if pose_tmp is not None:
        pose_tmp.parent.mkdir(parents=True, exist_ok=True)
        pose_tmp.unlink(missing_ok=True)
    eval_env = _make_node_env(
        entry, 1, 999, "eval", args, spec,
        ksv_path=ksv_path, traj_path=traj_path, pose_path=pose_tmp, driver_name=driver_name,
        use_native_obs=use_native_obs,
    )
    try:
        raw_obs = eval_env.reset()
        obs_t = torch.from_numpy(raw_obs).to(device)
        win_len = int(getattr(args, "window", spec.default_window))
        f_hist = SingleFrameHistoryBuffer(1, window=win_len, device=device) if spec.is_foundation else None
        hist = HistoryWindowBuffer(1, window=win_len, device=device) if (spec.uses_window and not spec.is_foundation) else None
        if f_hist is not None:
            win_t, hvalid_t = f_hist.reset_all(obs_t)
        elif hist is not None:
            win_t, hvalid_t = hist.reset_all(obs_t), None
        else:
            win_t, hvalid_t = None, None
        eval_hidden = policy.init_hidden(1, device) if spec.uses_recurrent else None

        counts = {"boosters": 0, "mini": 0, "dual": 0, "exceeds": 0}
        was = {k: 0.0 for k in counts}
        collisions, touching = 0, False
        steps = drifting = 0
        speed_sum = 0.0
        previous = raw_obs[0].copy()
        last_charge = last_use = final_500_at = None
        trace_steps = [] if trace_path is not None else None
        include_obs = bool(getattr(args, "critic_include_obs", False))
        while True:
            critic_step = (
                critic_viz.extract_critic_step(
                    policy, obs_t, win_t, is_foundation=spec.is_foundation, hvalid_t=hvalid_t, hidden_t=eval_hidden,
                    include_obs=include_obs,
                )
                if trace_steps is not None else None
            )
            with torch.no_grad():
                if spec.is_foundation and hasattr(policy, "predict_actor"):
                    action, _ = policy.predict_actor(obs_t, win_t, deterministic=True, history_valid_frame=hvalid_t)
                elif spec.uses_recurrent and eval_hidden is not None:
                    action, _, _, eval_hidden = policy.act_step(obs_t, eval_hidden, deterministic=True)
                elif spec.uses_window:
                    action, _, _ = policy.act(obs_t, win_t, deterministic=True)
                else:
                    action, _, _ = policy.act(obs_t, deterministic=True)
            nxt_np, final_np, tail = eval_env.step(encode_actions(action.cpu().numpy()))
            cur = final_np[0] if tail[0, 1] != 0 else nxt_np[0]
            contact = bool(cur[15] > 0.5)
            collisions += int(contact and not touching)
            touching = contact
            steps += 1
            drifting += int(cur[7] > 0.5)
            speed_sum += max(0.0, float(cur[0]) * 60.0 * 3.6)
            for key, idx in (("boosters", 17), ("mini", 16), ("dual", 18), ("exceeds", 21)):
                counts[key] += int(cur[idx] > 0.5 and was[key] <= 0.5)
                was[key] = float(cur[idx])
            has_finish_obs = (not spec.foundation_obs) and len(previous) >= 82
            remaining = float(previous[81]) * 1000.0 if has_finish_obs else None
            if remaining is not None and remaining <= 500.0 and final_500_at is None:
                final_500_at = (steps - 1) * args.repeat * base.TICK_S
            if len(cur) > 17 and len(previous) > 17:
                if cur[11] > previous[11] + 1e-5 or cur[12] > previous[12] + 0.25:
                    last_charge = remaining
                if cur[12] < previous[12] - 0.25 or (cur[17] > 0.5 and previous[17] <= 0.5):
                    last_use = remaining
            if trace_steps is not None and critic_step is not None:
                critic_step["reward"] = float(tail[0, 0])
                critic_step["progress_m"] = float(tail[0, 3])
                critic_step["time_ms"] = float(steps * args.repeat * base.TICK_S * 1000.0)
                critic_step["speed_kmh"] = max(0.0, float(cur[0]) * 60.0 * 3.6)
                critic_step["wall"] = int(contact)
                trace_steps.append(critic_step)
            previous = cur.copy()
            if tail[0, 1] != 0:
                outcome = base.OUTCOMES[int(tail[0, 2])]
                sec = float(tail[0, 5]) / 1000.0 if outcome == "finished" else float(tail[0, 4]) * args.repeat * base.TICK_S
                prog = float(tail[0, 3])
                links = int(round(float(tail[0, 6]))) if tail.ndim == 2 and tail.shape[1] >= 7 else None
                did = (
                    f"boosters={counts['boosters']} dual={counts['dual']} mini={counts['mini']} "
                    f"exceeds={counts['exceeds']} drifting={drifting / max(steps, 1):.0%} "
                    f"collisions={collisions} mean_kmh={speed_sum / max(steps, 1):.1f}"
                )
                if links is not None and links >= 0:
                    did += f" links={links}"
                if len(cur) > 12:
                    did += f" end_nitro={round(float(cur[12]) * 2)} end_gauge={float(cur[11]):.3f}"
                if has_finish_obs:
                    def _fmt_m(value):
                        return "na" if value is None else f"{value:.3f}"
                    did += (
                        f" last_charge_remaining_m={_fmt_m(last_charge)}"
                        f" last_use_remaining_m={_fmt_m(last_use)}"
                        f" final_500_s={_fmt_m(sec - final_500_at if outcome == 'finished' and final_500_at is not None else None)}"
                    )
                if trace_steps is not None and trace_path is not None:
                    try:
                        t_meta = {"track": entry["track"], "arch": spec.id, "outcome": outcome, "seconds": sec, "progress_m": prog, **({"round": int(round_num)} if round_num is not None else {}), **critic_viz.extract_policy_critic_meta(policy)}
                        eval_gamma = 0.9992 if spec.twin_critic else float(getattr(args, "gamma", 0.997))
                        eval_ret_std = 1.0 if spec.is_foundation else max(float(ret_std), 1e-4)
                        h_extra = None
                        if history_path is not None:
                            h_extra = dict(history_extra or {})
                            h_extra.setdefault("outcome", outcome)
                            h_extra.setdefault("seconds", round(sec, 3))
                            h_extra.setdefault("progress_m", round(prog, 1))
                            if "prev_best" in h_extra:
                                _pb = h_extra.pop("prev_best")
                                _imp = outcome == "finished" and (_pb is None or sec < _pb)
                                h_extra["improved"] = _imp
                                h_extra["best"] = round(sec, 3) if _imp else _pb
                        critic_viz.save_critic_trace_and_report(
                            trace_path,
                            pose_tmp if (pose_tmp is not None and pose_tmp.is_file()) else None,
                            trace_steps,
                            t_meta,
                            gamma=eval_gamma,
                            ret_std=eval_ret_std,
                            history_path=history_path,
                            history_extra=h_extra,
                            include_obs=include_obs,
                        )
                    except Exception as error:
                        print(f"WARNING critic trace not saved: {error}", flush=True)
                return outcome, sec, prog, did
            obs_t = torch.from_numpy(nxt_np).to(device)
            if f_hist is not None:
                win_t, hvalid_t = f_hist.step(obs_t)
            elif hist is not None:
                win_t = hist.step(obs_t)
    finally:
        eval_env.close()
        if pose_tmp is not None:
            pose_tmp.unlink(missing_ok=True)


def _save_checkpoints(
    policy: nn.Module,
    optim: torch.optim.Optimizer | None,
    state: dict,
    args,
    heads: list[int],
    arch: str,
    train_mode: str,
    base_name: str,
    lora_cfg: lora_mod.LoRAConfig | None,
    weight_dir: Path,
    stem: str,
) -> None:
    import train as base
    is_lora = train_mode == "lora" and lora_mod.is_lora_policy(policy)
    merged_policy_sd = (
        lora_mod.export_merged_state_dict(policy)
        if is_lora
        else base.to_cpu(policy.state_dict())
    )
    full_payload = {
        "policy": merged_policy_sd,
        "optim": base.to_cpu(optim.state_dict()) if optim is not None and not is_lora else None,
        "state": state,
        "args": vars(args),
        "heads": heads,
        "arch": arch,
        "model_kind": train_mode,
        "base_model": base_name if is_lora else "",
        "lora_merged": is_lora,
        **({"pro_version": 1} if arch.startswith("pro_") else {}),
        **({"foundation_version": 1, "obs_schema": getattr(policy, "obs_schema", OBS_SCHEMA_BRIDGE)} if arch.startswith("foundation_") else {}),
    }
    full_path = weight_dir / f"{stem}.pt"
    tmp = full_path.with_suffix(".tmp")
    torch.save(full_payload, tmp)
    tmp.replace(full_path)

    if is_lora and stem in ("best", "last"):
        lora_payload = lora_mod.extract_lora_state(
            policy,
            lora_cfg,
            base_meta={
                "base_model": base_name,
                "base_sha256": str(state.get("base_sha256") or ""),
                "arch": arch,
                "obs_schema": getattr(policy, "obs_schema", OBS_SCHEMA_BRIDGE if arch.startswith("foundation_") else ""),
                "heads": heads,
                "state": state,
                "args": vars(args),
            },
        )
        if stem == "last" and optim is not None:
            lora_payload["optim"] = base.to_cpu(optim.state_dict())
        lora_path = weight_dir / f"{stem}_lora.pt"
        tmp_l = lora_path.with_suffix(".tmp")
        torch.save(lora_payload, tmp_l)
        tmp_l.replace(lora_path)


def _load_unified_weights(
    policy: nn.Module,
    weights: dict,
    allow_critic_mismatch: bool = False,
    popart_reset: str = "keep",
) -> bool:
    """Load policy weights; when allow_critic_mismatch=True, re-init critic head if critic_loss, support, or PopArt reset requests it."""
    from pro_model import POPART_BUFFER_KEYS, is_hl_gauss_loss, migrate_popart_state_dict
    target = policy.state_dict()
    weights = migrate_popart_state_dict(weights, target)
    if not allow_critic_mismatch:
        policy.load_state_dict(weights, strict=True)
        return False
    reset_mode = str(popart_reset or "keep").strip() or "keep"
    effective_reset = reset_mode if (reset_mode in ("stats", "full") and "critic_popart_mean" in target) else "keep"
    popart_changed = ("critic_popart_mean" in weights) != ("critic_popart_mean" in target)
    support_changed = popart_changed or (
        is_hl_gauss_loss(getattr(policy, "critic_loss", "mse"))
        and "critic_edges" in weights
        and "critic_edges" in target
        and tuple(weights["critic_edges"].shape) == tuple(target["critic_edges"].shape)
        and not torch.allclose(weights["critic_edges"].float().cpu(), target["critic_edges"].float().cpu(), atol=1e-4)
    )
    mismatched = [
        k for k, v in weights.items()
        if k not in target or tuple(v.shape) != tuple(target[k].shape)
    ]
    missing = [k for k in target if k not in weights]
    if not mismatched and not missing and not support_changed and effective_reset == "keep":
        policy.load_state_dict(weights, strict=True)
        return False
    def _is_critic_head_key(k: str) -> bool:
        return (
            k.startswith(("critic_head.", "critic_head_short.", "critic_head_long.", "critic."))
            or k in ("critic_edges", "critic_centers")
            or k in POPART_BUFFER_KEYS
        )
    non_critic_bad = [k for k in (mismatched + missing) if not _is_critic_head_key(k)]
    if non_critic_bad:
        policy.load_state_dict(weights, strict=True)
        return False
    drop_keys = set()
    if support_changed:
        drop_keys.update({"critic_edges", "critic_centers", *POPART_BUFFER_KEYS, "critic_head.weight", "critic_head.bias"})
        for k in weights:
            if k.startswith(("critic_head.", "critic_head_short.", "critic_head_long.")):
                drop_keys.add(k)
        if hasattr(policy, "critic") and isinstance(policy.critic, nn.Sequential) and len(policy.critic) > 0:
            head_idx = len(policy.critic) - 1
            drop_keys.update({f"critic.{head_idx}.weight", f"critic.{head_idx}.bias"})
    elif effective_reset in ("stats", "full"):
        drop_keys.update(POPART_BUFFER_KEYS)
        if effective_reset == "full":
            drop_keys.update({"critic_head.weight", "critic_head.bias"})
            for k in weights:
                if k.startswith(("critic_head.", "critic_head_short.", "critic_head_long.")):
                    drop_keys.add(k)
            if hasattr(policy, "critic") and isinstance(policy.critic, nn.Sequential) and len(policy.critic) > 0:
                head_idx = len(policy.critic) - 1
                drop_keys.update({f"critic.{head_idx}.weight", f"critic.{head_idx}.bias"})
    filtered = {
        k: v for k, v in weights.items()
        if k not in drop_keys and k in target and tuple(v.shape) == tuple(target[k].shape)
    }
    policy.load_state_dict(filtered, strict=False)
    return bool(mismatched or missing or support_changed or effective_reset == "full")


def _split_actor_critic_params(policy: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return (actor_params, critic_params) for separate gradient norm clipping."""
    actor_params: list[nn.Parameter] = []
    critic_params: list[nn.Parameter] = []
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith((
            "critic_body.",
            "critic_head.",
            "critic_head_short.",
            "critic_head_long.",
            "critic_stem.",
            "critic_blocks.",
            "critic_norm.",
            "critic_proprio_enc.",
            "critic_lidar_enc.",
            "critic_far_gate_enc.",
            "critic_fuse.",
            "critic_gru.",
            "critic_post.",
            "critic.",
        )):
            critic_params.append(p)
        else:
            actor_params.append(p)
    return actor_params, critic_params


def main(args=None) -> None:
    import train as base

    if args is None:
        epilog = (
            "베이스 모델 및 LoRA 선택 요약(전체 가이드는 `python kart-train/kart_train.py guide` 참고):\n"
            "  • 베이스 모델 사전학습 (--train-mode base): 주력 추천 `--arch foundation_base`(18.1M, 9464차원 네이티브 듀얼 레이어 BEV + 84차원 카트/펫 조건, 8GB VRAM 적합)\n"
            "    또는 `--arch foundation_xl`(56.6M, ≥16GB VRAM 대규모 매트릭스). 기믹이 상호 보완되는 트랙 6~16개 + `--build-presets stock,full_max` 조합을 권장합니다.\n"
            "  • LoRA 파인튜닝 (--train-mode lora): Foundation 베이스 모델 단일 트랙 타임어택은 `--lora-scope foundation_track`(기본값, Critic PopArt 2라운드 워밍업 포함),\n"
            "    신규 세대 카트/신규 튜닝/신규 플라잉 펫 전이는 `--lora-scope foundation_full_adapt`, Pro/MLP 베이스 모델은 `--lora-scope actor_only`를 우선 권장합니다."
        )
        ap = argparse.ArgumentParser(
            description=__doc__,
            epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        ap.add_argument("--train-mode", choices=("single", "base", "lora"), default="single")
        ap.add_argument("--arch", default="")
        ap.add_argument("--map", default="village_R01")
        ap.add_argument("--name", default="")
        ap.add_argument("--kart", type=int, default=0)
        ap.add_argument("--laps", type=int, default=0)
        ap.add_argument("--hours", type=float, default=1.0)
        ap.add_argument("--max-rounds", type=int, default=0)
        ap.add_argument("--workers", type=int, default=4)
        ap.add_argument("--envs", type=int, default=16)
        ap.add_argument("--rollout", type=int, default=128)
        ap.add_argument("--repeat", type=int, default=2)
        ap.add_argument("--episode-steps", type=int, default=1000)
        ap.add_argument("--official", type=float, default=0.25)
        ap.add_argument("--gauge-reward", type=float, default=0.0)
        ap.add_argument("--link-reward", type=float, default=0.0)
        ap.add_argument("--link-reward-anneal", action="store_true")
        ap.add_argument("--link-min-kmh", type=float, default=180.0)
        ap.add_argument("--flying-start", action="store_true")
        ap.add_argument("--wall-penalty", type=float, default=0.4)
        ap.add_argument("--wall-speed-penalty", type=float, default=0.0)
        ap.add_argument("--start-section", type=int, default=-1)
        ap.add_argument("--shortcut-start", default="")
        ap.add_argument("--shortcut-start-prob", type=float, default=0.0)
        ap.add_argument("--shortcut-target-progress", action=argparse.BooleanOptionalAction, default=False)
        ap.add_argument("--finish-drift-guard", action=argparse.BooleanOptionalAction, default=False)
        ap.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
        ap.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
        ap.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
        ap.add_argument("--kart-build", default="")
        ap.add_argument("--flying-pet", type=int, default=0)
        ap.add_argument("--cohort-spec", default="")
        ap.add_argument("--tracks", default="", help="Comma-separated track IDs for inline Base/LoRA cohort")
        ap.add_argument("--karts", default="", help="Comma-separated kart IDs for inline Base/LoRA cohort")
        ap.add_argument("--build-presets", default="", help="Comma-separated garage build presets (stock,full_max,...)")
        ap.add_argument("--pets", default="", help="Comma-separated flying-pet IDs (0 for none)")
        ap.add_argument("--add-target", action="append", default=[], help="Extra target spec: track:kart=ID[:build=PRESET_OR_CODE][:pet=ID][:weight=W]")
        ap.add_argument("--exclude", action="append", default=[], help="Cohort entry key to exclude")
        ap.add_argument("--resume", default="", help="Resume checkpoint path, or 'auto'/'last' for this model's last.pt")
        ap.add_argument("--max-active-slots", type=int, default=4)
        ap.add_argument("--rotate-every", type=int, default=5)
        ap.add_argument("--eval-targets", type=int, default=4)
        ap.add_argument("--base-model", default="")
        ap.add_argument("--init", default="")
        ap.add_argument("--lora-rank", type=int, default=16)
        ap.add_argument("--lora-alpha", type=float, default=32.0)
        ap.add_argument("--lora-dropout", type=float, default=0.0)
        ap.add_argument("--lora-scope", choices=(*lora_mod.LORA_SCOPES, ""), default="")
        ap.add_argument("--lora-lr", type=float, default=5e-4)
        ap.add_argument("--lora-warmup-rounds", type=int, default=-1)
        ap.add_argument("--lora-update-norm", action="store_true")
        ap.add_argument("--critic-stem-grad-scale", type=float, default=0.25)
        ap.add_argument("--lr", type=float, default=3e-4)
        ap.add_argument("--gamma", type=float, default=0.997)
        ap.add_argument("--lam", type=float, default=0.95)
        ap.add_argument("--clip", type=float, default=0.2)
        ap.add_argument("--entropy", type=float, default=0.01)
        ap.add_argument("--critic-loss", choices=("mse", "hl_gauss", "hl_gauss_popart"), default="mse")
        ap.add_argument("--critic-bins", type=int, default=51)
        ap.add_argument("--critic-vmin", type=float, default=None)
        ap.add_argument("--critic-vmax", type=float, default=None)
        ap.add_argument("--critic-sigma-ratio", type=float, default=0.75)
        ap.add_argument("--critic-popart-beta", type=float, default=0.005)
        ap.add_argument("--critic-popart-reset", choices=("auto", "stats", "full", "keep"), default="auto")
        ap.add_argument(
            "--ret-var-freeze-rounds",
            type=int,
            default=-1,
            help="Freeze running ret_var after N rounds (-1: auto=5 for hl_gauss/twin_critic else 0; 0: never freeze)",
        )
        ap.add_argument(
            "--ret-std-fixed",
            type=float,
            default=0.0,
            help="If > 0, lock reward normalization ret_std to this constant value (disables ret_var drift)",
        )
        ap.add_argument("--vf-coef", type=float, default=0.5)
        ap.add_argument("--split-grad-clip", action="store_true")
        ap.add_argument("--min-repress-ticks", type=int, default=None)
        ap.add_argument("--epochs", type=int, default=4)
        ap.add_argument("--minibatch", type=int, default=4096)
        ap.add_argument("--eval-every", type=int, default=10)
        ap.add_argument("--max-kl", type=float, default=0.03)
        ap.add_argument("--seed", type=int, default=1)
        ap.add_argument("--torch-threads", type=int, default=2)
        ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
        ap.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto")
        ap.add_argument("--bf16", action="store_true",
                        help="enable BF16 autocast for Policy MLP on CUDA (loss/KL/Adam remain FP32)")
        ap.add_argument("--warp-parity", choices=("fast", "strict"), default="fast")
        ap.add_argument("--fast-lidar", action="store_true",
                        help="use LBVH fast lidar path when --warp-parity fast")
        ap.add_argument("--fast-physics-rays", action="store_true",
                        help="use LBVH wp.mesh_query_ray (physics_ray_mode=0) instead of strict CSR raycasts when --warp-parity fast")
        ap.add_argument(
            "--obs-mode",
            choices=("auto", "native", "bridge"),
            default="auto",
            help="Foundation sensor mode: native 9464-dim foundation_obs_v1 (default) or legacy 137-dim pro137_bridge_v1",
        )
        ap.add_argument("--models-dir", default="")
        ap.add_argument("--race", action="store_true")
        ap.add_argument("--ksv", default="")
        ap.add_argument("--trajectory", default="")
        ap.add_argument("--ksv-name", default="AI")
        ap.add_argument("--critic-trace", default="")
        ap.add_argument("--critic-include-obs", action="store_true")
        ap.add_argument("--steer-choices", type=int, choices=(3, 4), default=4)
        args = ap.parse_args()

    if float(getattr(args, "link_reward", 0.0)) < 0.0:
        raise ValueError(f"--link-reward must be >= 0.0 (got {args.link_reward})")
    if float(getattr(args, "link_min_kmh", 180.0)) < 0.0:
        raise ValueError(f"--link-min-kmh must be >= 0.0 (got {args.link_min_kmh})")

    train_mode = str(getattr(args, "train_mode", "single") or "single")
    models_dir = str(getattr(args, "models_dir", "") or "")
    name = str(getattr(args, "name", "") or getattr(args, "map", "model"))
    setattr(args, "name", name)

    # Resolve base checkpoint for LoRA (or --race)
    base_ckpt = None
    base_name = model_store._normalize_base_name(getattr(args, "base_model", ""))
    if train_mode == "lora" and not getattr(args, "race", False):
        base_path, base_name = _resolve_base_checkpoint(
            getattr(args, "base_model", ""), getattr(args, "init", ""), models_dir=models_dir
        )
        base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        args.base_model = base_name

    # Resolve backbone architecture
    arch = str(getattr(args, "arch", "") or "")
    if not arch:
        if base_ckpt is not None:
            arch = model_registry.infer_arch(base_ckpt)
        elif getattr(args, "init", "") and Path(args.init).is_file():
            arch = model_registry.infer_arch(torch.load(args.init, map_location="cpu", weights_only=False))
        elif getattr(args, "resume", "") and Path(str(args.resume)).is_file():
            arch = model_registry.infer_arch(torch.load(str(args.resume), map_location="cpu", weights_only=False))
        else:
            arch = "pro_137" if train_mode == "base" else "mlp_82"
    args.arch = arch
    spec = model_registry.get_backbone(arch)

    # Resolve model root & output dir (canonical `models/` + `output/` when not packed; flat `pack/runs/<name>` when packed)
    if base.PACKED:
        weight_dir = HERE / "runs" / name
        out_dir = weight_dir
        weight_dir.mkdir(parents=True, exist_ok=True)
    else:
        weight_dir = model_store.resolve_model_dir(name, vars(args), models_dir=models_dir or None, create=True)
        out_dir = model_store.output_dir(name, vars(args), models_dir=models_dir or None, create=True)
    records_path = out_dir / "records"
    records_path.mkdir(parents=True, exist_ok=True)

    device = base.choose_device(getattr(args, "device", "auto"), racing=bool(getattr(args, "race", False)))
    if isinstance(device, tuple):
        device = device[0]
    torch.set_num_threads(max(1, int(getattr(args, "torch_threads", 2) or 2)))
    torch.manual_seed(int(getattr(args, "seed", 1)))
    np.random.seed(int(getattr(args, "seed", 1)))

    cohort = _load_or_build_cohort(args)
    entries = cohort["entries"]
    args.map = entries[0]["track"]
    args.kart = int(entries[0]["kart"])
    args.kart_build = str(entries[0].get("build") or "")
    args.flying_pet = int(entries[0].get("pet") or 0)
    heads = [int(getattr(args, "steer_choices", 4) or 4), *HEADS[1:]]

    # Fast `--race` evaluation path for any registered backbone (single / base / merged LoRA)
    if getattr(args, "race", False):
        ckpt_path = Path(args.init) if getattr(args, "init", "") else (weight_dir / "best.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
        arch = model_registry.infer_arch(ckpt)
        spec = model_registry.get_backbone(arch)
        heads = list(checkpoint_heads(ckpt))
        race_critic_cfg = model_registry.infer_critic_config(ckpt)
        policy = model_registry.build_policy(arch, heads=heads, **race_critic_cfg).to(device)
        policy.load_state_dict(ckpt["policy"], strict=True)
        if spec.is_foundation:
            policy.obs_schema = OBS_SCHEMA_NATIVE if _resolve_use_native_obs(spec, args, ckpt) else OBS_SCHEMA_BRIDGE
        if not int(getattr(args, "window", 0) or 0):
            args.window = int(ckpt_args.get("window") or spec.default_window)
        if getattr(args, "min_repress_ticks", None) is None:
            _ckpt_mrt = ckpt_args.get("min_repress_ticks")
            args.min_repress_ticks = int(spec.min_repress_ticks if _ckpt_mrt is None else _ckpt_mrt)
        policy.eval()
        ksv_out = Path(args.ksv) if getattr(args, "ksv", "") else None
        traj_out = Path(args.trajectory) if getattr(args, "trajectory", "") else None
        trace_out = Path(args.critic_trace) if getattr(args, "critic_trace", "") else (ksv_out.with_name(ksv_out.stem + "-critic-trace.json") if ksv_out is not None else None)
        ckpt_state = ckpt.get("state") if isinstance(ckpt.get("state"), dict) else {}
        race_ret_std = 1.0 if (spec.is_foundation or race_critic_cfg["critic_loss"] == "hl_gauss_popart") else math.sqrt(max(float(ckpt_state.get("ret_var", 1.0)), 1e-8))
        outcome, sec, prog, did = _eval_one_target(
            policy, spec, entries[0], device, args,
            ksv_path=ksv_out, traj_path=traj_out, trace_path=trace_out, driver_name=str(getattr(args, "ksv_name", "AI") or "AI"),
            ret_std=race_ret_std,
        )
        if trace_out is not None and trace_out.is_file():
            print(f"RESULT critic_trace={trace_out} critic_report={trace_out.with_suffix('.html')}", flush=True)
        print(f"RESULT map={entries[0]['track']} laps={entries[0]['laps']} deterministic: outcome={outcome} time={sec:.2f} s progress={prog:.0f} m {did}", flush=True)
        return

    # Resolve critic loss config (HL-Gauss / PopArt HL-Gauss supported on non-foundation backbones)
    from pro_model import (
        default_hl_gauss_support,
        format_popart_log,
        is_hl_gauss_loss,
        is_popart_hl_gauss_loss,
        popart_diagnostics,
        resolve_popart_reset,
    )
    _req_critic_loss = str(getattr(args, "critic_loss", "mse") or "mse")
    _def_vmin, _def_vmax = default_hl_gauss_support(_req_critic_loss)
    _raw_vmin = getattr(args, "critic_vmin", None)
    _raw_vmax = getattr(args, "critic_vmax", None)
    critic_cfg = {
        "critic_loss": _req_critic_loss,
        "critic_bins": int(getattr(args, "critic_bins", 51) or 51),
        "critic_vmin": float(_def_vmin if _raw_vmin is None else _raw_vmin),
        "critic_vmax": float(_def_vmax if _raw_vmax is None else _raw_vmax),
        "critic_sigma_ratio": float(getattr(args, "critic_sigma_ratio", 0.75)),
    }
    if spec.is_foundation and is_hl_gauss_loss(critic_cfg["critic_loss"]):
        raise ValueError("foundation 아키텍처는 현재 PopArt MSE 크리틱만 지원합니다.")

    lora_cfg: lora_mod.LoRAConfig | None = None
    lora_info: dict | None = None
    resumed_state: dict | None = None
    resume_arg = str(getattr(args, "resume", "") or "").strip()
    resume_path: Path | None = None
    if resume_arg:
        if resume_arg in ("auto", "last", "1", "true"):
            cand_lora = weight_dir / "last_lora.pt"
            cand_full = weight_dir / "last.pt"
            resume_path = cand_lora if (train_mode == "lora" and cand_lora.is_file()) else (cand_full if cand_full.is_file() else None)
        else:
            p = Path(resume_arg)
            if not p.is_file():
                raise FileNotFoundError(f"이어서 학습할 가중치 파일을 찾을 수 없습니다: {resume_arg}")
            resume_path = p

    r_ckpt_preloaded = None
    if train_mode == "lora" and base_ckpt is not None:
        critic_cfg = model_registry.infer_critic_config(base_ckpt)
    elif train_mode != "lora" and resume_path is not None:
        r_ckpt_preloaded = torch.load(resume_path, map_location="cpu", weights_only=False)
        _check_resume_repeat(r_ckpt_preloaded, args.repeat)
        critic_cfg = model_registry.infer_critic_config(r_ckpt_preloaded)
    args.critic_loss = critic_cfg["critic_loss"]
    args.critic_bins = critic_cfg["critic_bins"]
    args.critic_vmin = critic_cfg["critic_vmin"]
    args.critic_vmax = critic_cfg["critic_vmax"]
    args.critic_sigma_ratio = critic_cfg["critic_sigma_ratio"]

    if resume_path is None:
        for stale_pat in ("*-critic-trace.json", "*-critic-trace.html"):
            for stale_p in records_path.glob(stale_pat):
                try:
                    stale_p.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            (out_dir / "critic_history.jsonl").unlink(missing_ok=True)
        except OSError:
            pass

    # Build policy and optionally load base weights + inject LoRA
    policy = model_registry.build_policy(arch, heads=heads, **critic_cfg).to(device)

    base_sha256 = ""
    raw_warmup_arg = int(getattr(args, "lora_warmup_rounds", -1))
    lora_warmup_rounds = (2 if spec.is_foundation else 0) if raw_warmup_arg < 0 else max(0, raw_warmup_arg)
    lora_lr = float(getattr(args, "lora_lr", 5e-4) or 5e-4)
    base_lr = float(getattr(args, "lr", 3e-4) or 3e-4)

    if train_mode == "lora":
        assert base_ckpt is not None
        base_sha256 = lora_mod.compute_state_dict_sha256(base_ckpt["policy"])
        if list(checkpoint_heads(base_ckpt)) != heads:
            heads = list(checkpoint_heads(base_ckpt))
            policy = model_registry.build_policy(arch, heads=heads, **critic_cfg).to(device)
        policy.load_state_dict(base_ckpt["policy"], strict=True)
        raw_scope = str(getattr(args, "lora_scope", "") or "").strip()
        chosen_scope = raw_scope or ("foundation_track" if spec.is_foundation else "actor_only")
        args.lora_scope = chosen_scope
        lora_cfg = lora_mod.LoRAConfig(
            rank=int(getattr(args, "lora_rank", 16)),
            alpha=float(getattr(args, "lora_alpha", 32.0)),
            dropout=float(getattr(args, "lora_dropout", 0.0)),
            scope=chosen_scope,
        ).validate()
        lora_info = lora_mod.inject_lora(policy, lora_cfg)
        if spec.is_foundation and getattr(policy, "critic", None) is not None and resume_path is None:
            policy.critic.reset_domain_count()
        if resume_path is not None:
            r_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            _check_resume_repeat(r_ckpt, args.repeat)
            if "lora_tensors" in r_ckpt:
                lora_mod.load_lora_state(policy, r_ckpt)
                resumed_state = (r_ckpt.get("base_meta") or {}).get("state")
            elif isinstance(r_ckpt.get("state"), dict):
                resumed_state = r_ckpt["state"]
        start_rounds = int((resumed_state or {}).get("rounds", 0))
        if spec.is_foundation:
            init_phase = "warmup" if start_rounds < lora_warmup_rounds else "adapt"
            lora_mod.set_foundation_lora_phase(policy, init_phase)
            optim = _make_adamw(
                policy.build_optimizer_param_groups(lora_lr, weight_decay=1e-4),
                device,
                lr=lora_lr,
                eps=1e-5,
            )
        else:
            optim = _make_adamw(lora_mod.trainable_parameters(policy), device, lr=lora_lr, eps=1e-5, weight_decay=1e-4)
    else:
        if spec.is_foundation and hasattr(policy, "set_critic_stem_grad_scale"):
            policy.set_critic_stem_grad_scale(float(getattr(args, "critic_stem_grad_scale", 0.25)))
        if resume_path is not None:
            r_ckpt = r_ckpt_preloaded if r_ckpt_preloaded is not None else torch.load(resume_path, map_location="cpu", weights_only=False)
            policy.load_state_dict(r_ckpt["policy"], strict=True)
            param_groups = (
                policy.build_optimizer_param_groups(base_lr, weight_decay=1e-4)
                if spec.is_foundation and hasattr(policy, "build_optimizer_param_groups")
                else policy.parameters()
            )
            optim = _make_adamw(param_groups, device, lr=base_lr, eps=1e-5, weight_decay=1e-4)
            if isinstance(r_ckpt.get("optim"), dict):
                try:
                    optim.load_state_dict(r_ckpt["optim"])
                    _restore_adamw_fused(optim, device)
                except Exception:
                    pass
            resumed_state = r_ckpt.get("state") if isinstance(r_ckpt.get("state"), dict) else None
        else:
            if getattr(args, "init", ""):
                init_path, _ = _resolve_base_checkpoint("", args.init, models_dir=models_dir)
                init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
                popart_reset = "keep"
                req_popart_reset = str(getattr(args, "critic_popart_reset", "auto") or "auto")
                if not spec.is_foundation and is_popart_hl_gauss_loss(critic_cfg["critic_loss"]):
                    popart_reset, popart_reasons = resolve_popart_reset(
                        req_popart_reset, init_ckpt.get("args"), vars(args)
                    )
                    if popart_reset != "keep" or (req_popart_reset == "keep" and popart_reasons):
                        if req_popart_reset == "auto":
                            reason_tag = f"auto: {', '.join(popart_reasons)}"
                        elif popart_reasons:
                            reason_tag = f"manual ({req_popart_reset}), diff: {', '.join(popart_reasons)}"
                        else:
                            reason_tag = "manual"
                        print(f"PopArt reset (mode={popart_reset}, reason={reason_tag})", flush=True)
                critic_reinit = _load_unified_weights(
                    policy,
                    init_ckpt["policy"],
                    allow_critic_mismatch=not spec.is_foundation,
                    popart_reset=popart_reset,
                )
                if critic_reinit:
                    print(f"critic head re-initialized for --critic-loss {critic_cfg['critic_loss']} (actor and critic body weights preserved)", flush=True)
            param_groups = (
                policy.build_optimizer_param_groups(base_lr, weight_decay=1e-4)
                if spec.is_foundation and hasattr(policy, "build_optimizer_param_groups")
                else policy.parameters()
            )
            optim = _make_adamw(param_groups, device, lr=base_lr, eps=1e-5, weight_decay=1e-4)

    # Resolve key repress cooldown ticks (None -> inherit checkpoint or backbone default; 0 -> unlimited like mlp_82)
    raw_mrt = getattr(args, "min_repress_ticks", None)
    if raw_mrt is not None:
        args.min_repress_ticks = max(0, int(raw_mrt))
    else:
        _mrt_hint = base_ckpt or (r_ckpt if "r_ckpt" in locals() else None)
        _mrt_hint_args = _mrt_hint.get("args") if isinstance(_mrt_hint, dict) and isinstance(_mrt_hint.get("args"), dict) else {}
        _hint_mrt = _mrt_hint_args.get("min_repress_ticks")
        args.min_repress_ticks = max(0, int(spec.min_repress_ticks if _hint_mrt is None else _hint_mrt))

    # Resolve backend (Warp GPU or Node CPU) and Foundation sensor mode
    schema_hint_ckpt = base_ckpt
    if schema_hint_ckpt is None and resume_path is not None:
        schema_hint_ckpt = r_ckpt if "r_ckpt" in locals() else None
    elif schema_hint_ckpt is None and getattr(args, "init", "") and "init_ckpt" in locals():
        schema_hint_ckpt = init_ckpt
    use_native_obs = _resolve_use_native_obs(spec, args, schema_hint_ckpt)
    if spec.is_foundation:
        policy.obs_schema = OBS_SCHEMA_NATIVE if use_native_obs else OBS_SCHEMA_BRIDGE

    try:
        resolved_backend = warp_backend.resolve_env_backend(
            str(getattr(args, "env_backend", "auto")), device=device, racing=False,
        )
    except ValueError:
        resolved_backend = "node"
    use_warp = resolved_backend == "warp"
    _gae_gpu = _load_compute_gae_gpu() if (use_warp and device.type == "cuda") else None
    _wp_trunc_mod, _trunc_k_i32, _trunc_k_i64 = (
        _load_trunc_append_kernels() if (use_warp and device.type == "cuda") else (None, None, None)
    )

    sc_raw = str(getattr(args, "shortcut_start", "") or "").strip()
    sc_prob = float(getattr(args, "shortcut_start_prob", 0.0) or 0.0)
    if not (0.0 <= sc_prob <= 1.0):
        raise SystemExit(f"--shortcut-start-prob must be within [0, 1] (got {sc_prob})")
    sc_cfg = None
    if sc_raw and sc_prob > 0.0:
        if not use_warp:
            raise SystemExit("--shortcut-start requires Warp GPU backend")
        for _entry in entries:
            sc_cfg = shortcut_start.load_shortcut_start(sc_raw, expected_track=_entry["track"])
        print(shortcut_start.summary_line(sc_cfg, sc_prob), flush=True)

    total_envs = int(args.workers) * int(args.envs)
    if use_warp and total_envs < 64 and not any(f in sys.argv for f in ("--envs", "--workers")):
        total_envs = 256
    pool = CohortEnvPool(
        entries=entries,
        total_envs=total_envs,
        max_active_slots=int(getattr(args, "max_active_slots", 4)),
        use_warp=use_warp,
        device=device,
        args=args,
        spec=spec,
        use_native_obs=use_native_obs,
        shortcut_start_cfg=sc_cfg,
        shortcut_start_prob=sc_prob if sc_cfg is not None else 0.0,
        shortcut_target_progress=bool(getattr(args, "shortcut_target_progress", False)),
    )

    # Write config.json, cohort_spec.json, and initial manifest.json
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), "utf-8")
    (out_dir / "cohort_spec.json").write_text(json.dumps(cohort, indent=2, ensure_ascii=False), "utf-8")
    cohort_summary = {
        "totalEntries": cohort["totalEntries"],
        "tracksCount": cohort["tracksCount"],
        "kartsCount": cohort["kartsCount"],
        "buildsCount": cohort["buildsCount"],
        "petsCount": cohort["petsCount"],
    }
    manifest_base = {
        "name": name,
        "kind": train_mode,
        "arch": arch,
        "baseModel": base_name if train_mode == "lora" else None,
        "loraConfig": lora_cfg.to_dict() if lora_cfg is not None else None,
        "loraRank": lora_cfg.rank if lora_cfg is not None else None,
        "loraScope": lora_cfg.scope if lora_cfg is not None else None,
        "loraStats": {k: v for k, v in (lora_info or {}).items() if k != "adapted_modules"} if lora_info else None,
        "map": entries[0]["track"],
        "kart": int(entries[0]["kart"]),
        "build": str(entries[0].get("build") or ""),
        "pet": int(entries[0].get("pet") or 0),
        "cohortSummary": cohort_summary,
        "linkReward": float(getattr(args, "link_reward", 0.0)),
        "linkRewardAnneal": bool(getattr(args, "link_reward_anneal", False)),
        "linkMinKmh": float(getattr(args, "link_min_kmh", 180.0)),
        "modelDir": model_store.rel_display(weight_dir),
        "outputDir": model_store.rel_display(out_dir),
    }
    model_store.write_manifest(weight_dir, manifest_base)

    B, T, D = pool.total, int(args.rollout), pool.obs_dim
    hint_args = (
        schema_hint_ckpt.get("args")
        if isinstance(schema_hint_ckpt, dict) and isinstance(schema_hint_ckpt.get("args"), dict)
        else {}
    )
    window_len = int(getattr(args, "window", 0) or hint_args.get("window") or spec.default_window)
    gamma = float(getattr(args, "gamma", None) or 0.997)
    ret_acc_gamma = 0.9992 if spec.twin_critic else gamma
    is_popart_hl = is_popart_hl_gauss_loss(critic_cfg["critic_loss"])
    critic_popart_beta = float(getattr(args, "critic_popart_beta", 0.005) or 0.005)
    raw_freeze_rounds = int(getattr(args, "ret_var_freeze_rounds", -1))
    if raw_freeze_rounds < 0:
        ret_var_freeze_rounds = 0 if (spec.is_foundation or is_popart_hl) else (5 if (critic_cfg["critic_loss"] == "hl_gauss" or spec.twin_critic) else 0)
    else:
        ret_var_freeze_rounds = raw_freeze_rounds
    ret_std_fixed = float(getattr(args, "ret_std_fixed", 0.0) or 0.0)
    lam = float(getattr(args, "lam", None) or 0.95)
    clip = float(getattr(args, "clip", 0.2))
    entropy_coef = float(getattr(args, "entropy", 0.01))
    vf_coef = float(getattr(args, "vf_coef", 0.5))
    split_grad_clip = bool(getattr(args, "split_grad_clip", False))
    epochs = int(getattr(args, "epochs", 4))
    minibatch = max(32, min(int(getattr(args, "minibatch", 4096)), B * T))
    eval_every = max(1, int(getattr(args, "eval_every", 10)))
    max_rounds = int(getattr(args, "max_rounds", 0) or 0)
    rotate_every = max(1, int(getattr(args, "rotate_every", 5)))
    eval_targets_n = max(1, min(len(entries), int(getattr(args, "eval_targets", 4))))

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    tee_handle = None
    if not base.PACKED:
        tee_handle = (out_dir / "log.txt").open("a", encoding="utf-8")
        sys.stdout = _TeeStream(orig_stdout, tee_handle)  # type: ignore[assignment]
        sys.stderr = _TeeStream(orig_stderr, tee_handle)  # type: ignore[assignment]

    print(
        f"UNIFIED_TRAIN mode={train_mode} arch={arch} backend={resolved_backend} "
        f"targets={len(entries)} activeSlots={len(pool.slots)} envs={B} rollout={T} obsDim={D} "
        f"criticLoss={critic_cfg['critic_loss']}"
        + (
            f"(bins={critic_cfg['critic_bins']},vmin={critic_cfg['critic_vmin']:g},vmax={critic_cfg['critic_vmax']:g}"
            + (f",popartBeta={critic_popart_beta:g})" if is_popart_hl else ")")
            if is_hl_gauss_loss(critic_cfg['critic_loss']) else ""
        )
        + f" vfCoef={vf_coef:g} splitClip={int(split_grad_clip)} minRepressTicks={int(args.min_repress_ticks)} "
        + (
            f"linkReward={float(getattr(args, 'link_reward', 0.0)):g}"
            f"(minKmh={float(getattr(args, 'link_min_kmh', 180.0)):g}"
            f"{',anneal' if getattr(args, 'link_reward_anneal', False) else ''}) "
            if float(getattr(args, "link_reward", 0.0)) > 0.0 else ""
        )
        + (
            f"parity={getattr(args, 'warp_parity', 'fast')} fastLidar={int(bool(getattr(args, 'fast_lidar', False)))} "
            f"physicsRayMode={0 if bool(getattr(args, 'fast_physics_rays', False)) else 1} "
            if use_warp else ""
        )
        + f"modelDir={model_store.rel_display(weight_dir)} outputDir={model_store.rel_display(out_dir)}"
        + (f" base={base_name} loraRank={lora_cfg.rank} trainable={lora_info['trainable_params']}/{lora_info['total_params']}" if lora_cfg and lora_info else ""),
        flush=True,
    )

    csv_path = out_dir / "progress.csv"
    new_csv = not csv_path.exists()
    csv_file = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if new_csv:
        csv_writer.writerow([
            "round", "decisions", "hours", "fps", "episode_m_per_s", "episode_m", "fell", "stalled",
            "entropy", "kl", "value_loss", "race_outcome", "race_s", "race_m", "best_s",
        ])
    metrics_path = out_dir / "metrics.jsonl"
    critic_history_path = out_dir / "critic_history.jsonl"
    if resume_path is not None:
        run_source = "resume"
        init_name: str | None = None
    elif getattr(args, "init", ""):
        run_source = "init"
        init_name = Path(str(args.init)).name
    else:
        run_source = "fresh"
        init_name = None

    state: dict[str, Any] = {
        "steps": 0,
        "rounds": 0,
        "best": None,
        "farthest_m": 0.0,
        "ret_var": 1.0,
        "ret_count": 1e-4,
        "ret_var_frozen": False,
        "base_sha256": base_sha256,
        "reward_protocol": "legacy_scalar_pbrs" if spec.is_foundation else "standard",
    }
    if isinstance(resumed_state, dict):
        for k in ("steps", "rounds", "best", "farthest_m", "ret_var", "ret_count", "ret_var_frozen"):
            if k in resumed_state:
                state[k] = resumed_state[k]
        print(f"RESUMED from {resume_path} at round={state['rounds']} steps={state['steps']} best={state['best']}", flush=True)
    if not spec.is_foundation and ret_std_fixed > 0.0:
        state["ret_var"] = max(1e-4, ret_std_fixed * ret_std_fixed)
        state["ret_var_frozen"] = True
        print(f"RET_STD locked to fixed value: {ret_std_fixed:.4f} (ret_var={state['ret_var']:.4f})", flush=True)
    started = time.time()
    deadline = started + float(args.hours) * 3600.0 if float(args.hours) > 0 else float("inf")

    def _effective_deadline() -> float:
        nonlocal deadline
        for candidate in (out_dir / "extend-hours.json", weight_dir / "extend-hours.json"):
            if not candidate.exists():
                continue
            try:
                req = json.loads(candidate.read_text("utf-8"))
                target_h = float(req.get("hours", 0))
            except (OSError, ValueError, TypeError):
                continue
            if target_h > float(args.hours) + 1e-6:
                args.hours = target_h
                deadline = started + float(args.hours) * 3600.0
                print(f"EXTEND training duration updated to {float(args.hours):.2f} h", flush=True)
        return deadline

    obs = pool.reset_all()
    if (
        spec.is_foundation
        and train_mode != "lora"
        and resume_path is None
        and not getattr(args, "init", "")
        and hasattr(policy, "veh_normalizer")
        and not bool(policy.veh_normalizer.fitted.item())
    ):
        veh_samples = None
        if use_native_obs and obs.shape[-1] == 9464:
            veh_samples = obs[:, 123:207]
        elif bool(pool.veh_present.any()):
            veh_samples = pool.veh_phys[pool.veh_present]
        if veh_samples is not None:
            uniq_n = torch.unique(torch.round(veh_samples.detach().float().cpu() * 1e6), dim=0).shape[0]
            if uniq_n >= 2:
                policy.veh_normalizer.fit_deduplicated(veh_samples)
    f_hist = SingleFrameHistoryBuffer(B, window=window_len, device=device) if spec.is_foundation else None
    hist = HistoryWindowBuffer(B, window=window_len, device=device) if (spec.uses_window and not spec.is_foundation) else None
    if f_hist is not None:
        win, hvalid = f_hist.reset_all(obs)
    elif hist is not None:
        win, hvalid = hist.reset_all(obs), None
    else:
        win, hvalid = None, None
    rec_hidden = policy.init_hidden(B, device) if spec.uses_recurrent else None
    returns_acc = torch.zeros(B, dtype=torch.float64, device=device)
    update_norm = (not spec.is_foundation) and ((train_mode != "lora") or bool(getattr(args, "lora_update_norm", False)))
    eval_cursor = 0
    live_progress = base.LiveProgressReporter(out_dir)
    live_progress.update(
        phase="init", phase_label="환경 초기화", batch_size=T * B, minibatch=minibatch,
        envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"],
        done_ops=0, total_ops=1, unit="step", force=True,
    )

    def _stop_requested() -> bool:
        return (weight_dir / "STOP").exists() or (out_dir / "STOP").exists()

    rollout_buf_key = None
    trunc_buf_key = None
    trunc_cap = 0
    trunc_cap_override = 0
    trunc_obs_q = trunc_t_q = trunc_b_q = trunc_cnt = None
    trunc_obs_q_wp = trunc_t_q_wp = trunc_b_q_wp = trunc_cnt_wp = None
    obs_buf = ep_start_buf = act_buf = logp_buf = rew_buf = done_buf = val_buf = trunc_buf = h0_buf = None

    try:
        while not _stop_requested() and time.time() < _effective_deadline():
            if max_rounds > 0 and state["rounds"] >= max_rounds:
                break
            round_start = time.time()
            if spec.is_foundation and train_mode == "lora":
                desired_phase = "warmup" if state["rounds"] < lora_warmup_rounds else "adapt"
                if getattr(policy, "_lora_phase", "") != desired_phase:
                    lora_mod.set_foundation_lora_phase(policy, desired_phase)
                    optim = _make_adamw(
                        policy.build_optimizer_param_groups(lora_lr, weight_decay=1e-4),
                        device,
                        lr=lora_lr,
                        eps=1e-5,
                    )

            if pool.can_rotate() and state["rounds"] > 0 and state["rounds"] % rotate_every == 0:
                pool.rotation += 1
                pool.load_active_slots(seed_offset=pool.rotation)
                B = pool.total
                obs = pool.reset_all()
                f_hist = SingleFrameHistoryBuffer(B, window=window_len, device=device) if spec.is_foundation else None
                hist = HistoryWindowBuffer(B, window=window_len, device=device) if (spec.uses_window and not spec.is_foundation) else None
                if f_hist is not None:
                    win, hvalid = f_hist.reset_all(obs)
                elif hist is not None:
                    win, hvalid = hist.reset_all(obs), None
                else:
                    win, hvalid = None, None
                rec_hidden = policy.init_hidden(B, device) if spec.uses_recurrent else None
                returns_acc = torch.zeros(B, dtype=torch.float64, device=device)

            base_link_reward = float(getattr(args, "link_reward", 0.0))
            link_reward_anneal = bool(getattr(args, "link_reward_anneal", False))
            cur_link_reward = _compute_annealed_link_reward(
                base_link_reward,
                link_reward_anneal,
                int(state["rounds"]),
                max_rounds,
                max(0.0, (time.time() - started) / 3600.0),
                float(getattr(args, "hours", 0.0)),
            )
            if link_reward_anneal and base_link_reward > 0.0:
                pool.update_reward_weights(link_reward=cur_link_reward)

            if f_hist is not None:
                f_hist.begin_rollout(T)

            # Reconstruct Pro sliding windows on-the-fly per PPO minibatch instead of materializing
            # a full (T, B, window_len, 53) buffer (which would allocate 53 GiB at T*B=16M, K=16).
            use_pro_win_gather = bool(spec.uses_window and not spec.is_foundation and hist is not None)
            win_prefix = (
                hist.buf[:, :-1, :].transpose(0, 1).contiguous().clone()
                if (use_pro_win_gather and window_len > 1)
                else None
            )
            cur_ep_start = (
                torch.full((B,), -(window_len - 1), dtype=torch.int32, device=device)
                if use_pro_win_gather
                else None
            )

            use_bf16 = bool(getattr(args, "bf16", False)) and device.type == "cuda"
            is_foundation_xl = spec.is_foundation and ("xl" in str(getattr(spec, "name", arch)).lower())
            rec_chunk_len = math.gcd(T, 32) if spec.uses_recurrent else 1
            if spec.uses_recurrent and rec_chunk_len <= 0:
                rec_chunk_len = 1
            rec_num_chunks_t = (T // rec_chunk_len) if spec.uses_recurrent else 0

            # Reuse rollout buffers across rounds; reallocate only when shape/mode/device changes
            # (e.g. pool.can_rotate() changes B), clearing stale flat/GAE/seq views first to avoid overlap.
            val_shape = (T, B, 2) if spec.twin_critic else (T, B)
            desired_buf_key = (T, B, D, val_shape, use_pro_win_gather, spec.uses_recurrent, rec_num_chunks_t, device)
            if rollout_buf_key != desired_buf_key:
                obs_buf = ep_start_buf = act_buf = logp_buf = rew_buf = done_buf = val_buf = trunc_buf = h0_buf = None
                flat_obs = flat_act = flat_logp = flat_adv = flat_ret = flat_ret_target = None
                adv = ret = adv_s = ret_s = adv_l = ret_l = None
                seq_obs = seq_act = seq_logp = seq_done = seq_adv = seq_ret = seq_h0 = None
                obs_buf = torch.empty((T, B, D), dtype=torch.float32, device=device)
                ep_start_buf = torch.empty((T, B), dtype=torch.int32, device=device) if use_pro_win_gather else None
                act_buf = torch.empty((T, B, 5), dtype=torch.int64, device=device)
                logp_buf = torch.empty((T, B), dtype=torch.float32, device=device)
                rew_buf = torch.empty((T, B), dtype=torch.float32, device=device)
                done_buf = torch.empty((T, B), dtype=torch.float32, device=device)
                val_buf = torch.empty(val_shape, dtype=torch.float32, device=device)
                trunc_buf = torch.zeros_like(val_buf)
                h0_buf = (
                    torch.zeros(
                        (rec_num_chunks_t, 2, B, int(spec.recurrent_hidden_dim)),
                        dtype=torch.float32,
                        device=device,
                    )
                    if spec.uses_recurrent
                    else None
                )
                rollout_buf_key = desired_buf_key
            else:
                trunc_buf.zero_()

            use_deferred_trunc = (
                (not spec.is_foundation)
                and (not spec.uses_recurrent)
                and (not spec.uses_window)
                and (device.type == "cuda")
                and (_wp_trunc_mod is not None)
                and (_trunc_k_i32 is not None)
                and (_trunc_k_i64 is not None)
            )
            if use_deferred_trunc:
                ep_steps_est = max(1, int(getattr(args, "episode_steps", 0) or T))
                desired_trunc_cap = min(
                    T * B,
                    max(trunc_cap_override, B * max(1, (T + ep_steps_est - 1) // ep_steps_est)),
                )
                desired_trunc_key = (desired_trunc_cap, D, device)
                if trunc_buf_key != desired_trunc_key:
                    trunc_obs_q = torch.empty((desired_trunc_cap, D), dtype=torch.float32, device=device)
                    trunc_t_q = torch.empty((desired_trunc_cap,), dtype=torch.int32, device=device)
                    trunc_b_q = torch.empty((desired_trunc_cap,), dtype=torch.int32, device=device)
                    trunc_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
                    trunc_obs_q_wp = _wp_trunc_mod.from_torch(trunc_obs_q, requires_grad=False)
                    trunc_t_q_wp = _wp_trunc_mod.from_torch(trunc_t_q, requires_grad=False)
                    trunc_b_q_wp = _wp_trunc_mod.from_torch(trunc_b_q, requires_grad=False)
                    trunc_cnt_wp = _wp_trunc_mod.from_torch(trunc_cnt, requires_grad=False)
                    trunc_cap = desired_trunc_cap
                    trunc_buf_key = desired_trunc_key
                else:
                    trunc_cnt.zero_()

            if spec.is_foundation:
                max_infer_chunk = 512 if is_foundation_xl else 1024
                max_train_micro = 256 if is_foundation_xl else 512
            elif spec.uses_window or spec.uses_recurrent:
                max_infer_chunk = 32768
                max_train_micro = 16384
            else:
                max_infer_chunk = 262144
                # Cap MLP/ResMLP microbatch to 131072 so large rollouts with HL-Gauss
                # (bins=51..255) stay comfortably below ~15 GiB reserved on 32 GiB GPUs
                # while keeping RTX 5090 fwd+bwd throughput within ~2-4% of 262144.
                max_train_micro = 131072

            def _act_foundation_chunked(
                obs_in: torch.Tensor,
                win_in: torch.Tensor | None,
                veh_phys_in: torch.Tensor | None,
                veh_present_in: torch.Tensor | None,
                hvalid_in: torch.Tensor | None,
            ):
                n_in = obs_in.shape[0]
                if n_in <= max_infer_chunk:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        a_c, lp_c, v_c = policy.act(
                            obs_in,
                            win_in,
                            deterministic=False,
                            veh_phys=veh_phys_in,
                            veh_present=veh_present_in,
                            history_valid_frame=hvalid_in,
                        )
                    return a_c, lp_c.float(), v_c.float()
                acts, logps, vals = [], [], []
                for s0 in range(0, n_in, max_infer_chunk):
                    s1 = min(n_in, s0 + max_infer_chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        a_c, lp_c, v_c = policy.act(
                            obs_in[s0:s1],
                            win_in[s0:s1] if win_in is not None else None,
                            deterministic=False,
                            veh_phys=veh_phys_in[s0:s1] if veh_phys_in is not None else None,
                            veh_present=veh_present_in[s0:s1] if veh_present_in is not None else None,
                            history_valid_frame=hvalid_in[s0:s1] if hvalid_in is not None else None,
                        )
                    acts.append(a_c)
                    logps.append(lp_c.float())
                    vals.append(v_c.float())
                return torch.cat(acts, dim=0), torch.cat(logps, dim=0), torch.cat(vals, dim=0)

            def _value_foundation_chunked(
                obs_in: torch.Tensor,
                win_in: torch.Tensor | None,
                veh_phys_in: torch.Tensor | None,
                veh_present_in: torch.Tensor | None,
                hvalid_in: torch.Tensor | None,
            ):
                n_in = obs_in.shape[0]
                if n_in <= max_infer_chunk:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_c = policy.value(
                            obs_in,
                            win_in,
                            veh_phys=veh_phys_in,
                            veh_present=veh_present_in,
                            history_valid_frame=hvalid_in,
                        )
                    return v_c.float()
                vals = []
                for s0 in range(0, n_in, max_infer_chunk):
                    s1 = min(n_in, s0 + max_infer_chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_c = policy.value(
                            obs_in[s0:s1],
                            win_in[s0:s1] if win_in is not None else None,
                            veh_phys=veh_phys_in[s0:s1] if veh_phys_in is not None else None,
                            veh_present=veh_present_in[s0:s1] if veh_present_in is not None else None,
                            history_valid_frame=hvalid_in[s0:s1] if hvalid_in is not None else None,
                        )
                    vals.append(v_c.float())
                return torch.cat(vals, dim=0)

            def _act_pro_chunked(obs_in: torch.Tensor, win_in: torch.Tensor):
                n_in = obs_in.shape[0]
                if n_in <= max_infer_chunk:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        return policy.act(obs_in, win_in, deterministic=False)
                acts, logps, vals = [], [], []
                for s0 in range(0, n_in, max_infer_chunk):
                    s1 = min(n_in, s0 + max_infer_chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        a_c, lp_c, v_c = policy.act(obs_in[s0:s1], win_in[s0:s1], deterministic=False)
                    acts.append(a_c)
                    logps.append(lp_c)
                    vals.append(v_c)
                return torch.cat(acts, dim=0), torch.cat(logps, dim=0), torch.cat(vals, dim=0)

            def _value_pro_chunked(obs_in: torch.Tensor, win_in: torch.Tensor):
                n_in = obs_in.shape[0]
                if n_in <= max_infer_chunk:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_c = policy.value(obs_in, win_in)
                    return v_c.float()
                vals = []
                for s0 in range(0, n_in, max_infer_chunk):
                    s1 = min(n_in, s0 + max_infer_chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_c = policy.value(obs_in[s0:s1], win_in[s0:s1])
                    vals.append(v_c.float())
                return torch.cat(vals, dim=0)

            def _act_recurrent_chunked(obs_in: torch.Tensor, h_in: torch.Tensor):
                n_in = obs_in.shape[0]
                if n_in <= max_infer_chunk:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        a_c, lp_c, v_c, nh_c = policy.act_step(obs_in, h_in, deterministic=False)
                    return a_c, lp_c.float(), v_c.float(), nh_c.float()
                acts, logps, vals, nhs = [], [], [], []
                for s0 in range(0, n_in, max_infer_chunk):
                    s1 = min(n_in, s0 + max_infer_chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        a_c, lp_c, v_c, nh_c = policy.act_step(obs_in[s0:s1], h_in[:, s0:s1, :], deterministic=False)
                    acts.append(a_c)
                    logps.append(lp_c.float())
                    vals.append(v_c.float())
                    nhs.append(nh_c.float())
                return torch.cat(acts, dim=0), torch.cat(logps, dim=0), torch.cat(vals, dim=0), torch.cat(nhs, dim=1)

            def _value_recurrent_chunked(obs_in: torch.Tensor, h_in: torch.Tensor):
                n_in = obs_in.shape[0]
                if n_in <= max_infer_chunk:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_c = policy.value_step(obs_in, h_in)
                    return v_c.float()
                vals = []
                for s0 in range(0, n_in, max_infer_chunk):
                    s1 = min(n_in, s0 + max_infer_chunk)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_c = policy.value_step(obs_in[s0:s1], h_in[:, s0:s1, :])
                    vals.append(v_c.float())
                return torch.cat(vals, dim=0)

            ep_m, ep_s, outcomes = [], [], [0] * 6
            policy.eval()
            if hasattr(policy, "precompute_obs_inv_std"):
                policy.precompute_obs_inv_std()
            wp_trunc_dev = f"cuda:{device.index or 0}" if use_deferred_trunc else ""
            wp_trunc_stream = (
                _wp_trunc_mod.stream_from_torch(torch.cuda.current_stream(device))
                if use_deferred_trunc
                else None
            )
            live_progress.update(
                phase="rollout", phase_label="모델 훈련 (롤아웃 수집)", batch_size=T * B, minibatch=minibatch,
                envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"] + 1,
                done_ops=0, total_ops=T, unit="step", force=True,
            )
            for t in range(T):
                obs_buf[t] = obs
                if h0_buf is not None and rec_hidden is not None and (t % rec_chunk_len == 0):
                    h0_buf[t // rec_chunk_len] = rec_hidden
                if f_hist is not None:
                    win, hvalid = f_hist.record_step(t)
                elif ep_start_buf is not None and cur_ep_start is not None:
                    ep_start_buf[t] = cur_ep_start
                next_rec_hidden = None
                with torch.no_grad():
                    if spec.is_foundation:
                        act, logp, val = _act_foundation_chunked(
                            obs,
                            win,
                            pool.veh_phys,
                            pool.veh_present,
                            hvalid,
                        )
                    elif spec.uses_recurrent and rec_hidden is not None:
                        act, logp, val, next_rec_hidden = _act_recurrent_chunked(obs, rec_hidden)
                    elif spec.uses_window:
                        act, logp, val = _act_pro_chunked(obs, win)
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            act, logp, val = policy.act(obs, deterministic=False)
                        logp = logp.float()
                        val = val.float()
                act_buf[t] = act
                logp_buf[t] = logp
                val_buf[t] = val

                nxt_obs, rew, done, final_obs, summaries = pool.step_all(act)
                for s in summaries:
                    if 0 <= s["outcome"] < 6:
                        outcomes[s["outcome"]] += 1
                    ep_m.append(s["progress"])
                    ep_s.append(s["steps"] * args.repeat * base.TICK_S)

                if spec.is_foundation or is_popart_hl:
                    # PopArt normalizes original-unit targets directly; remove legacy variance scaling & [-10, 10] clip
                    rew_buf[t] = rew
                else:
                    returns_acc = returns_acc * ret_acc_gamma + rew.to(torch.float64)
                    if not state.get("ret_var_frozen", False):
                        if ret_var_freeze_rounds > 0 and state["rounds"] >= ret_var_freeze_rounds:
                            state["ret_var_frozen"] = True
                            print(
                                f"RET_STD frozen at round={state['rounds']} "
                                f"ret_std={math.sqrt(state['ret_var']):.4f} (gamma={ret_acc_gamma:g})",
                                flush=True,
                            )
                        else:
                            batch_var = float(returns_acc.var(unbiased=False).item())
                            if math.isfinite(batch_var):
                                batch_n = float(B)
                                total_c = state["ret_count"] + batch_n
                                state["ret_var"] = max(1e-4, (state["ret_var"] * state["ret_count"] + batch_var * batch_n) / total_c)
                                state["ret_count"] = total_c
                    scale = math.sqrt(state["ret_var"]) + 1e-8
                    rew_buf[t] = (rew / scale).clamp(-10.0, 10.0)
                    returns_acc = torch.where(done != 0, torch.zeros_like(returns_acc), returns_acc)
                done_buf[t] = (done != 0).to(torch.float32)

                if (
                    use_deferred_trunc
                    and trunc_obs_q_wp is not None
                    and trunc_t_q_wp is not None
                    and trunc_b_q_wp is not None
                    and trunc_cnt_wp is not None
                    and final_obs.is_cuda
                    and final_obs.dtype == torch.float32
                    and final_obs.is_contiguous()
                    and done.is_cuda
                    and done.is_contiguous()
                    and done.dtype in (torch.int32, torch.int64)
                ):
                    k_trunc = _trunc_k_i32 if done.dtype == torch.int32 else _trunc_k_i64
                    _wp_trunc_mod.launch(
                        k_trunc,
                        dim=B,
                        inputs=[
                            _wp_trunc_mod.from_torch(done, requires_grad=False),
                            _wp_trunc_mod.from_torch(final_obs, requires_grad=False),
                            int(t),
                            int(B),
                            int(D),
                            int(trunc_cap),
                            trunc_obs_q_wp,
                            trunc_t_q_wp,
                            trunc_b_q_wp,
                            trunc_cnt_wp,
                        ],
                        device=wp_trunc_dev,
                        stream=wp_trunc_stream,
                    )
                else:
                    trunc_mask = done == 2
                    if trunc_mask.any():
                        with torch.no_grad():
                            if spec.is_foundation and f_hist is not None:
                                f_win, f_valid = f_hist.build_final_window(final_obs[trunc_mask], env_mask=trunc_mask)
                                bval = _value_foundation_chunked(
                                    final_obs[trunc_mask],
                                    f_win,
                                    pool.veh_phys[trunc_mask],
                                    pool.veh_present[trunc_mask],
                                    f_valid,
                                )
                            elif spec.uses_recurrent and next_rec_hidden is not None:
                                bval = _value_recurrent_chunked(final_obs[trunc_mask], next_rec_hidden[:, trunc_mask, :])
                            elif spec.uses_window and hist is not None and win is not None:
                                f_dyn = final_obs[trunc_mask].to(device).index_select(-1, hist.dyn_idx)
                                f_win = torch.cat([win[trunc_mask, 1:, :], f_dyn.unsqueeze(1)], dim=1)
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                    if hasattr(policy, "value"):
                                        bval = policy.value(final_obs[trunc_mask], f_win)
                                    else:
                                        _, _, bval = policy.act(final_obs[trunc_mask], f_win, deterministic=False)
                                bval = bval.float()
                            else:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                    if hasattr(policy, "value"):
                                        bval = policy.value(final_obs[trunc_mask])
                                    else:
                                        _, _, bval = policy.act(final_obs[trunc_mask], deterministic=False)
                                bval = bval.float()
                            trunc_buf[t, trunc_mask] = bval

                obs = nxt_obs
                if spec.uses_recurrent and next_rec_hidden is not None:
                    rec_hidden = torch.where(
                        (done != 0).view(1, -1, 1),
                        torch.zeros_like(next_rec_hidden),
                        next_rec_hidden,
                    )
                if cur_ep_start is not None:
                    cur_ep_start = torch.where(done != 0, torch.full_like(cur_ep_start, t + 1), cur_ep_start)
                if f_hist is not None:
                    win, hvalid = f_hist.step(obs, done)
                elif hist is not None:
                    win = hist.step(obs, done)
                live_progress.update(
                    phase="rollout", phase_label="모델 훈련 (롤아웃 수집)", batch_size=T * B, minibatch=minibatch,
                    envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"] + 1,
                    done_ops=t + 1, total_ops=T, unit="step", force=(t + 1 == T),
                )

            if use_deferred_trunc and trunc_cnt is not None and trunc_obs_q is not None and trunc_t_q is not None and trunc_b_q is not None:
                n_trunc_raw = int(trunc_cnt.item())
                if n_trunc_raw > 0:
                    if n_trunc_raw > trunc_cap:
                        print(
                            f"[WARN] deferred trunc queue overflow ({n_trunc_raw} > {trunc_cap}); "
                            f"clamping to {trunc_cap} and expanding next round",
                            flush=True,
                        )
                        trunc_cap_override = min(T * B, max(trunc_cap * 2, n_trunc_raw))
                    n_trunc = min(n_trunc_raw, trunc_cap)
                    t_q = trunc_t_q[:n_trunc].long()
                    b_q = trunc_b_q[:n_trunc].long()
                    obs_q = trunc_obs_q[:n_trunc]
                    with torch.no_grad():
                        if n_trunc <= max_infer_chunk:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                if hasattr(policy, "value"):
                                    bval_all = policy.value(obs_q)
                                else:
                                    _, _, bval_all = policy.act(obs_q, deterministic=False)
                            bval_all = bval_all.float()
                        else:
                            bvals = []
                            for s0 in range(0, n_trunc, max_infer_chunk):
                                s1 = min(n_trunc, s0 + max_infer_chunk)
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                    if hasattr(policy, "value"):
                                        bv = policy.value(obs_q[s0:s1])
                                    else:
                                        _, _, bv = policy.act(obs_q[s0:s1], deterministic=False)
                                bvals.append(bv.float())
                            bval_all = torch.cat(bvals, dim=0)
                        trunc_buf[t_q, b_q] = bval_all

            with torch.no_grad():
                if spec.is_foundation:
                    last_val = _value_foundation_chunked(
                        obs,
                        win,
                        pool.veh_phys,
                        pool.veh_present,
                        hvalid,
                    )
                elif spec.uses_recurrent and rec_hidden is not None:
                    last_val = _value_recurrent_chunked(obs, rec_hidden)
                elif spec.uses_window:
                    if hasattr(policy, "value"):
                        last_val = _value_pro_chunked(obs, win)
                    else:
                        _, _, last_val = _act_pro_chunked(obs, win)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if hasattr(policy, "value"):
                            last_val = policy.value(obs)
                        else:
                            _, _, last_val = policy.act(obs, deterministic=False)
                    last_val = last_val.float()

            if spec.twin_critic:
                if _gae_gpu is not None and rew_buf.is_cuda:
                    adv_s, ret_s = _gae_gpu(rew_buf, done_buf, val_buf[..., 0], last_val[..., 0], 0.995, 0.95, trunc_boot=trunc_buf[..., 0])
                    adv_l, ret_l = _gae_gpu(rew_buf, done_buf, val_buf[..., 1], last_val[..., 1], 0.9992, 0.98, trunc_boot=trunc_buf[..., 1])
                else:
                    adv_s, ret_s = _compute_gae_single(rew_buf, done_buf, val_buf[..., 0], last_val[..., 0], trunc_buf[..., 0], 0.995, 0.95)
                    adv_l, ret_l = _compute_gae_single(rew_buf, done_buf, val_buf[..., 1], last_val[..., 1], trunc_buf[..., 1], 0.9992, 0.98)
                if spec.is_foundation:
                    # Consensus spec: Actor optimizes purely standardized Long-Head GAE (gamma_L=0.9992, lam_L=0.98)
                    adv = (adv_l - adv_l.mean()) / (adv_l.std() + 1e-8)
                else:
                    adv = 0.35 * ((adv_s - adv_s.mean()) / (adv_s.std() + 1e-8)) + 0.65 * ((adv_l - adv_l.mean()) / (adv_l.std() + 1e-8))
                ret = torch.stack([ret_s, ret_l], dim=-1)
            else:
                if _gae_gpu is not None and rew_buf.is_cuda:
                    adv, ret = _gae_gpu(rew_buf, done_buf, val_buf, last_val, gamma, lam, trunc_boot=trunc_buf)
                else:
                    adv, ret = _compute_gae_single(rew_buf, done_buf, val_buf, last_val, trunc_buf, gamma, lam)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            flat_obs = obs_buf.reshape(-1, D)
            win_offsets = (
                torch.arange(-(window_len - 1), 1, device=device, dtype=torch.int32).unsqueeze(0)
                if use_pro_win_gather
                else None
            )

            def _gather_pro_windows(mb_idx: torch.Tensor) -> torch.Tensor:
                t_idx = torch.div(mb_idx, B, rounding_mode="floor")
                b_idx = mb_idx % B
                if window_len <= 1:
                    return obs_buf[t_idx, b_idx].index_select(-1, hist.dyn_idx).unsqueeze(1)
                ep_s = ep_start_buf[t_idx, b_idx].unsqueeze(1)
                src_t = torch.maximum(t_idx.to(torch.int32).unsqueeze(1) + win_offsets, ep_s)
                b_exp = b_idx.unsqueeze(1).expand(-1, window_len)
                obs_part = obs_buf[src_t.clamp_min(0).long(), b_exp].index_select(-1, hist.dyn_idx)
                if win_prefix is None:
                    return obs_part
                pre_t = (src_t + (window_len - 1)).clamp(0, window_len - 2).long()
                pre_part = win_prefix[pre_t, b_exp]
                return torch.where((src_t >= 0).unsqueeze(-1), obs_part, pre_part)
            flat_act = act_buf.reshape(-1, 5)
            flat_logp = logp_buf.reshape(-1)
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1, 2) if spec.twin_critic else ret.reshape(-1)
            N = flat_obs.shape[0]

            if spec.is_foundation and getattr(policy, "critic", None) is not None:
                # Rescale PopArt head ONCE after original-unit targets are finalized, before PPO epoch 0
                policy.critic.update_popart(flat_ret, optim=optim)
                flat_ret_target = policy.critic.normalize_target(flat_ret)
            elif is_popart_hl and hasattr(policy, "update_critic_popart"):
                popart_clip_rate = policy.update_critic_popart(flat_ret, beta=critic_popart_beta)
                flat_ret_target = flat_ret
            else:
                flat_ret_target = flat_ret

            has_eval_tuple = hasattr(policy, "evaluate_with_critic_tuple")
            has_eval_logits = hasattr(policy, "evaluate_with_critic_logits")
            has_critic_loss_fn = hasattr(policy, "critic_loss_from_logits")
            can_prenorm_obs = (
                (not spec.uses_window)
                and (not spec.uses_recurrent)
                and (not spec.is_foundation)
                and getattr(policy, "dyn_obs_slots", 0) == 0
                and (has_eval_tuple or has_eval_logits)
                and hasattr(policy, "norm_obs_inplace")
                and (
                    (not update_norm)
                    or (hasattr(policy, "compute_norm_batch_stats") and hasattr(policy, "commit_norm_batch_stats"))
                )
            )
            pending_norm_stats = None
            if can_prenorm_obs:
                if update_norm:
                    pending_norm_stats = policy.compute_norm_batch_stats(flat_obs)
                policy.norm_obs_inplace(obs_buf)
            split_actor_params, split_critic_params = (
                _split_actor_critic_params(policy)
                if (split_grad_clip and train_mode != "lora")
                else ([], [])
            )
            clip_params = (
                list(lora_mod.trainable_parameters(policy))
                if train_mode == "lora"
                else list(policy.parameters())
            ) if not (split_grad_clip and train_mode != "lora") else []

            policy.train()
            kls, v_losses, entropies = [], [], []
            stop_early = False
            is_foundation_warmup = spec.is_foundation and getattr(policy, "_lora_phase", "") == "warmup"
            update_label = "가중치 갱신 (워밍업)" if is_foundation_warmup else "가중치 갱신 (PPO)"
            mb_per_epoch = max(1, (N + minibatch - 1) // minibatch)
            mb_total = max(1, epochs * mb_per_epoch)
            mb_done = 0
            live_progress.update(
                phase="update", phase_label=update_label, batch_size=N, minibatch=minibatch,
                envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"] + 1,
                done_ops=0, total_ops=mb_total, unit="minibatch", force=True,
            )
            if spec.uses_recurrent and h0_buf is not None:
                # Sequence-chunked PPO update preserving temporal order & exact episode resets
                seq_obs = obs_buf.view(rec_num_chunks_t, rec_chunk_len, B, D).permute(0, 2, 1, 3).reshape(-1, rec_chunk_len, D)
                seq_act = act_buf.view(rec_num_chunks_t, rec_chunk_len, B, 5).permute(0, 2, 1, 3).reshape(-1, rec_chunk_len, 5)
                seq_logp = logp_buf.view(rec_num_chunks_t, rec_chunk_len, B).permute(0, 2, 1).reshape(-1, rec_chunk_len)
                seq_done = done_buf.view(rec_num_chunks_t, rec_chunk_len, B).permute(0, 2, 1).reshape(-1, rec_chunk_len)
                seq_adv = adv.view(rec_num_chunks_t, rec_chunk_len, B).permute(0, 2, 1).reshape(-1, rec_chunk_len)
                seq_ret = (
                    ret.view(rec_num_chunks_t, rec_chunk_len, B, 2).permute(0, 2, 1, 3).reshape(-1, rec_chunk_len, 2)
                    if spec.twin_critic
                    else ret.view(rec_num_chunks_t, rec_chunk_len, B).permute(0, 2, 1).reshape(-1, rec_chunk_len)
                )
                seq_h0 = h0_buf.permute(0, 2, 1, 3).reshape(-1, 2, int(spec.recurrent_hidden_dim))
                n_chunks = int(seq_obs.shape[0])
                mb_chunks = max(1, minibatch // rec_chunk_len)
                micro_chunks = max(1, max_train_micro // rec_chunk_len)
                mb_per_epoch = max(1, (n_chunks + mb_chunks - 1) // mb_chunks)
                mb_total = max(1, epochs * mb_per_epoch)
                max_kl_limit = float(getattr(args, "max_kl", 0.03))
                for _ in range(epochs):
                    perm_c = torch.randperm(n_chunks, device=device)
                    for start_c in range(0, n_chunks, mb_chunks):
                        idx_c = perm_c[start_c : start_c + mb_chunks]
                        mb_c_len = int(idx_c.numel())
                        optim.zero_grad(set_to_none=True)
                        kl_acc_t = torch.zeros((), dtype=torch.float64, device=device)
                        vloss_acc_t = torch.zeros((), dtype=torch.float64, device=device)
                        ent_acc_t = torch.zeros((), dtype=torch.float64, device=device)
                        loss_finite_t = torch.ones((), dtype=torch.bool, device=device)
                        for c_start in range(0, mb_c_len, micro_chunks):
                            c_idx = idx_c[c_start : c_start + micro_chunks]
                            c_w = float(c_idx.numel()) / float(mb_c_len)
                            c_h0 = seq_h0[c_idx].transpose(0, 1).contiguous()
                            use_rec_logits = hasattr(policy, "evaluate_seq_with_critic_logits") and has_critic_loss_fn
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                if use_rec_logits:
                                    new_logp, ent, val = policy.evaluate_seq_with_critic_logits(
                                        seq_obs[c_idx], seq_act[c_idx], c_h0, seq_done[c_idx]
                                    )
                                else:
                                    new_logp, ent, val = policy.evaluate_seq(
                                        seq_obs[c_idx], seq_act[c_idx], c_h0, seq_done[c_idx]
                                    )
                            new_logp_f = new_logp.float().reshape(-1)
                            ent_f = ent.float().reshape(-1)
                            ent_mean = ent_f.mean()
                            old_logp_f = seq_logp[c_idx].reshape(-1)
                            mb_adv_f = seq_adv[c_idx].reshape(-1)
                            mb_ret_f = seq_ret[c_idx].reshape(-1, 2) if spec.twin_critic else seq_ret[c_idx].reshape(-1)
                            log_ratio = (new_logp_f - old_logp_f).clamp(-20.0, 20.0)
                            ratio = log_ratio.exp()
                            kl = ((ratio - 1.0) - log_ratio).mean()
                            pg_loss = -torch.min(
                                ratio * mb_adv_f, ratio.clamp(1.0 - clip, 1.0 + clip) * mb_adv_f
                            ).mean()
                            if use_rec_logits:
                                if is_hl_gauss_loss(getattr(policy, "critic_loss", "mse")):
                                    bins = int(getattr(policy, "critic_bins", 51))
                                    val_f = val.float().reshape(-1, 2, bins) if spec.twin_critic else val.float().reshape(-1, bins)
                                else:
                                    val_f = val.float().reshape(-1, 2) if spec.twin_critic else val.float().reshape(-1)
                                v_loss = policy.critic_loss_from_logits(val_f, mb_ret_f)
                            else:
                                val_f = val.float().reshape(-1, 2) if spec.twin_critic else val.float().reshape(-1)
                                v_loss = 0.5 * (val_f - mb_ret_f).pow(2).mean()
                            loss = pg_loss + vf_coef * v_loss - entropy_coef * ent_mean
                            loss_finite_t = loss_finite_t & torch.isfinite(loss.detach())
                            (loss * c_w).backward()
                            kl_acc_t = kl_acc_t + kl.detach().to(torch.float64) * c_w
                            vloss_acc_t = vloss_acc_t + v_loss.detach().to(torch.float64) * c_w
                            ent_acc_t = ent_acc_t + ent_mean.detach().to(torch.float64) * c_w
                        stats_vec = torch.stack([kl_acc_t, vloss_acc_t, ent_acc_t, loss_finite_t.to(torch.float64)]).cpu().tolist()
                        kl_acc, vloss_acc, ent_acc, loss_ok = stats_vec[0], stats_vec[1], stats_vec[2], (stats_vec[3] > 0.5)
                        if not loss_ok:
                            optim.zero_grad(set_to_none=True)
                            print(f"[WARN] non-finite loss skipped (recurrent round={state['rounds'] + 1})", flush=True)
                            continue
                        if max_kl_limit > 0 and kl_acc > max_kl_limit * 1.5:
                            optim.zero_grad(set_to_none=True)
                            stop_early = True
                            break
                        if split_grad_clip and train_mode != "lora":
                            fin_t = None
                            if split_actor_params:
                                g_act = nn.utils.clip_grad_norm_(split_actor_params, 0.5)
                                fin_t = torch.isfinite(g_act)
                            if split_critic_params:
                                g_crit = nn.utils.clip_grad_norm_(split_critic_params, 0.5)
                                fin_crit = torch.isfinite(g_crit)
                                fin_t = fin_crit if fin_t is None else (fin_t & fin_crit)
                            grads_finite = True if fin_t is None else bool(fin_t.item())
                        else:
                            g_all = nn.utils.clip_grad_norm_(clip_params, 0.5)
                            grads_finite = bool(torch.isfinite(g_all).item())
                        if not grads_finite:
                            optim.zero_grad(set_to_none=True)
                            print(f"[WARN] non-finite gradient skipped (recurrent round={state['rounds'] + 1})", flush=True)
                            continue
                        optim.step()
                        kls.append(kl_acc)
                        v_losses.append(vloss_acc)
                        entropies.append(ent_acc)
                        mb_done += 1
                        live_progress.update(
                            phase="update", phase_label=update_label, batch_size=N, minibatch=minibatch,
                            envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"] + 1,
                            done_ops=mb_done, total_ops=mb_total, unit="minibatch", force=(mb_done >= mb_total),
                        )
                    if stop_early:
                        break
            else:
                for _ in range(epochs):
                    perm = torch.randperm(N, device=device)
                    for start in range(0, N, minibatch):
                        idx = perm[start : start + minibatch]
                        mb_len = int(idx.numel())
                        if spec.is_foundation and f_hist is not None and is_foundation_warmup:
                            optim.zero_grad(set_to_none=True)
                            vloss_acc = 0.0
                            for c_start in range(0, mb_len, max_train_micro):
                                c_idx = idx[c_start : c_start + max_train_micro]
                                c_w = float(c_idx.numel()) / float(mb_len)
                                env_idx = c_idx % B
                                mb_win, mb_hvalid = f_hist.gather_windows(c_idx)
                                fobs_mb = policy._coerce_obs(
                                    flat_obs[c_idx],
                                    mb_win,
                                    veh_phys=pool.veh_phys[env_idx],
                                    veh_present=pool.veh_present[env_idx],
                                    history_valid_frame=mb_hvalid,
                                )
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                    with torch.no_grad():
                                        tok_mb, tok_valid_mb, z_mb, _ = policy.actor.encode_tokens(fobs_mb, policy.veh_normalizer)
                                    val_norm = policy.critic.forward_normalized(tok_mb.detach(), tok_valid_mb, z_mb.detach())
                                v_loss = (val_norm.float() - flat_ret_target[c_idx]).pow(2).mean()
                                if not torch.isfinite(v_loss):
                                    vloss_acc = float("nan")
                                    break
                                (0.5 * v_loss * c_w).backward()
                                vloss_acc += float(v_loss.item()) * c_w
                            g_fw = nn.utils.clip_grad_norm_(lora_mod.trainable_parameters(policy), 0.5)
                            if not math.isfinite(vloss_acc) or not bool(torch.isfinite(g_fw).item()):
                                optim.zero_grad(set_to_none=True)
                                print(f"[WARN] non-finite warmup step skipped (round={state['rounds'] + 1})", flush=True)
                                continue
                            optim.step()
                            kls.append(0.0)
                            v_losses.append(vloss_acc)
                            entropies.append(0.0)
                            mb_done += 1
                            live_progress.update(
                                phase="update", phase_label=update_label, batch_size=N, minibatch=minibatch,
                                envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"] + 1,
                                done_ops=mb_done, total_ops=mb_total, unit="minibatch", force=(mb_done >= mb_total),
                            )
                            continue

                        # Automatic microbatch gradient accumulation: mathematically identical to full
                        # minibatch update while capping GPU activation VRAM on large minibatches.
                        optim.zero_grad(set_to_none=True)
                        kl_acc_t = torch.zeros((), dtype=torch.float64, device=device)
                        vloss_acc_t = torch.zeros((), dtype=torch.float64, device=device)
                        ent_acc_t = torch.zeros((), dtype=torch.float64, device=device)
                        loss_finite_t = torch.ones((), dtype=torch.bool, device=device)
                        max_kl_limit = float(getattr(args, "max_kl", 0.03))
                        for c_start in range(0, mb_len, max_train_micro):
                            c_idx = idx[c_start : c_start + max_train_micro]
                            c_w = float(c_idx.numel()) / float(mb_len)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                if spec.is_foundation and f_hist is not None:
                                    env_idx = c_idx % B
                                    mb_win, mb_hvalid = f_hist.gather_windows(c_idx)
                                    new_logp, ent, val = policy.evaluate(
                                        flat_obs[c_idx],
                                        mb_win,
                                        flat_act[c_idx],
                                        veh_phys=pool.veh_phys[env_idx],
                                        veh_present=pool.veh_present[env_idx],
                                        history_valid_frame=mb_hvalid,
                                        return_normalized_value=True,
                                    )
                                elif spec.uses_window and use_pro_win_gather:
                                    mb_win = _gather_pro_windows(c_idx)
                                    if has_eval_logits:
                                        new_logp, ent, val = policy.evaluate_with_critic_logits(flat_obs[c_idx], mb_win, flat_act[c_idx])
                                    else:
                                        new_logp, ent, val = policy.evaluate(flat_obs[c_idx], mb_win, flat_act[c_idx])
                                else:
                                    if has_eval_tuple:
                                        new_logp, ent, val = policy.evaluate_with_critic_tuple(
                                            flat_obs[c_idx], flat_act[c_idx], obs_already_normed=can_prenorm_obs
                                        )
                                    elif has_eval_logits:
                                        if can_prenorm_obs:
                                            new_logp, ent, val = policy.evaluate_with_critic_logits(
                                                flat_obs[c_idx], flat_act[c_idx], obs_already_normed=True
                                            )
                                        else:
                                            new_logp, ent, val = policy.evaluate_with_critic_logits(
                                                flat_obs[c_idx], flat_act[c_idx]
                                            )
                                    else:
                                        new_logp, ent, val = policy.evaluate(flat_obs[c_idx], flat_act[c_idx])
                            new_logp = new_logp.float()
                            ent = ent.float()
                            ent_mean = ent.mean()
                            if not isinstance(val, tuple):
                                val = val.float()
                            log_ratio = (new_logp - flat_logp[c_idx]).clamp(-20.0, 20.0)
                            ratio = log_ratio.exp()
                            kl = ((ratio - 1.0) - log_ratio).mean()
                            mb_adv = flat_adv[c_idx]
                            pg_loss = -torch.min(ratio * mb_adv, ratio.clamp(1.0 - clip, 1.0 + clip) * mb_adv).mean()
                            if spec.is_foundation:
                                v_loss = (val - flat_ret_target[c_idx]).pow(2).mean()
                            elif has_critic_loss_fn:
                                v_loss = policy.critic_loss_from_logits(val, flat_ret_target[c_idx])
                            else:
                                v_loss = 0.5 * (val - flat_ret_target[c_idx]).pow(2).mean()
                            loss = pg_loss + vf_coef * v_loss - entropy_coef * ent_mean
                            loss_finite_t = loss_finite_t & torch.isfinite(loss.detach())
                            (loss * c_w).backward()
                            kl_acc_t = kl_acc_t + kl.detach().to(torch.float64) * c_w
                            vloss_acc_t = vloss_acc_t + v_loss.detach().to(torch.float64) * c_w
                            ent_acc_t = ent_acc_t + ent_mean.detach().to(torch.float64) * c_w
                        stats_vec = torch.stack([kl_acc_t, vloss_acc_t, ent_acc_t, loss_finite_t.to(torch.float64)]).cpu().tolist()
                        kl_acc, vloss_acc, ent_acc, loss_ok = stats_vec[0], stats_vec[1], stats_vec[2], (stats_vec[3] > 0.5)
                        if not loss_ok:
                            optim.zero_grad(set_to_none=True)
                            print(f"[WARN] non-finite loss skipped (round={state['rounds'] + 1})", flush=True)
                            continue
                        if max_kl_limit > 0 and kl_acc > max_kl_limit * 1.5:
                            optim.zero_grad(set_to_none=True)
                            stop_early = True
                            break
                        if split_grad_clip and train_mode != "lora" and not spec.is_foundation:
                            fin_t = None
                            if split_actor_params:
                                g_act = nn.utils.clip_grad_norm_(split_actor_params, 0.5)
                                fin_t = torch.isfinite(g_act)
                            if split_critic_params:
                                g_crit = nn.utils.clip_grad_norm_(split_critic_params, 0.5)
                                fin_crit = torch.isfinite(g_crit)
                                fin_t = fin_crit if fin_t is None else (fin_t & fin_crit)
                            grads_finite = True if fin_t is None else bool(fin_t.item())
                        else:
                            g_all = nn.utils.clip_grad_norm_(
                                lora_mod.trainable_parameters(policy) if train_mode == "lora" else (clip_params or policy.parameters()), 0.5
                            )
                            grads_finite = bool(torch.isfinite(g_all).item())
                        if not grads_finite:
                            optim.zero_grad(set_to_none=True)
                            print(f"[WARN] non-finite gradient skipped (round={state['rounds'] + 1})", flush=True)
                            continue
                        optim.step()
                        kls.append(kl_acc)
                        v_losses.append(vloss_acc)
                        entropies.append(ent_acc)
                        mb_done += 1
                        live_progress.update(
                            phase="update", phase_label=update_label, batch_size=N, minibatch=minibatch,
                            envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"] + 1,
                            done_ops=mb_done, total_ops=mb_total, unit="minibatch", force=(mb_done >= mb_total),
                        )
                    if stop_early:
                        break

                # P0 fix: update running observation statistics AFTER PPO epochs so epoch-0 ratio == 1.0
            if can_prenorm_obs:
                if update_norm:
                    policy.commit_norm_batch_stats(pending_norm_stats)
                pending_norm_stats = None
            elif update_norm:
                policy.update_norm(obs_buf.reshape(-1, D))
            flat_obs = flat_act = flat_logp = flat_adv = flat_ret = flat_ret_target = None
            adv = ret = adv_s = ret_s = adv_l = ret_l = None
            seq_obs = seq_act = seq_logp = seq_done = seq_adv = seq_ret = seq_h0 = None

            state["steps"] += T * B
            state["rounds"] += 1
            round_s = max(1e-6, time.time() - round_start)
            fps = T * B / round_s
            hours = (time.time() - started) / 3600.0
            if pool.use_warp:
                w_stats = pool.drain_round_stats()
                ep_count = int(w_stats["ep_count"])
                ep_m_sum = float(w_stats["ep_m_sum"])
                ep_s_sum = float(w_stats["ep_s_sum"])
                ep_links_sum = w_stats.get("ep_links_sum")
                sc_episodes = int(w_stats.get("sc_episodes", 0))
                sc_passed = int(w_stats.get("sc_passed", 0))
                sc_early_fail = int(w_stats.get("sc_early_fail", 0))
                for oi in range(min(6, len(w_stats["outcomes"]))):
                    outcomes[oi] += int(w_stats["outcomes"][oi])
            else:
                ep_count = len(ep_m)
                ep_m_sum = float(np.sum(ep_m)) if ep_m else 0.0
                ep_s_sum = float(np.sum(ep_s)) if ep_s else 0.0
                ep_links_sum = None
                sc_episodes = 0
                sc_passed = 0
                sc_early_fail = 0
            ep_links_mean = (float(ep_links_sum) / ep_count) if (ep_links_sum is not None and ep_count > 0) else None
            mean_ep_m = ep_m_sum / ep_count if ep_count > 0 else 0.0
            speed = ep_m_sum / max(ep_s_sum, 1e-6) if ep_count > 0 else 0.0
            episodes = max(1, ep_count)
            avg_ent = float(np.mean(entropies)) if entropies else 0.0
            avg_kl = float(np.mean(kls)) if kls else 0.0
            avg_vl = float(np.mean(v_losses)) if v_losses else 0.0

            row = [
                state["rounds"], state["steps"], f"{hours:.3f}", f"{fps:.0f}", f"{speed:.2f}", f"{mean_ep_m:.0f}",
                f"{outcomes[2] / episodes:.2f}", f"{(outcomes[3] + outcomes[4]) / episodes:.2f}",
                f"{avg_ent:.3f}", f"{avg_kl:.4f}", f"{avg_vl:.4f}",
            ]
            line = (
                f"round {state['rounds']:4d} decisions={state['steps'] / 1e6:6.2f}M fps={fps:6.0f} "
                f"speed={speed * 3.6:5.1f} km/h episode={mean_ep_m:5.0f} m entropy={avg_ent:.2f} kl={avg_kl:.4f}"
            )
            if ep_links_mean is not None:
                line += f" ep_links={ep_links_mean:.2f}"
            if link_reward_anneal and base_link_reward > 0.0:
                line += f" link_r={cur_link_reward:.3f}"
            if is_popart_hl:
                line += format_popart_log(policy, clip_rate=locals().get("popart_clip_rate"))
            if sc_episodes > 0:
                line += f" sc={sc_passed}/{sc_episodes}({100.0 * sc_passed / sc_episodes:.1f}%) ef={sc_early_fail}"

            if state["rounds"] % eval_every == 0 or (max_rounds > 0 and state["rounds"] == max_rounds):
                _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "last")
                shutil.copyfile(weight_dir / "last.pt", weight_dir / "eval.pt")
                policy.eval()
                if len(entries) == 1:
                    live_progress.update(
                        phase="eval", phase_label="모델 평가", batch_size=T * B, minibatch=minibatch,
                        envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"],
                        done_ops=0, total_ops=1, unit="eval", force=True,
                    )
                    pending_ksv = records_path / f".pending-{state['rounds']}.ksv"
                    pending_traj = records_path / f".pending-{state['rounds']}-fingering.json"
                    latest_trace = records_path / "latest-critic-trace.json"
                    eval_ret_std = 1.0 if (spec.is_foundation or is_popart_hl) else math.sqrt(max(float(state.get("ret_var", 1.0)), 1e-8))
                    _popart_diag = popart_diagnostics(policy, clip_rate=locals().get("popart_clip_rate")) if is_popart_hl else None
                    _h_extra = {
                        "round": state["rounds"],
                        "hours": round(hours, 4),
                        "steps": state["steps"],
                        "source": run_source,
                        **({"init": init_name} if init_name else {}),
                        "mode": train_mode,
                        "target": entries[0]["key"],
                        "prev_best": state["best"],
                        **({"popart_batch": _popart_diag} if _popart_diag else {}),
                    }
                    outcome, sec, prog, did = _eval_one_target(
                        policy, spec, entries[0], device, args,
                        ksv_path=pending_ksv, traj_path=pending_traj, trace_path=latest_trace, driver_name=f"R{state['rounds']}", round_num=state["rounds"],
                        ret_std=eval_ret_std,
                        history_path=critic_history_path,
                        history_extra=_h_extra,
                    )
                    improved = outcome == "finished" and (state["best"] is None or sec < state["best"])
                    if improved:
                        state["best"] = sec
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "best")
                        if pending_ksv.is_file():
                            final_ksv = records_path / f"{state['rounds']:05d}-{sec:.3f}s.ksv"
                            pending_ksv.replace(final_ksv)
                            shutil.copyfile(final_ksv, out_dir / "best.ksv")
                        if pending_traj.is_file():
                            final_traj = records_path / f"{state['rounds']:05d}-{sec:.3f}s-fingering.json"
                            pending_traj.replace(final_traj)
                            shutil.copyfile(final_traj, out_dir / "best_fingering.json")
                        if latest_trace.is_file():
                            best_trace_stem = f"{state['rounds']:05d}-{sec:.3f}s-critic-trace"
                            shutil.copyfile(latest_trace, records_path / f"{best_trace_stem}.json")
                            if latest_trace.with_suffix(".html").is_file():
                                shutil.copyfile(latest_trace.with_suffix(".html"), records_path / f"{best_trace_stem}.html")
                    else:
                        pending_ksv.unlink(missing_ok=True)
                        pending_traj.unlink(missing_ok=True)
                    if prog > state.get("farthest_m", 0.0):
                        state["farthest_m"] = prog
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "farthest")
                    live_progress.update(
                        phase="eval", phase_label="모델 평가 완료", batch_size=T * B, minibatch=minibatch,
                        envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"],
                        done_ops=1, total_ops=1, unit="eval", force=True,
                    )
                    row += [outcome, f"{sec:.2f}", f"{prog:.0f}", state["best"] or ""]
                    eval_links = _extract_links(did)
                    line += f"\nRACE round={state['rounds']} hours={hours:.2f} {outcome} {sec:.2f} s ({prog:.0f} m) {did} | best={state['best']}"
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps({
                            "round": state["rounds"], "hours": round(hours, 4), "mode": train_mode,
                            "target": entries[0]["key"], "outcome": outcome, "seconds": round(sec, 3),
                            "progress": round(prog, 1), "best": state["best"],
                            **({"links": eval_links} if eval_links is not None else {}),
                            **({"ep_links": round(ep_links_mean, 3)} if ep_links_mean is not None else {}),
                            **({"link_reward": round(cur_link_reward, 6)} if base_link_reward > 0.0 else {}),
                            **({"popart": _popart_diag} if _popart_diag else {}),
                        }, ensure_ascii=False) + "\n")
                else:
                    eval_batch = [entries[(eval_cursor + i) % len(entries)] for i in range(eval_targets_n)]
                    eval_cursor += eval_targets_n
                    per_target = []
                    live_progress.update(
                        phase="eval", phase_label="모델 평가", batch_size=T * B, minibatch=minibatch,
                        envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"],
                        done_ops=0, total_ops=len(eval_batch), unit="target", force=True,
                    )
                    for eval_idx, tgt in enumerate(eval_batch, start=1):
                        out_t, sec_t, prog_t, did_t = _eval_one_target(policy, spec, tgt, device, args)
                        live_progress.update(
                            phase="eval", phase_label="모델 평가", batch_size=T * B, minibatch=minibatch,
                            envs=B, rollout_steps=T, epochs=epochs, round_num=state["rounds"],
                            done_ops=eval_idx, total_ops=len(eval_batch), unit="target", force=(eval_idx == len(eval_batch)),
                        )
                        links_t = _extract_links(did_t)
                        per_target.append({"key": tgt["key"], "track": tgt["track"], "kart": tgt["kart"], "pet": tgt.get("pet", 0),
                                           "outcome": out_t, "seconds": round(sec_t, 3), "progress": round(prog_t, 1),
                                           **({"links": links_t} if links_t is not None else {})})
                        line += f"\nEVAL_TARGET {tgt['track']} k{tgt['kart']} pet={tgt.get('pet', 0)} {out_t} {sec_t:.2f} s ({prog_t:.0f} m)" + (f" links={links_t}" if links_t is not None else "")
                    finished_list = [r for r in per_target if r["outcome"] == "finished"]
                    mean_prog = float(np.mean([r["progress"] for r in per_target]))
                    all_fin = len(finished_list) == len(per_target)
                    summary_outcome = "finished" if all_fin else "truncated"
                    summary_sec = float(np.mean([r["seconds"] for r in finished_list])) if finished_list else float(np.mean([r["seconds"] for r in per_target]))
                    improved = (all_fin and (state["best"] is None or summary_sec < state["best"])) or (
                        state["best"] is None and mean_prog > state.get("farthest_m", 0.0)
                    )
                    if all_fin and (state["best"] is None or summary_sec < state["best"]):
                        state["best"] = round(summary_sec, 3)
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "best")
                    elif mean_prog > state.get("farthest_m", 0.0):
                        state["farthest_m"] = mean_prog
                        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "farthest")
                        if not (weight_dir / "best.pt").is_file():
                            _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "best")
                    links_list = [r["links"] for r in per_target if isinstance(r.get("links"), int)]
                    summary_links = int(round(float(np.mean(links_list)))) if len(links_list) == len(per_target) and links_list else None
                    row += [summary_outcome, f"{summary_sec:.2f}", f"{mean_prog:.0f}", state["best"] or ""]
                    line += (
                        f"\nRACE round={state['rounds']} hours={hours:.2f} {summary_outcome} {summary_sec:.2f} s "
                        f"({mean_prog:.0f} m) finish_rate={len(finished_list)}/{len(per_target)}"
                        + (f" links={summary_links}" if summary_links is not None else "")
                        + f" | best={state['best']}"
                    )
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps({
                            "round": state["rounds"], "hours": round(hours, 4), "mode": train_mode,
                            "finishRate": len(finished_list) / len(per_target), "meanProgress": round(mean_prog, 1),
                            "best": state["best"], "targets": per_target,
                            **({"links": summary_links} if summary_links is not None else {}),
                            **({"ep_links": round(ep_links_mean, 3)} if ep_links_mean is not None else {}),
                            **({"link_reward": round(cur_link_reward, 6)} if base_link_reward > 0.0 else {}),
                        }, ensure_ascii=False) + "\n")

                model_store.write_manifest(weight_dir, {
                    **manifest_base,
                    "rounds": state["rounds"],
                    "steps": state["steps"],
                    "bestSeconds": state["best"],
                    "farthestM": round(float(state.get("farthest_m", 0.0)), 1),
                })
            else:
                row += ["", "", "", state["best"] or ""]

            csv_writer.writerow(row)
            csv_file.flush()
            print(line, flush=True)
    finally:
        _save_checkpoints(policy, optim, state, args, heads, arch, train_mode, base_name, lora_cfg, weight_dir, "last")
        model_store.write_manifest(weight_dir, {
            **manifest_base,
            "rounds": state["rounds"],
            "steps": state["steps"],
            "bestSeconds": state["best"],
        })
        csv_file.close()
        pool.close()
        print(f"RESULT stopped after {state['steps']} decisions, {state['rounds']} rounds, best race {state['best']} s", flush=True)
        if tee_handle is not None:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            try:
                tee_handle.close()
            except OSError:
                pass


if __name__ == "__main__":
    main()
