"""Loader and validator for targeted shortcut-start JSON configurations.

Files live in ``kart-train/webclone/rl/shortcut-starts/<name>.json`` (or flat
next to ``train.py`` inside packed worker bundles).  Only stdlib modules are
used so the loader stays lightweight for both trainers and the web panel.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT_START_DIR = HERE / "shortcut-starts"
MAX_BOOSTER_SLOTS = 2  # KartRider speedSlotCapacity == 2 in warp assets
_VW_ID = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_-]*)-vw-[A-Za-z0-9_-]{1,32}$")


def base_track(track_id: str | None) -> str:
    """Strip any ``-vw-<slug>`` virtual-wall suffix; ordinary IDs pass through."""
    text = str(track_id or "").strip()
    match = _VW_ID.fullmatch(text)
    return match[1] if match else text


def _is_bare_name(raw: str) -> bool:
    return (
        "/" not in raw
        and "\\" not in raw
        and ":" not in raw
        and not Path(raw).is_absolute()
    )


def resolve_shortcut_start_path(raw: str) -> Path:
    """Resolve a shortcut-start JSON from a safe bare basename or existing path.

    Bare basenames are restricted strictly to ``SHORTCUT_START_DIR`` (with a
    flat ``HERE`` fallback for packed worker bundles) and reject ``..`` or
    directory traversal.
    """
    text = str(raw or "").strip()
    if not text or "\x00" in text:
        raise ValueError("shortcut-start path/name must not be empty")

    if _is_bare_name(text):
        if text in (".", "..") or ".." in text or Path(text).name != text:
            raise ValueError(f"invalid shortcut-start name: {text!r}")
        candidates_names = [text] if text.lower().endswith(".json") else [text, f"{text}.json"]
        dirs = (SHORTCUT_START_DIR.resolve(), HERE.resolve())
        for folder in dirs:
            if not folder.is_dir():
                continue
            for name in candidates_names:
                cand = (folder / name).resolve()
                if cand.parent != folder:
                    raise ValueError(f"shortcut-start traversal rejected: {text!r}")
                if cand.is_file():
                    return cand
        raise FileNotFoundError(
            f"shortcut-start config not found: {text!r} (looked in {SHORTCUT_START_DIR})"
        )

    path = Path(text)
    if not path.is_file():
        raise FileNotFoundError(f"shortcut-start config file not found: {text!r}")
    return path.resolve()


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, got bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return out


def _as_vec3(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field} must be a 3-element [x, y, z] list")
    return [_finite_float(value[i], f"{field}[{i}]") for i in range(3)]


def _as_range_float(value: Any, field: str, default: tuple[float, float]) -> list[float]:
    if value is None:
        return [float(default[0]), float(default[1])]
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{field} must be a number or [min, max] pair")
        lo = _finite_float(value[0], f"{field}[0]")
        hi = _finite_float(value[1], f"{field}[1]")
    else:
        lo = hi = _finite_float(value, field)
    if lo > hi:
        lo, hi = hi, lo
    return [lo, hi]


def _as_range_int(value: Any, field: str, default: tuple[int, int], lo_lim: int, hi_lim: int) -> list[int]:
    if value is None:
        return [int(default[0]), int(default[1])]
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{field} must be an integer or [min, max] pair")
        lo = int(round(_finite_float(value[0], f"{field}[0]")))
        hi = int(round(_finite_float(value[1], f"{field}[1]")))
    else:
        lo = hi = int(round(_finite_float(value, field)))
    if lo > hi:
        lo, hi = hi, lo
    lo = max(lo_lim, min(hi_lim, lo))
    hi = max(lo_lim, min(hi_lim, hi))
    return [lo, hi]


def _normalize_fwd(entry: dict[str, Any], prefix: str) -> list[float]:
    if "fwd" in entry and entry["fwd"] is not None:
        raw = entry["fwd"]
        if not isinstance(raw, (list, tuple)) or len(raw) not in (2, 3):
            raise ValueError(f"{prefix}.fwd must be [fx, fz] or [fx, fy, fz]")
        fx = _finite_float(raw[0], f"{prefix}.fwd[0]")
        fz = _finite_float(raw[2] if len(raw) == 3 else raw[1], f"{prefix}.fwd[z]")
    elif "yaw_deg" in entry and entry["yaw_deg"] is not None:
        # Y-up right-handed convention: yaw=0 -> +Z (0, 1), yaw=90 -> +X (1, 0).
        rad = math.radians(_finite_float(entry["yaw_deg"], f"{prefix}.yaw_deg"))
        fx = math.sin(rad)
        fz = math.cos(rad)
    else:
        raise ValueError(f"{prefix} must specify either 'fwd' ([fx, fz]) or 'yaw_deg'")
    norm = math.hypot(fx, fz)
    if norm < 1e-6:
        raise ValueError(f"{prefix}.fwd must be non-zero")
    return [fx / norm, fz / norm]


def _normalize_spawn(entry: Any, index: int) -> dict[str, Any]:
    prefix = f"spawns[{index}]"
    if not isinstance(entry, dict):
        raise ValueError(f"{prefix} must be an object")

    spawn_id = str(entry.get("id") or f"spawn_{index}").strip() or f"spawn_{index}"
    pos = _as_vec3(entry.get("pos"), f"{prefix}.pos")
    fwd = _normalize_fwd(entry, prefix)

    raw_sec = entry.get("section", -1)
    if isinstance(raw_sec, bool):
        raise ValueError(f"{prefix}.section must be an integer")
    section = int(raw_sec) if raw_sec is not None else -1
    if section < -1:
        raise ValueError(f"{prefix}.section must be >= -1, got {section}")

    speed_kmh = _as_range_float(entry.get("speed_kmh"), f"{prefix}.speed_kmh", (200.0, 240.0))
    if speed_kmh[0] < 0.0:
        raise ValueError(f"{prefix}.speed_kmh must be >= 0, got {speed_kmh}")

    gauge = _as_range_float(entry.get("gauge"), f"{prefix}.gauge", (0.5, 0.95))
    if gauge[0] < 0.0 or gauge[1] > 1.0:
        raise ValueError(f"{prefix}.gauge must be within [0, 1], got {gauge}")

    boosters = _as_range_int(entry.get("boosters"), f"{prefix}.boosters", (1, MAX_BOOSTER_SLOTS), 0, MAX_BOOSTER_SLOTS)

    lateral_noise_m = _finite_float(entry.get("lateral_noise_m", 0.0), f"{prefix}.lateral_noise_m")
    if lateral_noise_m < 0.0:
        raise ValueError(f"{prefix}.lateral_noise_m must be >= 0, got {lateral_noise_m}")

    yaw_noise_rad = _finite_float(entry.get("yaw_noise_rad", 0.0), f"{prefix}.yaw_noise_rad")
    if yaw_noise_rad < 0.0:
        raise ValueError(f"{prefix}.yaw_noise_rad must be >= 0, got {yaw_noise_rad}")

    raw_tsec = entry.get("target_section", -1)
    if isinstance(raw_tsec, bool):
        raise ValueError(f"{prefix}.target_section must be an integer")
    target_section = int(raw_tsec) if raw_tsec is not None else -1
    if target_section < -1:
        raise ValueError(f"{prefix}.target_section must be >= -1, got {target_section}")

    raw_tpos = entry.get("target_pos")
    if raw_tpos is None:
        target_pos = None
        default_radius = 0.0
    else:
        target_pos = _as_vec3(raw_tpos, f"{prefix}.target_pos")
        default_radius = 15.0

    target_radius_m = _finite_float(entry.get("target_radius_m", default_radius), f"{prefix}.target_radius_m")
    if target_radius_m < 0.0:
        raise ValueError(f"{prefix}.target_radius_m must be >= 0, got {target_radius_m}")
    if target_pos is None:
        target_radius_m = 0.0

    deadline_s = _finite_float(entry.get("deadline_s", 5.0), f"{prefix}.deadline_s")
    if deadline_s < 0.0:
        raise ValueError(f"{prefix}.deadline_s must be >= 0, got {deadline_s}")

    weight = _finite_float(entry.get("weight", 1.0), f"{prefix}.weight")
    if weight <= 0.0:
        raise ValueError(f"{prefix}.weight must be > 0, got {weight}")

    early_fail = bool(entry.get("early_fail", True))

    return {
        "id": spawn_id,
        "pos": pos,
        "fwd": fwd,
        "section": section,
        "speed_kmh": speed_kmh,
        "gauge": gauge,
        "boosters": boosters,
        "lateral_noise_m": lateral_noise_m,
        "yaw_noise_rad": yaw_noise_rad,
        "target_section": target_section,
        "target_pos": target_pos,
        "target_radius_m": target_radius_m,
        "deadline_s": deadline_s,
        "weight": weight,
        "early_fail": early_fail,
    }


def load_shortcut_start(path_or_name: str, expected_track: str | None = None) -> dict[str, Any]:
    """Load, validate, and normalize a shortcut-start JSON configuration."""
    path = resolve_shortcut_start_path(path_or_name)
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"failed to parse shortcut-start JSON {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"shortcut-start JSON must be an object: {path}")
    if data.get("version") != 1:
        raise ValueError(f"unsupported shortcut-start version in {path}: {data.get('version')!r}")

    cfg_track = base_track(data.get("track"))
    if not cfg_track:
        raise ValueError(f"shortcut-start JSON missing 'track': {path}")

    if expected_track is not None and str(expected_track).strip():
        want = base_track(expected_track)
        if cfg_track.lower() != want.lower():
            raise ValueError(
                f"shortcut-start track mismatch: config is for {cfg_track!r}, "
                f"expected {want!r} (from {expected_track!r})"
            )

    raw_spawns = data.get("spawns")
    if not isinstance(raw_spawns, list) or not raw_spawns:
        raise ValueError(f"shortcut-start JSON must contain a non-empty 'spawns' list: {path}")
    spawns = [_normalize_spawn(entry, idx) for idx, entry in enumerate(raw_spawns)]

    name = str(data.get("name") or path.stem).strip() or path.stem
    return {
        "version": 1,
        "track": cfg_track,
        "name": name,
        "file": path.name,
        "path": str(path),
        "spawns": spawns,
    }


def list_shortcut_starts(track: str | None = None) -> list[dict[str, Any]]:
    """Return lightweight metadata for shortcut-start configs matching ``track``."""
    if not SHORTCUT_START_DIR.is_dir():
        return []
    want = base_track(track).lower() if (track is not None and str(track).strip()) else None
    rows: list[dict[str, Any]] = []
    for path in sorted(SHORTCUT_START_DIR.glob("*.json")):
        if not path.is_file():
            continue
        try:
            cfg = load_shortcut_start(str(path), expected_track=None)
        except (OSError, ValueError, FileNotFoundError):
            continue
        if want is not None and cfg["track"].lower() != want:
            continue
        n = len(cfg["spawns"])
        rows.append({
            "name": cfg["name"],
            "file": path.name,
            "track": cfg["track"],
            "label": f"{cfg['name']} ({n} spawns)",
            "spawns": n,
        })
    return rows


def summary_line(cfg: dict[str, Any], prob: float) -> str:
    """Single concise log line describing the active shortcut-start setup."""
    spawns = cfg.get("spawns") or []
    b_lo = min((s["boosters"][0] for s in spawns), default=0)
    b_hi = max((s["boosters"][1] for s in spawns), default=0)
    ef = sum(1 for s in spawns if s.get("early_fail"))
    return (
        f"shortcutStart={cfg.get('name')} file={cfg.get('file')} "
        f"spawns={len(spawns)} prob={prob:g} boosters=[{b_lo},{b_hi}] earlyFail={ef}/{len(spawns)}"
    )
