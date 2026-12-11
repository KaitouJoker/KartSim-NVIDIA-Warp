"""Batch training matrix builder (CohortSpec) for Base Model & Multi-Target LoRA training.

Supports:
- Batch selection of tracks, karts, generation-adapted garage-build presets, and flying pets;
- Manual custom loadouts (`customLoadouts`) and per-combination exclusions (`excludedKeys`);
- Deterministic deduplication, validation against real garage rules & flying-pet catalog,
  and balanced sampling weights.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import flying_pet
import kart_build
import race_options

BUILD_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("stock", "순정 카트", "차고 튜닝 없이 상점 기본 물리 특성 유지"),
    ("max_parts", "최고급 파츠", "카트 세대에 맞춰 최고 수치 엔진/핸들/휠/부스터 자동 장착(잠금 슬롯 제외)"),
    ("max_strengthen", "풀강화", "1–9세대는 10/10/10/5 강화 포인트 자동 배분, Xun 카트는 핵심 스킬 15포인트 자동 만렙"),
    ("cube_speed", "스피드 큐브", "튜닝 큐브 지원 카트에 최고 속도3 + 가속도3 + 드리프트 최적화3 자동 장착 (c132393)"),
    ("cube_boost", "게이지 큐브", "튜닝 큐브 지원 카트에 최고 속도3 + 개인 부스터 시간3 + 게이지 충전 속도3 자동 장착 (c135383)"),
    ("full_max", "풀튜닝 종결 세트", "해당 세대가 지원하는 최고 파츠 + 풀강화 + 스피드 큐브 자동 장착"),
)
BUILD_PRESET_IDS = {row[0] for row in BUILD_PRESETS}


def list_build_presets() -> list[dict[str, str]]:
    return [{"id": pid, "label": label, "description": desc} for pid, label, desc in BUILD_PRESETS]


def _max_parts_dict(able: dict) -> dict[str, int]:
    family = able.get("parts")
    locks = able.get("locks") or [False, False, False, False]
    parts: dict[str, int] = {}
    if family == "xun":
        for idx, slot in enumerate(kart_build.SLOTS):
            if not locks[idx]:
                parts[slot] = 30
    elif family in ("x", "v1"):
        for idx, slot in enumerate(kart_build.SLOTS):
            if not locks[idx]:
                vals = kart_build.part_values(family, slot)
                if vals:
                    parts[slot] = int(vals[-1])
    return parts


def preset_build_for_kart(preset_id: str, kart_id: int, able: dict | None) -> str | None:
    """Resolve one garage-build preset to a canonical build code for `kart_id`, or None if inapplicable."""
    if preset_id not in BUILD_PRESET_IDS:
        raise ValueError(f"알 수 없는 튜닝 프리셋입니다: {preset_id}")
    if preset_id == "stock":
        return ""
    if kart_id == 0 or not able:
        return None

    build: dict[str, Any] = {"parts": {}}
    if preset_id in ("max_parts", "full_max"):
        build["parts"] = _max_parts_dict(able)
    if preset_id in ("max_strengthen", "full_max"):
        prog = able.get("progression")
        if prog == "classic":
            build["points"] = [10, 10, 10, 5]
        elif prog == "xun":
            # 1: 普通行驶加速度 5, 3: 最高速度 5, 8: 漂移最佳化 5 (total = 15)
            build["skills"] = [(1, 5), (3, 5), (8, 5)]
    if preset_id in ("cube_speed", "full_max") and able.get("cube"):
        build["cube"] = [(1, 3), (2, 3), (9, 3)]
    elif preset_id == "cube_boost" and able.get("cube"):
        build["cube"] = [(1, 3), (5, 3), (8, 3)]

    code = kart_build.encode(build)
    if not code:
        return None
    return kart_build.check(code, able, kart_id)


def entry_key(track: str, kart: int, build: str, pet: int, mode: str, speed_version: str, speed_tier: str) -> str:
    return f"{track.lower()}|{int(kart)}|{build}|{int(pet)}|{mode}|{speed_version}|{speed_tier}"


def build_cohort(
    spec_input: dict,
    trainable_tracks: dict[str, dict],
    valid_karts: dict[int, dict],
    client_dir: Path,
    max_entries: int = 256,
) -> dict:
    """Expand & validate a batch matrix + custom fine-tuning spec into a canonical `CohortSpec`."""
    if not isinstance(spec_input, dict):
        raise ValueError("훈련 매트릭스 설정은 JSON 객체여야 합니다.")

    base_race = race_options.normalize(
        spec_input.get("mode") or race_options.DEFAULT_MODE,
        spec_input.get("speedVersion") or race_options.DEFAULT_VERSION,
        spec_input.get("speedTier") or race_options.DEFAULT_TIER,
    )
    mode, speed_version, speed_tier = base_race[:3]

    raw_tracks = list(spec_input.get("tracks") or [])
    raw_karts = list(spec_input.get("karts") or [])
    raw_presets = list(spec_input.get("buildPresets") or ["stock"])
    raw_pets = list(spec_input.get("flyingPets") if spec_input.get("flyingPets") is not None else [0])
    custom_loadouts = list(spec_input.get("customLoadouts") or [])
    excluded = {str(k).lower() for k in (spec_input.get("excludedKeys") or [])}

    tracks_by_lower = {k.lower(): v for k, v in trainable_tracks.items()}
    warnings: list[str] = []

    resolved_tracks: list[dict] = []
    seen_tracks = set()
    for t in raw_tracks:
        row = tracks_by_lower.get(str(t or "").lower())
        if not row:
            warnings.append(f"훈련 불가 트랙 건너뜀: {t}")
            continue
        if row["track"].lower() not in seen_tracks:
            seen_tracks.add(row["track"].lower())
            resolved_tracks.append(row)

    resolved_karts: list[dict] = []
    seen_karts = set()
    for k in raw_karts:
        try:
            kid = int(k)
        except (TypeError, ValueError):
            warnings.append(f"유효하지 않은 카트 건너뜀: {k}")
            continue
        if kid not in valid_karts:
            warnings.append(f"훈련 불가 카트 건너뜀: #{kid}")
            continue
        if kid not in seen_karts:
            seen_karts.add(kid)
            resolved_karts.append(valid_karts[kid])

    resolved_presets = []
    for p in raw_presets:
        pid = str(p or "").strip()
        if pid in BUILD_PRESET_IDS and pid not in resolved_presets:
            resolved_presets.append(pid)
    if not resolved_presets and resolved_tracks and resolved_karts:
        resolved_presets = ["stock"]

    resolved_pets: list[int] = []
    for p in raw_pets:
        try:
            pid = flying_pet.check(p, client_dir)
        except ValueError as err:
            warnings.append(str(err))
            continue
        if pid not in resolved_pets:
            resolved_pets.append(pid)
    if not resolved_pets and resolved_tracks and resolved_karts:
        resolved_pets = [0]

    entries: list[dict] = []
    seen_keys: set[str] = set()

    def _add_entry(track_row: dict, kart_row: dict, build_code: str, pet_id: int, source: str, weight: float = 1.0):
        tid = track_row["track"]
        kid = int(kart_row["id"])
        key = entry_key(tid, kid, build_code, pet_id, mode, speed_version, speed_tier)
        if key in excluded or key in seen_keys:
            return
        seen_keys.add(key)
        entries.append({
            "key": key,
            "track": tid,
            "trackName": track_row.get("name") or tid,
            "laps": int(track_row.get("laps") or 2),
            "kart": kid,
            "kartName": kart_row.get("name") or f"카트 {kid}",
            "build": build_code,
            "buildLabel": kart_build.short(build_code) if build_code else "순정",
            "pet": pet_id,
            "petName": flying_pet.short(pet_id, client_dir) if pet_id else "플라잉 펫 없음",
            "mode": mode,
            "speedVersion": speed_version,
            "speedTier": speed_tier,
            "source": source,
            "weight": max(0.05, float(weight)),
        })

    # 1. Expand batch matrix
    for track_row in resolved_tracks:
        for kart_row in resolved_karts:
            kid = int(kart_row["id"])
            able = kart_build.kart_capability(client_dir, kid, kart_row.get("grade"), kart_row.get("name", ""))
            kart_builds: list[str] = []
            for preset_id in resolved_presets:
                code = preset_build_for_kart(preset_id, kid, able)
                if code is not None and code not in kart_builds:
                    kart_builds.append(code)
            if not kart_builds:
                kart_builds = [""]
            for build_code in kart_builds:
                for pet_id in resolved_pets:
                    _add_entry(track_row, kart_row, build_code, pet_id, "matrix", 1.0)

    # 2. Append explicit custom loadouts
    for item in custom_loadouts:
        if not isinstance(item, dict):
            continue
        track_row = tracks_by_lower.get(str(item.get("track") or "").lower())
        if not track_row:
            warnings.append(f"커스텀 조합의 트랙은 훈련할 수 없습니다: {item.get('track')}")
            continue
        try:
            kid = int(item.get("kart") or 0)
        except (TypeError, ValueError):
            warnings.append(f"커스텀 조합의 카트가 유효하지 않습니다: {item.get('kart')}")
            continue
        kart_row = valid_karts.get(kid)
        if not kart_row:
            warnings.append(f"커스텀 조합의 카트는 훈련할 수 없습니다: #{kid}")
            continue
        raw_build = str(item.get("build") or "").strip()
        try:
            able = kart_build.kart_capability(client_dir, kid, kart_row.get("grade"), kart_row.get("name", ""))
            build_code = kart_build.check(raw_build, able, kid) if raw_build else ""
        except ValueError as err:
            warnings.append(f"커스텀 조합의 튜닝이 유효하지 않습니다(#{kid} {raw_build}): {err}")
            continue
        try:
            pet_id = flying_pet.check(item.get("pet", 0), client_dir)
        except ValueError as err:
            warnings.append(f"커스텀 조합의 플라잉 펫이 유효하지 않습니다: {err}")
            continue
        _add_entry(track_row, kart_row, build_code, pet_id, "custom", float(item.get("weight") or 1.0))

    if len(entries) > max_entries:
        warnings.append(f"전체 조합 수({len(entries)})가 1회 상한({max_entries})을 초과하여 앞의 {max_entries}개 항목만 사용합니다. 매트릭스를 줄이거나 일부 조합을 제외하세요.")
        entries = entries[:max_entries]

    total_w = sum(e["weight"] for e in entries) or 1.0
    for e in entries:
        e["prob"] = round(e["weight"] / total_w, 6)

    unique_tracks = sorted({e["track"] for e in entries})
    unique_karts = sorted({e["kart"] for e in entries})
    unique_builds = sorted({e["build"] for e in entries})
    unique_pets = sorted({e["pet"] for e in entries})

    return {
        "version": 1,
        "mode": mode,
        "speedVersion": speed_version,
        "speedTier": speed_tier,
        "totalEntries": len(entries),
        "tracksCount": len(unique_tracks),
        "kartsCount": len(unique_karts),
        "buildsCount": len(unique_builds),
        "petsCount": len(unique_pets),
        "tracks": unique_tracks,
        "karts": unique_karts,
        "pets": unique_pets,
        "entries": entries,
        "warnings": warnings,
    }


def single_entry_cohort(
    track: str,
    kart: int = 0,
    build: str = "",
    pet: int = 0,
    laps: int = 2,
    race=race_options.DEFAULT,
    track_name: str = "",
    kart_name: str = "",
    client_dir: Path | None = None,
) -> dict:
    """Build a 1-entry canonical `CohortSpec` for Single or single-target LoRA runs."""
    norm_race = race_options.normalize(*race[:3], build, pet)
    mode, speed_version, speed_tier = norm_race[:3]
    build_code = race_options.build_of(norm_race)
    pet_id = race_options.pet_of(norm_race)
    entry = {
        "key": entry_key(track, kart, build_code, pet_id, mode, speed_version, speed_tier),
        "track": track,
        "trackName": track_name or track,
        "laps": int(laps or 2),
        "kart": int(kart),
        "kartName": kart_name or (f"카트 {kart}" if kart else "연습카트 V1"),
        "build": build_code,
        "buildLabel": kart_build.short(build_code) if build_code else "순정",
        "pet": pet_id,
        "petName": flying_pet.short(pet_id, client_dir) if pet_id else "플라잉 펫 없음",
        "mode": mode,
        "speedVersion": speed_version,
        "speedTier": speed_tier,
        "source": "single",
        "weight": 1.0,
        "prob": 1.0,
    }
    return {
        "version": 1,
        "mode": mode,
        "speedVersion": speed_version,
        "speedTier": speed_tier,
        "totalEntries": 1,
        "tracksCount": 1,
        "kartsCount": 1,
        "buildsCount": 1,
        "petsCount": 1,
        "tracks": [track],
        "karts": [int(kart)],
        "pets": [pet_id],
        "entries": [entry],
        "warnings": [],
    }
