"""Flying-pet (category 52) identity, catalog, and CLI/filename marker helpers.

Only category-52 flying pets affect racing physics in KartSim (applied via library `LI` /
`applyFlyingPetSpec` in bench/flying-pet.ts). ItemId 0 / absent means no flying pet and
writes no marker anywhere, preserving all existing job and file names byte-for-byte.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

MARKER = "fp"
MARKER_PATTERN = MARKER + r"[1-9]\d{0,5}"
_MARKER_RE = re.compile(rf"^{MARKER}(?P<id>[1-9]\d{{0,5}})$")
_ITEM_NAMES_EXPORT_RE = re.compile(r"export\s+const\s+itemNameTranslations\b[^=]*=\s*")

STAT_LABELS = (
    ("forwardAccel", "전진 가속"),
    ("dragFactor", "공기 저항 계수"),
    ("driftEscapeForce", "드리프트 탈출력"),
    ("cornerDrawFactor", "코너 가속"),
    ("normalBoosterTime", "개인 부스터 시간"),
    ("teamBoosterTime", "팀 부스터 시간"),
    ("itemBoosterTime", "아이템 부스터 시간"),
    ("startForwardAccelSpeed", "스피드전 스타트 부스터"),
    ("startForwardAccelItem", "아이템전 스타트 부스터"),
)

_LOADING_SUMMARY = "플라잉 펫 능력치 불러오는 중"


def normalize(pet) -> int:
    """Return canonical flying-pet itemId (0 = no flying pet). Raises ValueError on invalid input."""
    if pet is None or pet == "" or pet == 0 or pet == "0":
        return 0
    if isinstance(pet, bool):
        raise ValueError(f"플라잉 펫 번호가 올바르지 않습니다: {pet!r}")
    if isinstance(pet, int):
        value = pet
    elif isinstance(pet, str) and re.fullmatch(r"\d{1,6}", pet.strip()):
        value = int(pet.strip())
    else:
        raise ValueError(f"플라잉 펫 번호는 0–999999 사이의 정수여야 합니다: {pet!r}")
    if not 0 <= value <= 999_999:
        raise ValueError(f"플라잉 펫 번호가 허용 범위를 벗어났습니다: {value}")
    return value


def from_marker(text: str) -> int:
    """Decode one `fp<id>` marker token; returns 0 when `text` is not a flying-pet marker."""
    match = _MARKER_RE.fullmatch(str(text or ""))
    return int(match["id"]) if match else 0


def stats_summary(stats: dict | None) -> str:
    """Human-readable Korean summary of non-zero flying-pet physics stats."""
    if not isinstance(stats, dict):
        return "추가 스피드전 능력치 없음"
    parts = []
    for key, title in STAT_LABELS:
        raw = stats.get(key, 0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if abs(value) > 1e-7:
            rounded = round(value, 4)
            text = f"+{rounded:g}" if rounded > 0 else f"{rounded:g}"
            parts.append(f"{title} {text}")
    return " · ".join(parts) if parts else "추가 스피드전 능력치 없음"


def _node_executable(client: Path) -> str:
    root = Path(__file__).resolve().parents[2]
    bundled = root / ".tools" / "node" / ("node.exe" if os.name == "nt" else Path("bin") / "node")
    if bundled.is_file():
        return str(bundled)
    return shutil.which("node") or "node"


def ensure_catalog(client, bench) -> Path | None:
    """Export flying-pets.json next to the game client when sources are newer; cached by mtime."""
    client, bench = Path(client), Path(bench)
    output = client / "flying-pets.json"
    sources = [bench / "flying-pet.ts", bench / "flying-pets.ts"]
    if not all(path.is_file() for path in sources) or not (client / "esbuild-bench.mjs").is_file():
        return output if output.is_file() else None
    if output.is_file() and output.stat().st_mtime >= max(path.stat().st_mtime for path in sources):
        return output
    for path in sources:
        target = client / path.name
        if not target.exists() or target.read_bytes() != path.read_bytes():
            shutil.copyfile(path, target)
    node = _node_executable(client)
    for command in ([node, "esbuild-bench.mjs", "flying-pets.ts", "flying-pets.mjs"], [node, "flying-pets.mjs"]):
        result = subprocess.run(
            command,
            cwd=client,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            raise RuntimeError(f"플라잉 펫 물리 데이터를 내보내지 못했습니다: {(result.stderr or result.stdout)[-400:]}")
    return output if output.is_file() else None


_CATALOG: dict = {}
_SHOP_CACHE: dict = {}
_ITEM_NAMES_CACHE: dict = {}


def _item_names_catalog_path(client=None) -> Path | None:
    """Locate web client's item-names.ts translation catalog."""
    candidates: list[Path] = []
    if client is not None:
        candidates.append(Path(client) / "src" / "i18n" / "catalogs" / "item-names.ts")
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "client" / "src" / "i18n" / "catalogs" / "item-names.ts")
    candidates.append(here.parent.parent / "KartSim-src" / "client" / "src" / "i18n" / "catalogs" / "item-names.ts")
    for path in candidates:
        if path.is_file():
            return path
    return None


def translation_stamp(client=None) -> tuple[str, int] | None:
    """Cache key for the web client's item-names.ts translation catalog."""
    path = _item_names_catalog_path(client)
    if path is None:
        return None
    try:
        return (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None


def _ko_item_names(client=None) -> dict[str, str]:
    """Load CN -> KO display-name map from web client's item-names.ts; cached by mtime."""
    path = _item_names_catalog_path(client)
    if path is None:
        return {}
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return {}
    if _ITEM_NAMES_CACHE.get("stamp") != stamp:
        mapping: dict[str, str] = {}
        try:
            text = path.read_text("utf-8")
            match = _ITEM_NAMES_EXPORT_RE.search(text)
            if match:
                raw, _ = json.JSONDecoder().raw_decode(text, match.end())
                if isinstance(raw, dict):
                    for source, labels in raw.items():
                        if isinstance(source, str) and isinstance(labels, list) and len(labels) >= 2 and isinstance(labels[1], str):
                            ko = labels[1].strip()
                            if ko:
                                mapping[source.strip()] = ko
        except (OSError, ValueError):
            mapping = {}
        _ITEM_NAMES_CACHE.update(stamp=stamp, data=mapping)
    return _ITEM_NAMES_CACHE.get("data", {})


def translate_name(name, client=None) -> str:
    """Translate a flying-pet display name into Korean using web client's item-names.ts."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    return _ko_item_names(client).get(raw, raw)


def _row_summary(row: dict) -> str:
    """Always build Korean stat summary from stats (ignoring legacy Chinese cached summary)."""
    stats = row.get("stats")
    if isinstance(stats, dict) and stats:
        return stats_summary(stats)
    if row.get("summary") == _LOADING_SUMMARY:
        return _LOADING_SUMMARY
    return stats_summary(stats)


def _shop_fallback(client=None) -> dict:
    """Read category-52 flying pets from api_shop_catalog.json if flying-pets.json is unavailable."""
    shop_path = Path(__file__).resolve().parent.parent / "api" / "api_shop_catalog.json"
    try:
        stamp = shop_path.stat().st_mtime_ns
    except OSError:
        return {}
    if _SHOP_CACHE.get("stamp") != (str(shop_path), stamp):
        pets = {}
        try:
            data = json.loads(shop_path.read_text("utf-8"))
            for item in data.get("items", []):
                if item.get("kind") == "flyingPet" and isinstance(item.get("itemId"), int) and item["itemId"] > 0:
                    pid = item["itemId"]
                    pets[str(pid)] = {
                        "itemId": pid,
                        "internalId": str(item.get("internalId") or ""),
                        "name": str(item.get("name") or f"플라잉 펫 #{pid}"),
                        "stats": {},
                        "summary": _LOADING_SUMMARY,
                    }
        except (OSError, ValueError):
            pets = {}
        _SHOP_CACHE.update(stamp=(str(shop_path), stamp), data={"version": 1, "pets": pets, "errors": {}})
    return _SHOP_CACHE["data"]


def catalog(client=None) -> dict:
    """Load flying-pets.json as {"pets": {id: entry}, "errors": {...}}, falling back to shop catalog."""
    if client is None:
        client = Path(__file__).resolve().parent.parent / "KartSim-src" / "client"
    path = Path(client) / "flying-pets.json"
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return _shop_fallback(client)
    if _CATALOG.get("stamp") != (str(path), stamp):
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return _shop_fallback(client)
        if isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("pets"), dict):
            _CATALOG.update(stamp=(str(path), stamp), data=data)
        else:
            return _shop_fallback(client)
    return _CATALOG["data"]


def entries(client=None) -> list[dict]:
    """Return all flying-pet entries sorted by itemId (excluding 0 = no flying pet)."""
    pets = (catalog(client).get("pets") or {}).values()
    return sorted(
        (
            {
                "id": int(row["itemId"]),
                "internalId": str(row.get("internalId") or ""),
                "name": translate_name(row.get("name"), client) or f"플라잉 펫 #{row['itemId']}",
                "stats": dict(row.get("stats") or {}),
                "summary": _row_summary(row),
            }
            for row in pets
            if isinstance(row, dict) and isinstance(row.get("itemId"), int) and row["itemId"] > 0
        ),
        key=lambda row: row["id"],
    )


def pet_row(pet, client=None) -> dict | None:
    """Return one flying-pet entry dict, or None for 0 / unknown."""
    pid = normalize(pet)
    if pid == 0:
        return None
    row = (catalog(client).get("pets") or {}).get(str(pid))
    if not isinstance(row, dict):
        return None
    return {
        "id": pid,
        "internalId": str(row.get("internalId") or ""),
        "name": translate_name(row.get("name"), client) or f"플라잉 펫 #{pid}",
        "stats": dict(row.get("stats") or {}),
        "summary": _row_summary(row),
    }


def check(pet, client=None) -> int:
    """Validate and return canonical flying-pet id (0 allowed)."""
    pid = normalize(pet)
    if pid == 0:
        return 0
    pets = catalog(client).get("pets") or {}
    if pets and str(pid) not in pets:
        raise ValueError(f"플라잉 펫 번호 {pid}은(는) 현재 사용 가능한 플라잉 펫 목록에 없습니다.")
    return pid


def short(pet, client=None) -> str:
    """Compact display name for labels and badges; empty string for 0."""
    pid = normalize(pet)
    if pid == 0:
        return ""
    row = pet_row(pid, client)
    return row["name"] if row else f"플라잉 펫 #{pid}"


def label(pet, client=None) -> str:
    """Full display name with itemId; '플라잉 펫 없음' for 0."""
    pid = normalize(pet)
    if pid == 0:
        return "플라잉 펫 없음"
    row = pet_row(pid, client)
    return f"{row['name']} (#{pid})" if row else f"플라잉 펫 #{pid}"
