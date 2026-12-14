"""Shared, file-backed cosmetic choices for the panel and offline AI page."""
import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETTINGS = ROOT / "local" / "appearance.json"
CATEGORIES = {"character": 1, "paint": 2, "dye": 70}
DEFAULT_DRIVER_NAME = "AI车手"
KEY_STYLES = ("current", "compact", "minimal")
DEFAULTS = {**dict.fromkeys(CATEGORIES), "driverName": DEFAULT_DRIVER_NAME, "keyStyle": "current"}
_ITEM_NAMES_EXPORT_RE = re.compile(r"export\s+const\s+itemNameTranslations\b[^=]*=\s*")


def _i18n_catalogs_dir() -> Path | None:
    """Locate web client's i18n/catalogs directory."""
    candidates = []
    if len(ROOT.parents) > 1:
        candidates.append(ROOT.parents[1] / "client" / "src" / "i18n" / "catalogs")
    candidates.append(ROOT / "KartSim-src" / "client" / "src" / "i18n" / "catalogs")
    for path in candidates:
        if (path / "item-names.ts").is_file():
            return path
    return None


@lru_cache(maxsize=2)
def _ko_item_catalog():
    """Load CN -> KO display-name map and category:itemId canonical source map from web client."""
    catalogs = _i18n_catalogs_dir()
    if catalogs is None:
        return {}, {}
    ko_map = {}
    try:
        text = (catalogs / "item-names.ts").read_text("utf-8")
        match = _ITEM_NAMES_EXPORT_RE.search(text)
        if match:
            raw, _ = json.JSONDecoder().raw_decode(text, match.end())
            if isinstance(raw, dict):
                for source, labels in raw.items():
                    if (isinstance(source, str) and isinstance(labels, list)
                            and len(labels) >= 2 and isinstance(labels[1], str)):
                        ko = labels[1].strip()
                        if ko:
                            ko_map[source.strip()] = ko
    except (OSError, ValueError):
        ko_map = {}
    sources = {}
    try:
        raw_sources = json.loads((catalogs / "item-name-sources.json").read_text("utf-8"))
        if isinstance(raw_sources, dict):
            sources = {k: v.strip() for k, v in raw_sources.items() if isinstance(k, str) and isinstance(v, str)}
    except (OSError, ValueError):
        sources = {}
    return ko_map, sources


def translate_item_name(category: int, item_id: int, name: str) -> str:
    """Translate an appearance item name into Korean using web client's item-names.ts."""
    raw = str(name or "").strip()
    ko_map, sources = _ko_item_catalog()
    if raw and raw in ko_map:
        return ko_map[raw]
    known = sources.get(f"{category}:{item_id}", "")
    if known and known in ko_map:
        return ko_map[known]
    return raw


@lru_cache(maxsize=4)
def catalog(api_dump=ROOT / "api"):
    items = json.loads((Path(api_dump) / "api_shop_catalog.json").read_text("utf-8"))["items"]
    return {key: [{"id": item["itemId"], "name": translate_item_name(category, item["itemId"], item["name"])}
                  for item in items if item.get("category") == category]
            for key, category in CATEGORIES.items()}


def validate(value, api_dump=ROOT / "api"):
    if not isinstance(value, dict) or not set(CATEGORIES).issubset(value) or set(value) - set(DEFAULTS):
        raise ValueError("캐릭터, 카트 페인트, 캐릭터 색상을 함께 제출해 주세요. 기본값 선택도 가능합니다.")
    driver_name = value.get("driverName", DEFAULT_DRIVER_NAME)
    if not isinstance(driver_name, str):
        raise ValueError("드라이버 이름은 문자열이어야 합니다.")
    driver_name = driver_name.strip()
    if not 1 <= len(driver_name) <= 20 or any(ord(char) < 32 for char in driver_name):
        raise ValueError("드라이버 이름은 1–20자여야 하며 줄바꿈이나 제어 문자를 포함할 수 없습니다.")
    key_style = value.get("keyStyle", "current")
    if key_style not in KEY_STYLES:
        raise ValueError("키 입력 표시 스타일이 존재하지 않습니다. 페이지를 새로고침한 뒤 다시 선택해 주세요.")
    choices = catalog(api_dump)
    for key in CATEGORIES:
        item_id = value[key]
        if item_id is not None and (type(item_id) is not int or
                                   item_id not in {row["id"] for row in choices[key]}):
            raise ValueError("외형 옵션이 존재하지 않습니다. 페이지를 새로고침한 뒤 다시 선택해 주세요.")
    return {**DEFAULTS, **value, "driverName": driver_name, "keyStyle": key_style}


def load(path=None):
    path = Path(path) if path is not None else SETTINGS
    try:
        return validate(json.loads(path.read_text("utf-8")))
    except FileNotFoundError:
        return dict(DEFAULTS)


def save(value, path=None):
    value = validate(value)
    path = Path(path) if path is not None else SETTINGS
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".appearance-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return value


def unlock_inventory(payload, api_dump=ROOT / "api"):
    """Unlock cosmetics locally; keep existing quantities and all other equipment."""
    items = payload.setdefault("items", [])
    owned = {(item.get("category"), item.get("itemId")) for item in items
             if item.get("quantity", 0) > 0 and item.get("expiresAt") is None}
    for key, rows in catalog(api_dump).items():
        for row in rows:
            identity = (CATEGORIES[key], row["id"])
            if identity not in owned:
                items.append({"category": identity[0], "itemId": identity[1], "quantity": 1,
                              "expiresAt": None, "source": "offline-unlock"})
                owned.add(identity)
    return payload
