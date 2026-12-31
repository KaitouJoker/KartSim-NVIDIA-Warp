"""3D section viewer. Shared game/2D reference paths are opened read-only.

python webclone/map-viewer/serve.py --resource-root D:/proj/kart-share
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import mimetypes
import re
import shutil
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LEGACY_TRACKS = ("beach_R04", "village_R01", "mine_R01")
MISSING_PREVIEW = '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" viewBox="0 0 320 180"><rect width="320" height="180" fill="#26394e"/><path d="M100 125l35-65 40 50 30-35 30 50z" fill="#526d88"/><text x="160" y="155" text-anchor="middle" fill="#b0c4d8" font-family="sans-serif" font-size="14">미리보기 없음</text></svg>'.encode("utf-8")


def valid_track_id(track):
    return isinstance(track, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", track) is not None


def runtime_section_payload(track):
    if not valid_track_id(track):
        raise ValueError("Invalid runtime track ID")
    return json.dumps({"track": track, "source": "runtime"}, separators=(",", ":")).encode("utf-8")


VIRTUAL_WALL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}-vw-[A-Za-z0-9_-]{1,32}$")
VIRTUAL_SLUG = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
VIRTUAL_WALL_LIMIT = 1 << 20
SHORTCUT_START_LIMIT = 1 << 20
_SHORTCUT_VW_ID = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_-]*)-vw-[A-Za-z0-9_-]{1,32}$")
_SHORTCUT_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.json$")
_SHORTCUT_START_MOD = None
_SHORTCUT_START_MOD_LOADED = False


def _load_shortcut_start_module():
    global _SHORTCUT_START_MOD, _SHORTCUT_START_MOD_LOADED
    if _SHORTCUT_START_MOD_LOADED:
        return _SHORTCUT_START_MOD
    _SHORTCUT_START_MOD_LOADED = True
    try:
        import shortcut_start
        _SHORTCUT_START_MOD = shortcut_start
        return _SHORTCUT_START_MOD
    except ImportError:
        pass
    candidate = ROOT / "webclone" / "rl" / "shortcut_start.py"
    if candidate.is_file():
        spec = importlib.util.spec_from_file_location("map_viewer_shortcut_start", candidate)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _SHORTCUT_START_MOD = module
    return _SHORTCUT_START_MOD


def _shortcut_base_track(track):
    mod = _load_shortcut_start_module()
    if mod is not None and hasattr(mod, "base_track"):
        return mod.base_track(track)
    text = str(track or "").strip()
    match = _SHORTCUT_VW_ID.fullmatch(text)
    return match[1] if match else text


def _is_safe_shortcut_basename(raw):
    if not isinstance(raw, str):
        return False
    name = raw.strip()
    return (
        bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and ".." not in name
        and ":" not in name
        and "\x00" not in name
        and Path(name).name == name
        and _SHORTCUT_SAFE_FILENAME.fullmatch(name) is not None
    )


def _shortcut_slug(name):
    text = str(name or "").strip()
    if not text:
        return "shortcut"
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-_").lower()[:32]
    if VIRTUAL_SLUG.fullmatch(slug):
        return slug
    # Non-ASCII names are common; keep a stable ASCII ID instead of rejecting them.
    value = 2166136261
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    encoded = ""
    while True:
        encoded = alphabet[value % 36] + encoded
        value //= 36
        if value == 0:
            break
    return f"s{encoded}"[:32]


def _validate_shortcut_boosters_raw(spawns, max_slots):
    """Reject out-of-range boosters before shortcut_start._as_range_int clamps them."""
    if not isinstance(spawns, list):
        return
    for idx, entry in enumerate(spawns):
        if not isinstance(entry, dict) or entry.get("boosters") is None:
            continue
        raw = entry["boosters"]
        if isinstance(raw, (list, tuple)):
            if len(raw) != 2:
                raise ValueError(f"spawns[{idx}].boosters must be an integer or [min, max] pair")
            vals = raw
        else:
            vals = [raw]
        parsed = []
        for j, item in enumerate(vals):
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                raise ValueError(f"spawns[{idx}].boosters[{j}] must be a finite integer, got {item!r}")
            if int(item) != item:
                raise ValueError(f"spawns[{idx}].boosters[{j}] must be an integer, got {item!r}")
            iv = int(item)
            if not 0 <= iv <= max_slots:
                raise ValueError(
                    f"spawns[{idx}].boosters must be within [0, {max_slots}], got {raw!r}"
                )
            parsed.append(iv)
        if len(parsed) == 2 and parsed[0] > parsed[1]:
            raise ValueError(f"spawns[{idx}].boosters min must be <= max, got {raw!r}")


def _validate_shortcut_doc(doc, expected_track, filename):
    mod = _load_shortcut_start_module()
    if mod is None or not hasattr(mod, "load_shortcut_start"):
        raise RuntimeError("shortcut_start.py validator is unavailable")
    max_slots = int(getattr(mod, "MAX_BOOSTER_SLOTS", 2))
    _validate_shortcut_boosters_raw(doc.get("spawns"), max_slots)
    with tempfile.TemporaryDirectory(prefix="shortcut-validate-") as tmp:
        tmp_path = Path(tmp) / filename
        tmp_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        validated = mod.load_shortcut_start(str(tmp_path), expected_track=expected_track)
    return {
        "version": int(validated["version"]),
        "track": expected_track,
        "name": validated["name"],
        "spawns": validated["spawns"],
    }


def virtual_slug(name):
    """The same visible-name rule the editor uses; the file stem is stable and safe."""
    text = str(name or "").strip()
    if not text:
        raise ValueError("가상 맵 이름은 비워둘 수 없습니다")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-_")[:32]
    if VIRTUAL_SLUG.fullmatch(slug):
        return slug
    # Non-ASCII names are common; keep a stable ASCII ID instead of rejecting them.
    value = 2166136261
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    encoded = ""
    while True:
        encoded = alphabet[value % 36] + encoded
        value //= 36
        if value == 0:
            break
    return f"w{encoded}"[:32]


def virtual_wall_document(track, name, walls):
    if not valid_track_id(track):
        raise ValueError("유효하지 않은 트랙 ID입니다")
    if not isinstance(walls, list) or len(walls) > 500:
        raise ValueError("가상 벽은 0~500개의 배열이어야 합니다")
    cleaned = []
    for index, wall in enumerate(walls):
        if not isinstance(wall, dict) or not isinstance(wall.get("a"), list) or not isinstance(wall.get("b"), list):
            raise ValueError(f"{index + 1}번째 가상 벽에 양 끝점 좌표가 없습니다")
        for key in ("a", "b"):
            if len(wall[key]) != 3 or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                                               and math.isfinite(value) for value in wall[key]):
                raise ValueError(f"{index + 1}번째 가상 벽의 {key} 좌표가 올바르지 않습니다")
        roll = wall.get("roll", 0)
        if isinstance(roll, bool) or not isinstance(roll, (int, float)) or not math.isfinite(roll) or not -180 <= roll <= 180:
            raise ValueError(f"{index + 1}번째 가상 벽의 기울기(roll)가 올바르지 않습니다")
        has_roll = abs(roll) >= 1e-6
        dx, dy, dz = (wall["b"][i] - wall["a"][i] for i in range(3))
        length = math.hypot(dx, dy, dz) if has_roll else math.hypot(dx, dz)
        if length < 0.05:
            raise ValueError(f"{index + 1}번째 가상 벽이 너무 짧습니다")
        height, thickness = wall.get("height", 1.6), wall.get("thickness", 0.2)
        if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height) or not 0.1 <= height <= 20:
            raise ValueError(f"{index + 1}번째 가상 벽의 높이가 올바르지 않습니다")
        if isinstance(thickness, bool) or not isinstance(thickness, (int, float)) or not math.isfinite(thickness) or not 0.02 <= thickness <= 2:
            raise ValueError(f"{index + 1}번째 가상 벽의 두께가 올바르지 않습니다")
        entry = {"id": str(wall.get("id", f"w{index + 1}"))[:64],
                 "a": [float(value) for value in wall["a"]],
                 "b": [float(value) for value in wall["b"]],
                 "height": float(height), "thickness": float(thickness)}
        if has_roll:
            entry["roll"] = float(roll)
        cleaned.append(entry)
    slug = virtual_slug(name)
    return {"version": 1, "track": track, "name": str(name).strip()[:80], "slug": slug, "walls": cleaned}


def section_payload(path, expected_track=None):
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    if (not valid_track_id(data.get("track")) or data.get("status") != "ok"
            or (expected_track is not None and data.get("track") != expected_track)):
        raise ValueError(f"Expected a successful {expected_track or 'valid track'} section export")
    if not data.get("segments") or not data.get("surfacePartition", {}).get("patches"):
        raise ValueError("Section export is missing 3D segments or collision patches")
    # Omit the redundant XZ projection and all other maps.
    payload = {key: data[key] for key in (
        "track", "startSegment", "segments", "edges", "surfacePartition", "audit",
    )}
    payload["provenance"] = {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest()}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def byte_range(header, size):
    """A single HTTP byte range; reject invalid/multiple ranges explicitly."""
    if not header:
        return 0, size - 1, False
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()) or size <= 0:
        raise ValueError("Invalid range")
    left, right = match.groups()
    if left:
        start, end = int(left), min(int(right), size - 1) if right else size - 1
    else:
        length = int(right)
        if length <= 0:
            raise ValueError("Invalid suffix range")
        start, end = max(0, size - length), size - 1
    if start >= size or start > end:
        raise ValueError("Unsatisfiable range")
    return start, end, True


def make_handler(resource_root, bundle, sections, default_track="beach_R04", virtual_dir=None, shortcut_dir=None):
    if not valid_track_id(default_track):
        raise ValueError("Invalid default track ID")
    catalog = json.dumps({"defaultTrack": default_track, "discovery": "native-resource-library",
                          "referenceTracks": list(sections)}, separators=(",", ":")).encode("utf-8")
    resource_dirs = [resource_root / "webclone" / "site",
                     resource_root / "webclone" / "KartSim-src" / "mirror",
                     resource_root / "webclone" / "KartSim-src" / "client",
                     resource_root.parent / "client"]
    local_files = {"/": HERE / "index.html", "/index.html": HERE / "index.html",
                   "/style.css": HERE / "style.css", "/viewer.js": bundle,
                   "/map-viewer.js": bundle.parent / "map-viewer.js"}
    # Walls belong to the trainer, not to the read-only game resources.  A
    # standalone viewer may point --resource-root at another checkout, so the
    # caller decides; the panel passes the same checkout either way.
    virtual_dir = (virtual_dir or resource_root / "webclone" / "rl" / "virtual-walls").resolve()
    shortcut_dir = (shortcut_dir or resource_root / "webclone" / "rl" / "shortcut-starts").resolve()
    maps_file = virtual_dir.parent / "maps.json"
    maps_cache = {"mtime": None, "trainable": {}}

    def resolve_canonical_track(track):
        """Map viewer resource IDs (e.g. korea_R01) to trainable track IDs in maps.json (e.g. tw_korea_R01)."""
        try:
            mtime = maps_file.stat().st_mtime_ns
            if maps_cache["mtime"] != mtime:
                rows = json.loads(maps_file.read_text("utf-8"))
                maps_cache["trainable"] = {
                    row["track"].lower(): row["track"]
                    for row in rows
                    if isinstance(row, dict) and row.get("track") and row.get("trainable")
                }
                maps_cache["mtime"] = mtime
        except (OSError, ValueError):
            return track
        trainable = maps_cache["trainable"]
        lower = track.lower()
        if lower in trainable:
            return trainable[lower]
        for prefix in ("tw_", "cn_", "kr_"):
            hit = trainable.get(prefix + lower)
            if hit:
                return hit
        return track
    preview_dir = (resource_root / "webclone" / "rl" / "track-img").resolve()
    # Index once to preserve the panel's case-insensitive IDs on all platforms.
    previews = {path.stem.lower(): path for path in preview_dir.glob("*.png") if path.is_file()
                and path.resolve().is_relative_to(preview_dir)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else "") not in ("200", "206", "304"):
                super().log_message(fmt, *args)

        def do_HEAD(self):
            self._get(head=True)

        def do_GET(self):
            self._get()

        def _json(self, status, payload, head=False):
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _virtual_walls(self, request, head=False):
            query = parse_qs(request.query)
            track = query.get("track", [default_track])[0]
            if not valid_track_id(track):
                self._json(404, {"error": "Invalid track ID"}, head)
                return
            canonical = resolve_canonical_track(track)
            allowed_tracks = list(dict.fromkeys((canonical, track)))
            wall_id = query.get("id", [""])[0]
            if wall_id:
                if not VIRTUAL_WALL_ID.fullmatch(wall_id) or not any(wall_id.startswith(f"{t}-vw-") for t in allowed_tracks):
                    self._json(404, {"error": "Invalid virtual map ID"}, head)
                    return
                path = virtual_dir / f"{wall_id}.json"
                try:
                    if not path.is_file() or not path.resolve().is_relative_to(virtual_dir):
                        raise FileNotFoundError
                    data = json.loads(path.read_text("utf-8"))
                except (OSError, ValueError):
                    self._json(404, {"error": "Virtual map not found"}, head)
                    return
                data["id"] = wall_id
                data["slug"] = wall_id.rsplit("-vw-", 1)[1]
                data["track"] = track
                self._json(200, data, head)
                return
            entries, seen = [], set()
            if virtual_dir.is_dir():
                for candidate_track in allowed_tracks:
                    for path in sorted(virtual_dir.glob(f"{candidate_track}-vw-*.json")):
                        if path.stem in seen:
                            continue
                        try:
                            data = json.loads(path.read_text("utf-8"))
                            walls = data.get("walls")
                            if data.get("track") != candidate_track or not isinstance(walls, list):
                                continue
                            seen.add(path.stem)
                            entries.append({"id": path.stem, "slug": data.get("slug") or path.stem.rsplit("-vw-", 1)[1],
                                            "name": str(data.get("name") or path.stem),
                                            "count": len(walls), "updated": path.stat().st_mtime})
                        except (OSError, ValueError):
                            continue
            self._json(200, {"track": track, "maps": entries}, head)

        def _shortcut_starts(self, request, head=False):
            query = parse_qs(request.query)
            track = query.get("track", [default_track])[0]
            if not valid_track_id(track):
                self._json(400, {"error": "Invalid track ID"}, head)
                return
            canonical = resolve_canonical_track(_shortcut_base_track(track))
            mod = _load_shortcut_start_module()
            if mod is None or not hasattr(mod, "load_shortcut_start"):
                self._json(500, {"error": "shortcut_start.py validator is unavailable"}, head)
                return
            items = []
            if shortcut_dir.is_dir():
                want = canonical.lower()
                for path in sorted(shortcut_dir.glob("*.json")):
                    if not _is_safe_shortcut_basename(path.name):
                        continue
                    try:
                        resolved = path.resolve()
                        if resolved.parent != shortcut_dir or not resolved.is_file():
                            continue
                        cfg = mod.load_shortcut_start(str(resolved), expected_track=None)
                    except (OSError, ValueError, FileNotFoundError):
                        continue
                    if _shortcut_base_track(cfg["track"]).lower() != want:
                        continue
                    data = {
                        "version": int(cfg["version"]),
                        "track": canonical,
                        "name": cfg["name"],
                        "spawns": cfg["spawns"],
                    }
                    items.append({
                        "id": resolved.stem,
                        "file": resolved.name,
                        "name": cfg["name"],
                        "track": canonical,
                        "spawns": len(cfg["spawns"]),
                        "updated": int(resolved.stat().st_mtime_ns // 1_000_000),
                        "data": data,
                    })
            self._json(200, {"track": canonical, "items": items}, head)

        def _save_shortcut_start(self, request):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > SHORTCUT_START_LIMIT:
                self._json(413, {"error": "shortcut-start request is empty or exceeds 1 MB"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("shortcut-start request must be a JSON object")
                query_track = parse_qs(request.query).get("track", [None])[0]
                body_track = body.get("track")
                if body_track is not None and not isinstance(body_track, str):
                    raise ValueError("track must be a string")
                raw_track = query_track if query_track is not None else (body_track or "")
                raw_track = str(raw_track or "").strip()
                if not valid_track_id(raw_track):
                    raise ValueError("Invalid track ID")
                canonical = resolve_canonical_track(_shortcut_base_track(raw_track))
                if body_track is not None and body_track.strip():
                    body_canonical = resolve_canonical_track(_shortcut_base_track(body_track))
                    if body_canonical.lower() != canonical.lower():
                        raise ValueError(
                            f"shortcut-start track mismatch: body is for {body_canonical!r}, query is for {canonical!r}"
                        )
                raw_file = body.get("file")
                if raw_file is None or (isinstance(raw_file, str) and not raw_file.strip()):
                    slug = _shortcut_slug(body.get("name"))
                    filename = f"{canonical}-{slug}.json"
                else:
                    if not isinstance(raw_file, str):
                        raise ValueError("file must be a string")
                    candidate_name = raw_file.strip()
                    if not _is_safe_shortcut_basename(candidate_name):
                        raise ValueError(
                            f"Invalid shortcut-start filename {candidate_name!r}: must be a bare safe .json basename"
                        )
                    if candidate_name.lower().startswith(f"{canonical.lower()}-"):
                        filename = candidate_name
                    else:
                        stem_slug = _shortcut_slug(Path(candidate_name).stem)
                        filename = f"{canonical}-{stem_slug}.json"
                if not _is_safe_shortcut_basename(filename):
                    raise ValueError(f"Invalid shortcut-start output filename: {filename!r}")
                raw_name = body.get("name")
                if raw_name is not None and not isinstance(raw_name, str):
                    raise ValueError("name must be a string")
                name = str(raw_name or "").strip() or Path(filename).stem
                candidate_doc = {
                    "version": body.get("version", 1),
                    "track": body_track if (body_track is not None and body_track.strip()) else canonical,
                    "name": name,
                    "spawns": body.get("spawns"),
                }
                document = _validate_shortcut_doc(candidate_doc, canonical, filename)
            except (ValueError, UnicodeDecodeError) as error:
                self._json(400, {"error": str(error)})
                return
            except RuntimeError as error:
                self._json(500, {"error": str(error)})
                return
            shortcut_dir.mkdir(parents=True, exist_ok=True)
            path = (shortcut_dir / filename).resolve()
            if path.parent != shortcut_dir:
                self._json(400, {"error": "Invalid shortcut-start output path"})
                return
            temporary = None
            try:
                with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=shortcut_dir,
                                                 prefix=".shortcut-starts-", suffix=".tmp", delete=False) as handle:
                    json.dump(document, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                    temporary = Path(handle.name)
                temporary.replace(path)
            except OSError as error:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                self._json(500, {"error": f"Save failed: {error}"})
                return
            self._json(200, {
                "ok": True,
                "id": path.stem,
                "file": path.name,
                "track": canonical,
                "name": document["name"],
                "data": document,
            })

        def do_POST(self):
            request = urlsplit(self.path)
            route = unquote(request.path)
            if route == "/api/shortcut-starts":
                self._save_shortcut_start(request)
                return
            if route != "/api/virtual-walls":
                self.send_error(501)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > VIRTUAL_WALL_LIMIT:
                self._json(413, {"error": "가상 벽 요청이 비어 있거나 1 MB를 초과했습니다"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("가상 벽 요청은 JSON 객체여야 합니다")
                track = parse_qs(request.query).get("track", [body.get("track", "")])[0]
                if body.get("track") not in (None, track):
                    raise ValueError("요청 본문의 트랙과 쿼리 파라미터가 일치하지 않습니다")
                canonical = resolve_canonical_track(track)
                document = virtual_wall_document(canonical, body.get("name"), body.get("walls"))
            except (ValueError, UnicodeDecodeError) as error:
                self._json(400, {"error": str(error)})
                return
            virtual_dir.mkdir(parents=True, exist_ok=True)
            path = virtual_dir / f"{canonical}-vw-{document['slug']}.json"
            temporary = None
            try:
                with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=virtual_dir,
                                                 prefix=".virtual-walls-", suffix=".tmp", delete=False) as handle:
                    json.dump(document, handle, ensure_ascii=False, separators=(",", ":"))
                    temporary = Path(handle.name)
                temporary.replace(path)
            except OSError as error:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                self._json(500, {"error": f"저장 실패: {error}"})
                return
            self._json(200, {"ok": True, "id": path.stem, "mapId": path.stem,
                             "slug": document["slug"], "count": len(document["walls"])})

        def _get(self, head=False):
            request = urlsplit(self.path)
            route = unquote(request.path)
            if "\\" in route or ".." in route.split("/"):
                self.send_error(404)
                return
            if route == "/api/virtual-walls":
                self._virtual_walls(request, head)
                return
            if route == "/api/shortcut-starts":
                self._shortcut_starts(request, head)
                return
            if route in ("/api/sections", "/api/tracks"):
                if route == "/api/tracks":
                    payload = catalog
                else:
                    track = parse_qs(request.query).get("track", [default_track])[0]
                    if not valid_track_id(track):
                        self.send_error(404, "Invalid track ID")
                        return
                    # No filenames are constructed from this request. Resource
                    # existence and exact variant path are checked in the native
                    # browser catalog, never guessed from the requested ID.
                    payload = sections.get(track) or runtime_section_payload(track)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head:
                    self.wfile.write(payload)
                return
            if route == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            target = local_files.get(route)
            if re.fullmatch(r"/chunks/[A-Za-z0-9_-]+\.js", route):
                candidate = (bundle.parent / route.lstrip("/")).resolve()
                if candidate.is_relative_to((bundle.parent / "chunks").resolve()) and candidate.is_file():
                    target = candidate
            if route.startswith("/img/"):
                track = route[len("/img/"):]
                if not valid_track_id(track):
                    self.send_error(404, "Invalid preview ID")
                    return
                canonical = resolve_canonical_track(track).lower()
                raw_key = track.lower()
                candidates = []
                for base_key in dict.fromkeys((raw_key, canonical)):
                    keys = [base_key]
                    if base_key.endswith("_rvs"):
                        keys.append(base_key[:-4])
                    for k in keys:
                        candidates.append(k)
                        for prefix in ("tw_", "tw_facelift_", "cn_", "kr_"):
                            candidates.append(prefix + k)
                            if k.startswith(prefix):
                                candidates.append(k[len(prefix):])
                target = next((previews[k] for k in dict.fromkeys(candidates) if k in previews), None)
                if target is None:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Content-Length", str(len(MISSING_PREVIEW)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    if not head:
                        self.wfile.write(MISSING_PREVIEW)
                    return
            if target is None and route.startswith(("/p3553/", "/__p3553/", "/assets/")):
                for directory in resource_dirs:
                    candidate = (directory / route.lstrip("/")).resolve()
                    if candidate.is_relative_to(directory.resolve()) and candidate.is_file():
                        target = candidate
                        break
            if target is None or not target.is_file():
                self.send_error(404)
                return
            size = target.stat().st_size
            try:
                start, end, partial = byte_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if target.suffix in (".js", ".mjs"):
                content_type = "text/javascript; charset=utf-8"
            length = max(0, end - start + 1)
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not head:
                try:
                    with target.open("rb") as source:
                        source.seek(start)
                        remaining = length
                        while remaining:
                            chunk = source.read(min(remaining, 1 << 20))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=ROOT,
                        help="Existing share checkout: game sources, node_modules and site (read-only)")
    parser.add_argument("--track", default="beach_R04", help="Default map ID from the native resource catalog")
    parser.add_argument("--sections", type=Path, help="Override the default track's existing 2D JSON export (read-only)")
    parser.add_argument("--port", type=int, default=8799)
    args = parser.parse_args()
    if not valid_track_id(args.track):
        parser.error("Invalid --track ID")
    resource_root = args.resource_root.resolve()
    client = resource_root / "webclone" / "KartSim-src" / "client"
    if not (client / "node_modules" / "esbuild").is_dir():
        parser.error("Game sources/esbuild not found. Set --resource-root to an existing installed checkout.")
    sections, section_paths = {}, {}
    for track in dict.fromkeys([*LEGACY_TRACKS, args.track] if args.sections else LEGACY_TRACKS):
        sections_path = ((args.sections if track == args.track else None)
                         or resource_root / "webclone" / "rl" / "section-visualizer" / f"{track}.json")
        if not sections_path.is_file():
            if args.sections and track == args.track:
                parser.error(f"{track}.json not found. Set --sections to the existing 2D export; this tool never generates it.")
            continue
        sections[track] = section_payload(sections_path, track)
        section_paths[track] = sections_path.resolve()
    cache = ROOT / ".cache" / "map-viewer"
    cache.mkdir(parents=True, exist_ok=True)
    bundle = cache / "viewer.js"
    node = resource_root / ".tools" / "node" / "node.exe"
    node_command = str(node) if node.is_file() else shutil.which("node")
    if not node_command:
        parser.error("Node.js is required")
    subprocess.run([node_command, str(HERE / "build.mjs"), str(client), str(bundle)],
                   cwd=ROOT, check=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(
        resource_root, bundle, sections, args.track,
        ROOT / "webclone" / "rl" / "virtual-walls",
        ROOT / "webclone" / "rl" / "shortcut-starts"))
    print(f"3D section viewer: http://127.0.0.1:{args.port}/", flush=True)
    print(f"Read-only game/resources: {resource_root}", flush=True)
    print("Maps: discovered from mounted native resource metadata; runtime snapshots stay in browser memory", flush=True)
    for track, sections_path in section_paths.items():
        print(f"Read-only section export [{track}]: {sections_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()