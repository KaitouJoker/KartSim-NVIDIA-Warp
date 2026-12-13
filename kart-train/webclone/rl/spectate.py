"""Merge any number of KSV recordings and publish the result to the replay library."""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import config
import model_store
import newmap
import race_options
import virtual_walls

HERE = Path(__file__).resolve().parent
SPECTATE = config.LOCAL / "spectate"
REPLAYS = config.LOCAL / "replays"
MAX_KSV = 32 * 1024 * 1024
MAX_UPLOAD = 64 * 1024 * 1024
MAX_LAPS = 20
MAPS = config.RL / "maps.json"
BUNDLE_LOCK = threading.Lock()
MERGED: dict[str, tuple[Path, str]] = {}


def _node() -> str:
    bundled = config.TOOLS / "node" / ("node.exe" if os.name == "nt" else "bin/node")
    node = str(bundled) if bundled.is_file() else shutil.which("node")
    if not node:
        raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행하세요.")
    return node


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"병합 프로그램에 필요한 파일이 없습니다: {source.name}")
    if not target.is_file() or target.read_bytes() != source.read_bytes():
        target.write_bytes(source.read_bytes())


def bundle() -> Path:
    """Copy the merge sources next to the game client and bundle them once."""
    client = config.CLIENT
    if not (client / "node_modules" / "esbuild" / "package.json").is_file():
        raise RuntimeError("게임 프론트엔드 의존성이 아직 설치되지 않았습니다. 먼저 setup을 실행해 설치를 완료하세요.")
    target = client / "ksv-merge.mjs"
    with BUNDLE_LOCK:
        sources = [
            (config.BENCH / "esbuild-bench.mjs", client / "esbuild-bench.mjs"),
            (config.BENCH / "ksv-merge.ts", client / "ksv-merge.ts"),
            (config.WEBCLONE / "race" / "race-format.mjs", client / "race-format.mjs"),
        ]
        for source, destination in sources:
            _copy(source, destination)
        newest = max(source.stat().st_mtime for source, _ in sources)
        if not target.is_file() or target.stat().st_mtime < newest:
            done = subprocess.run([_node(), "esbuild-bench.mjs", "ksv-merge.ts", "ksv-merge.mjs"],
                                  cwd=client, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=60)
            if done.returncode or not target.is_file():
                detail = (done.stderr or done.stdout).strip()[-600:]
                raise RuntimeError(f"병합 프로그램 번들링 실패: {detail or '프로젝트 설치 프로그램을 다시 실행하세요.'}")
    return target


def _file(item, label: str) -> tuple[str, bytes]:
    if not isinstance(item, dict):
        raise ValueError(f"{label}번째 KSV 파일을 선택하세요.")
    name = Path(str(item.get("name") or "").strip()).name
    if not name or not name.lower().endswith(".ksv"):
        name = f"{label}.ksv"
    encoded = item.get("data")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(f"{label}번째 KSV 파일이 비어 있습니다.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError(f"{label}번째 KSV 파일의 내용이 완전하지 않습니다.") from None
    if not data:
        raise ValueError(f"{label}번째 KSV 파일이 비어 있습니다.")
    if len(data) > MAX_KSV:
        raise ValueError(f"{label}번째 KSV 파일이 32 MB를 초과합니다.")
    return name, data


def _map(track: str) -> dict:
    try:
        entries = json.loads(MAPS.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    wanted = track.lower()
    return next((entry for entry in entries if str(entry.get("track", "")).lower() == wanted), {})


def _safe_track(track: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", track).strip("-") or "track"


def _kart_name(kart: int) -> str:
    if kart == 0:
        return "연습용 카트 V1"
    try:
        catalog = json.loads((config.API / "api_shop_catalog.json").read_text("utf-8"))
        return next(item["name"] for item in catalog["items"]
                    if item.get("kind") == "kart" and item.get("itemId") == kart)
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        return f"카트 {kart}"


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _node_json(command: list[str], cwd: Path, timeout: int, label: str) -> dict:
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    if done.returncode:
        detail = (done.stderr or done.stdout).strip()[-800:]
        raise ValueError(detail or f"{label}에 실패했습니다.")
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        raise ValueError(f"{label}에서 읽을 수 있는 결과가 반환되지 않았습니다.") from None


def inspect_bytes(name: str, data: bytes) -> dict:
    if not data or len(data) > MAX_KSV:
        raise ValueError("KSV 파일이 비어 있거나 32 MB를 초과합니다.")
    with tempfile.TemporaryDirectory(prefix="kart-spectate-inspect-") as folder:
        path = Path(folder) / "first.ksv"
        path.write_bytes(data)
        return _node_json([_node(), str(bundle()), "--inspect", str(path), "--inspect-label", name],
                          config.CLIENT, 30, "KSV 읽기")


def evolution_files(job: str) -> list[Path]:
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", job):
        raise ValueError("학습 작업 이름이 유효하지 않습니다.")
    folder = model_store.records_dir(job, runs_dir=config.FARM_RUNS)
    return sorted(path for path in folder.glob("*.ksv") if not path.name.startswith(".")) if folder.is_dir() else []


def _evolution_signature(job: dict) -> tuple[str, int, str, str, str]:
    """The fields that must match before two training runs can share one evolution race."""
    return (str(newmap.option(job, "--map", "village_R01")).lower(), newmap.kart_of(job),
            *newmap.race_of(job))


def evolution_chain(job: str, data, memo: dict | None = None) -> list[str]:
    """Compatible task names from the oldest ancestor to this job, never crossing a settings change."""
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", job):
        raise ValueError("학습 작업 이름이 유효하지 않습니다.")
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, dict) or job not in jobs:
        raise ValueError("패널에서 이 학습 작업을 찾을 수 없습니다.")
    if memo is not None and job in memo:
        return list(memo[job])
    import task_lineage

    found = task_lineage.build(job, data, config.FARM_RUNS)
    if found is None:
        raise ValueError("패널에서 이 학습 작업을 찾을 수 없습니다.")
    try:
        wanted = _evolution_signature(jobs[job])
    except ValueError as error:
        raise ValueError(f"학습 작업의 경기 설정을 인식할 수 없습니다: {error}") from None
    chain = []
    for node in found["nodes"]:
        name = node["name"]
        candidate = jobs.get(name)
        if not isinstance(candidate, dict):
            break
        try:
            same = _evolution_signature(candidate) == wanted
        except ValueError:
            same = False
        if not same:
            break
        chain.append(name)
    chain.reverse()
    if memo is not None:
        memo[job] = list(chain)
    return chain


def evolution_count(job: str, data, memo: dict | None = None) -> int:
    return sum(len(evolution_files(name)) for name in evolution_chain(job, data, memo))


def _record_detail(path: Path) -> dict | None:
    try:
        detail = json.loads(path.with_suffix(".json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return detail if isinstance(detail, dict) else None


def _base_track(value) -> str:
    """Map a trainer resource name such as beach_R04-track.1s back to its track ID."""
    name = Path(str(value).strip()).name
    name = re.sub(r"(?:-track)?\.1s$", "", name, flags=re.IGNORECASE)
    return virtual_walls.base_track(name).lower()


def _same_race_label(recorded: str, expected: str, race_tuple=None) -> bool:
    """Match race labels across CN/KO localizations and packed-worker flying-pet #id fallbacks."""
    if recorded == expected:
        return True
    if race_tuple is None:
        return False
    norm = race_options.normalize(*race_tuple)
    parts = [p.strip() for p in recorded.split("·") if p.strip()]
    if len(parts) < 3 or tuple(parts[:3]) != tuple(norm[:3]):
        return False
    tail = " · ".join(parts[3:])
    has_build = ("튜닝" in tail) or ("改装" in tail)
    expect_build = bool(race_options.build_of(norm))
    if has_build != expect_build:
        return False
    has_pet = ("플라잉 펫" in tail) or ("飞宠" in tail)
    expect_pet = race_options.pet_of(norm)
    if has_pet != bool(expect_pet):
        return False
    if expect_pet:
        m = re.search(r"(?:플라잉 펫|飞宠)\s*#(\d+)", tail)
        if m and int(m.group(1)) != expect_pet:
            return False
    return True


def _check_record(detail: dict | None, path: Path, track: str, kart: int, race_label: str, race_tuple=None) -> None:
    """Reject a sidecar that names another map, kart or race instead of silently mixing it in."""
    if not detail:
        return
    if "track" in detail and _base_track(detail["track"]) != track:
        raise ValueError(f"진화 리플레이 {path.name}의 트랙이 현재 학습 체인과 일치하지 않아 병합을 중단했습니다.")
    if "kart" in detail:
        try:
            recorded_kart = int(detail["kart"])
        except (TypeError, ValueError):
            recorded_kart = None
        if recorded_kart != kart:
            raise ValueError(f"진화 리플레이 {path.name}의 카트가 현재 학습 체인과 일치하지 않아 병합을 중단했습니다.")
    if "race" in detail and isinstance(detail["race"], str) and not _same_race_label(detail["race"], race_label, race_tuple):
        raise ValueError(f"진화 리플레이 {path.name}의 경기 모드 및 속도 등급이 현재 학습 체인과 일치하지 않아 병합을 중단했습니다.")


# Default comparison size is 8 (the game's standard grid), while merged KSV startSlot supports up to 256 racers.
EVOLUTION_LIMIT = 8
EVOLUTION_MAX = 256


def evolution_records(job: str, data) -> list[dict]:
    """Every record-breaking race of the training chain, oldest first.

    Each is {path, job, generation, label, round, seconds}; round and seconds are None when the sidecar is unreadable."""
    records = []
    for generation, name in enumerate(evolution_chain(job, data), 1):
        for path in evolution_files(name):
            detail = _record_detail(path)
            label, number, seconds = f"G{generation}-{path.stem}", None, None
            if detail:
                try:
                    number, seconds = int(detail["round"]), float(detail["seconds"])
                    label = f"G{generation}-R{number} · {seconds:.2f}s"
                except (KeyError, TypeError, ValueError):
                    number = seconds = None
            records.append({"path": path, "detail": detail, "job": name, "generation": generation,
                            "label": label[:64], "round": number, "seconds": seconds})
    return records


def evolution_recent(job: str, data, count=EVOLUTION_LIMIT) -> list[dict]:
    """The newest `count` records of the chain (1 to min(total, EVOLUTION_MAX)), newest first."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= EVOLUTION_MAX:
        raise ValueError(f"한 번에 1개에서 최대 {EVOLUTION_MAX}개의 학습 기록을 동시에 합성할 수 있습니다.")
    records = evolution_records(job, data)
    if not records:
        return []
    if count > len(records):
        raise ValueError(f"요청한 합성 수({count}개)가 현재 리플레이 개수({len(records)}개)를 초과했습니다. 1개에서 {len(records)}개 사이로 입력하세요.")
    return records[-count:][::-1]


def evolution_summary(job: str, data) -> dict:
    """What the panel offers to watch: how many records the chain has, and up to EVOLUTION_MAX newest ones."""
    records = evolution_records(job, data)
    recent = records[-EVOLUTION_MAX:][::-1]
    return {"ok": True, "job": job, "total": len(records), "limit": EVOLUTION_MAX,
            "defaultCount": EVOLUTION_LIMIT, "maxLimit": EVOLUTION_MAX,
            "recent": [{key: row[key] for key in ("job", "generation", "label", "round", "seconds")} for row in recent]}


def merge_evolution(job: str, data, count=EVOLUTION_LIMIT) -> dict:
    """One race of the newest `count` records of the training chain (up to min(total, EVOLUTION_MAX)), the newest in front."""
    chosen = evolution_recent(job, data, count)
    target = data["jobs"][job]
    track = virtual_walls.base_track(
        str(newmap.option(target, "--map", "village_R01"))).lower()
    kart = newmap.kart_of(target)
    race_tuple = newmap.race_of(target)
    race_label = race_options.label(*race_tuple)
    files, players = [], []
    for record in chosen:
        path = record["path"]
        _check_record(record["detail"], path, track, kart, race_label, race_tuple)
        files.append({"name": path.name, "data": base64.b64encode(path.read_bytes()).decode("ascii")})
        players.append(record["label"])
    if not files:
        raise ValueError("이 학습 체인에는 아직 기록을 경신한 KSV가 없습니다. 다음 타임어택에서 최고 기록을 경신한 뒤 다시 시도하세요.")
    return merge_payload({"files": files, "players": players, "kart": kart,
                          "kartName": _kart_name(kart)})


def merge_payload(payload) -> dict:
    """Accept {files:[{name,data},...]} with base64 KSV data."""
    if not isinstance(payload, dict):
        raise ValueError("요청 내용이 유효하지 않습니다.")
    items = payload.get("files")
    if not isinstance(items, list):
        items = [payload.get("first"), payload.get("second")] if payload.get("first") and payload.get("second") else []
    if len(items) < 1:
        raise ValueError("최소 1개의 KSV 파일을 업로드하세요.")
    files = [_file(item, str(index + 1)) for index, item in enumerate(items)]
    if sum(len(data) for _, data in files) > MAX_UPLOAD:
        raise ValueError("KSV 파일의 총 크기가 64 MB를 초과합니다.")
    players = payload.get("players")
    if players is not None:
        if not isinstance(players, list) or len(players) != len(files):
            raise ValueError("드라이버 이름 목록과 KSV 파일 수가 일치하지 않습니다.")
        players = [str(name).strip()[:64] or f"드라이버 {index + 1}" for index, name in enumerate(players)]
    kart = payload.get("kart")
    if kart is not None and (isinstance(kart, bool) or not isinstance(kart, int) or kart < 0):
        raise ValueError("KSV 카트 ID가 유효하지 않습니다.")
    kart_name = payload.get("kartName")
    if kart_name is not None and not isinstance(kart_name, str):
        raise ValueError("KSV 카트 이름이 유효하지 않습니다.")

    first_name, first_data = files[0]
    first_info = inspect_bytes(first_name, first_data)
    track = str(first_info.get("trackName") or "").strip()
    if not track:
        raise ValueError("KSV에 트랙 ID가 없습니다.")
    meta = _map(track)
    laps = meta.get("laps") if isinstance(meta.get("laps"), int) else 0
    laps = min(MAX_LAPS, max(1, laps or 2))
    display = str(meta.get("name") or track)

    with tempfile.TemporaryDirectory(prefix="kart-ksv-merge-") as folder:
        scratch = Path(folder)
        merged_path, race_path, summary_path = scratch / "merged.ksv", scratch / "merged.json", scratch / "summary.json"
        command = [_node(), str(bundle())]
        for index, (name, data) in enumerate(files):
            path = scratch / f"input-{index:03d}.ksv"
            path.write_bytes(data)
            command.extend(["--input", str(path), "--label", name])
        for name in players or []:
            command.extend(["--player", name])
        command.extend(["--ksv", str(merged_path), "--race", str(race_path), "--summary", str(summary_path),
                        "--laps", str(laps), "--track-name", display])
        if kart is not None:
            command.extend(["--kart", str(kart)])
        if kart_name:
            command.extend(["--kart-name", kart_name[:64]])
        summary = _node_json(command, config.CLIENT, 300, "KSV 병합")
        merged = merged_path.read_bytes()
        race = json.loads(race_path.read_text("utf-8"))
        if not merged or not race:
            raise ValueError("병합 프로그램이 완전한 결과를 생성하지 못했습니다.")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    token = hashlib.sha256(merged + stamp.encode("utf-8")).hexdigest()[:8]
    stem = f"{'KSV병합' if len(files) > 1 else 'KSV리플레이'}-{_safe_track(track)}-{stamp}-{token}"
    ksv_name, replay_name = stem + ".ksv", stem + ".json"
    ksv_path, replay_path = SPECTATE / ksv_name, REPLAYS / replay_name
    _atomic(ksv_path, merged)
    replay = dict(race)
    replay.setdefault("metadata", {})["replay"] = {
        **(replay.get("metadata", {}).get("replay") or {}),
        "source": "dual-ksv", "mergedKsv": ksv_name,
        "inputs": [name for name, _data in files],
    }
    _atomic(replay_path, json.dumps(replay, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    ksv_id = hashlib.sha256(ksv_name.encode("utf-8")).hexdigest()[:20]
    replay_id = hashlib.sha256(replay_name.encode("utf-8")).hexdigest()[:20]
    MERGED[ksv_id] = (ksv_path, ksv_name)
    for old in list(MERGED)[:-12]:
        del MERGED[old]
    ticks = int(race["metadata"]["ticks"])
    tick_ms = int(race["metadata"]["tickMs"])
    seconds = ticks * tick_ms / 1000
    winner = next((row for row in race.get("standings", []) if row.get("raceMs") is not None), {})
    return {
        "ok": True,
        "summary": summary,
        "ksv": {"id": ksv_id, "name": ksv_name, "download": f"/api/spectate-ksv?id={ksv_id}"},
        "replay": {"id": replay_id, "name": replay_name[:-5], "track": race["metadata"]["track"],
                   "kart": race["metadata"]["kart"], "participants": len(race.get("participants", [])),
                   "laps": race["metadata"]["laps"], "seconds": seconds, "durationSeconds": seconds,
                   "finished": True, "raceMs": winner.get("raceMs"), "source": "dual-ksv",
                   "url": f"/race/?id={replay_id}"},
    }


def delete_merged(name) -> bool:
    """Delete one generated merged KSV without allowing a path outside its folder."""
    if not isinstance(name, str) or not name.strip():
        return False
    path = SPECTATE / Path(name).name
    if not path.is_file() or not path.resolve().is_relative_to(SPECTATE.resolve()):
        return False
    path.unlink()
    for ident, (candidate, filename) in list(MERGED.items()):
        if filename == path.name or candidate == path:
            del MERGED[ident]
    return True


def download(ident: str) -> tuple[Path, str]:
    if not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{20}", ident):
        raise KeyError("병합된 KSV가 존재하지 않습니다")
    found = MERGED.get(ident)
    if found and found[0].is_file():
        return found
    if SPECTATE.is_dir():
        for path in SPECTATE.glob("*.ksv"):
            if hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:20] == ident:
                return path, path.name
    raise KeyError("병합된 KSV가 존재하지 않습니다")
