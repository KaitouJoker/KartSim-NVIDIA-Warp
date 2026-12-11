"""키 입력 표준: 이 저장소의 모든 도구가 읽고 쓰는 단일 키 입력 JSON (저장소 루트의 FINGERING_STANDARD.md 참고).

webclone/live/live-trajectory.ts(웹 페이지 및 Node 도구), 게임의 AI 랭킹 파서
(client/src/timeattack/ai-input-file.ts) 및 서버(server-go/internal/data/airuns/input.go)와 동일한 규칙을 따르며,
webclone/live/fingering-cases.json의 공용 테스트 케이스로 일관성을 유지합니다.

  python webclone/rl/fingering.py check 파일.json            표준 파일인지, AI 랭킹에 등록 가능한지 확인
  python webclone/rl/fingering.py upgrade 구버전키입력.json  표준 이전 내보내기 파일을 표준 파일로 변환
  python webclone/rl/fingering.py core 키입력.json           AI 랭킹이 읽는 핵심 데이터만 유지(훨씬 작은 파일)
  python webclone/rl/fingering.py taps 키입력.json           자동 더블 부스터로 기록된 파일에 더블 부스터 탭 추가
뒤의 세 명령은 입력 파일 옆에 (-표준.json / -경량.json / -AI랭킹.json) 또는 --output 경로에 저장하며 기존 파일을 덮어쓰지 않습니다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

FORMAT = "kart-ai-live-trajectory-v1"
TICK_MS = 16  # the tick length every export so far has been written in
# The tick lengths a standard file may be written in. A file is driven at its own: the same key events drive
# differently at another tick length (FINGERING_STANDARD.md, 帧长), so a file is never re-timed.
TICKS_MS = (16, 8)
MAX_MS = 600_000  # the longest race a standard file may hold: ten minutes
ACTIONS = (0, 1, 2, 3, 4, 5, 6, 8, 11)  # the game's DrivingAction ids a standard file may carry
MAX_TICKS = MAX_MS // TICK_MS  # ten minutes of 16 ms ticks
MAX_EDGES = 64  # per tick
MAX_BYTES = 8 * 1024 * 1024  # what the AI 榜 accepts
RESOURCE = "p3553"
KEYS = ("up", "down", "left", "right", "drift", "boost", "exceed")
# The order one tick's key changes are dispatched in when only held states are known (KartEnv KEY_ORDER, the page's KEYS).
EDGE_ORDER = (("up", 2), ("down", 3), ("left", 0), ("right", 1), ("drift", 4), ("boost", 5), ("exceed", 8))
EDGE_KEY = {action: key for key, action in EDGE_ORDER}
TRACK = re.compile(r"[A-Za-z0-9_]{1,64}")
VIRTUAL = re.compile(r"([A-Za-z0-9][A-Za-z0-9_-]*)-vw-([A-Za-z0-9_-]{1,32})")  # rl/virtual_walls.py: a base track plus air walls
# Tools of this project whose exports, before race.dualBoostAuto was written, came from a kart that arms its dual
# booster (双喷) by itself: the game's 自动双重加速 setting, on by default and in the training environment.
AUTO_DUAL_BOOST_SOURCES = ("training-model", "web-live", "converted-key-edges")
AUTO_DUAL_BOOST_TEXT = ("이 키 입력은 '자동 더블 부스터'가 켜진 상태로 주행한 기록입니다. 게임의 AI 랭킹에서는 자동 더블 부스터가 꺼지므로, 그대로 등록하면 더블 부스터가 누락되어 경로를 이탈하거나 벽에 충돌합니다. "
                        "먼저 더블 부스터를 키 입력으로 보정하세요(학습 패널의 'KSV 리플레이 → 키 입력'에서 이 파일을 선택해 다시 다운로드하거나, 작업 카드에서 다시 내보내기).")


def _integer(value, low, high):
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def tick_ms(data) -> int:
    """A file's tick length; 16 ms when the file names none of the standard's."""
    timing = data.get("timing") if isinstance(data, dict) else None
    value = timing.get("tickMs") if isinstance(timing, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value in TICKS_MS else TICK_MS


def max_ticks(tick: int) -> int:
    """How many ticks ten minutes are at a tick length (37,500 at 16 ms, 75,000 at 8 ms)."""
    return MAX_MS // tick


def is_fingering(data) -> bool:
    """A 指法 JSON of any age: the standard, or an export older than it."""
    return isinstance(data, dict) and data.get("format") == FORMAT and isinstance(data.get("ticks"), list) and len(data["ticks"]) > 0


def standard_problems(data) -> list[str]:
    """Why a file is not a 指法标准 file; an empty list means every tool here and the game's AI 榜 parser accept it."""
    if not isinstance(data, dict):
        return ["파일이 JSON 객체가 아닙니다"]
    problems = []
    if data.get("format") != FORMAT:
        problems.append(f"format은 {FORMAT}여야 합니다")
    timing = data.get("timing")
    declared = timing.get("tickMs") if isinstance(timing, dict) else None
    if not isinstance(declared, int) or isinstance(declared, bool) or declared not in TICKS_MS:
        problems.append("timing.tickMs는 " + " 또는 ".join(str(value) for value in TICKS_MS) + "여야 합니다")
    # A file with another tick length is read as 16 ms ticks for the rest of the check; it is not a standard file either way.
    tick_length = tick_ms(data)
    limit = max_ticks(tick_length)
    race = data.get("race") if isinstance(data.get("race"), dict) else {}
    conversion = data.get("conversion")
    source = conversion.get("sourceConfiguration") if isinstance(conversion, dict) else None
    track = race.get("trackId")
    track_ok = isinstance(track, str) and TRACK.fullmatch(track) is not None
    kart = race.get("kart").get("itemId") if isinstance(race.get("kart"), dict) else None
    if not track_ok:
        problems.append("race.trackId는 게임의 트랙 ID(영문자, 숫자, 밑줄, 최대 64자)여야 합니다")
    if not _integer(kart, 0, 65535):
        problems.append("race.kart.itemId는 0–65535 범위의 카트 ID여야 합니다")
    if not _integer(race.get("laps"), 1, 9):
        problems.append("race.laps는 1–9 사이여야 합니다")
    if not isinstance(source, dict):
        problems.append("conversion.sourceConfiguration(트랙, 카트, 서버, 속도, 리소스 버전, 개인/팀 부스터, 출발 위치)이 누락되었습니다")
    else:
        if not isinstance(source.get("track"), str) or not track_ok or source["track"].lower() != track.lower():
            problems.append("conversion.sourceConfiguration.track이 race.trackId와 일치하지 않습니다")
        if not _integer(source.get("kart"), 0, 65535) or source.get("kart") != kart:
            problems.append("conversion.sourceConfiguration.kart가 race.kart.itemId와 일치하지 않습니다")
        if not isinstance(source.get("region"), str) or not source["region"]:
            problems.append("conversion.sourceConfiguration.region에 서버 규칙(예: 国服)을 명시해야 합니다")
        if not isinstance(source.get("resourceVersion"), str) or not source["resourceVersion"]:
            problems.append("conversion.sourceConfiguration.resourceVersion에 리소스 버전(예: p3553)을 명시해야 합니다")
        if not _integer(source.get("speed"), 0, 9):
            problems.append("conversion.sourceConfiguration.speed는 0–9 범위의 속도 번호여야 합니다")
        if not isinstance(source.get("personalNitro"), bool):
            problems.append("conversion.sourceConfiguration.personalNitro는 true(개인전) 또는 false(팀전)여야 합니다")
        if not _integer(source.get("startSlot"), 0, 8):
            problems.append("conversion.sourceConfiguration.startSlot은 0–8 범위의 출발 위치여야 합니다")
    ticks = data.get("ticks")
    if not isinstance(ticks, list) or not 1 <= len(ticks) <= limit:
        return [*problems, f"ticks는 1–{limit}틱(최대 10분)이어야 합니다"]
    for index, tick in enumerate(ticks):
        if not isinstance(tick, dict) or not _integer(tick.get("tick"), index, index) or not _integer(tick.get("timeMs"), index * tick_length, index * tick_length):
            return [*problems, f"{index + 1}번째 틱의 tick / timeMs가 연속적이지 않습니다"]
        edges = tick.get("edges")
        if not isinstance(edges, list):
            return [*problems, f"{index + 1}번째 틱에 키 입력 이벤트 edges가 없습니다(이벤트가 없으면 빈 배열 작성)"]
        if len(edges) > MAX_EDGES:
            return [*problems, f"{index + 1}번째 틱의 키 입력 이벤트가 {MAX_EDGES}개를 초과했습니다"]
        for edge in edges:
            if not isinstance(edge, dict) or isinstance(edge.get("action"), bool) or edge.get("action") not in ACTIONS \
                    or not isinstance(edge.get("action"), int) or not isinstance(edge.get("down"), bool):
                return [*problems, f"{index + 1}번째 틱에 표준 외 키 입력 이벤트가 포함되어 있습니다"]
    return problems


def dual_boost_auto(data) -> bool:
    """Whether a file's keys count on the kart arming its dual booster by itself (FINGERING_STANDARD.md, 双喷).

    race.dualBoostAuto says so; a file without it is read by where it came from. False is the standard's own rule, the
    AI 榜's: the dual booster fires only when the file taps the booster key for it."""
    race = data.get("race") if isinstance(data, dict) else None
    flag = race.get("dualBoostAuto") if isinstance(race, dict) else None
    if isinstance(flag, bool):
        return flag
    source = data.get("source") if isinstance(data, dict) else None
    return isinstance(source, str) and source in AUTO_DUAL_BOOST_SOURCES


def ranking_problems(data, size: int | None = None) -> list[str]:
    """What keeps a file off the game's AI 榜 as it is today: a standard file for a 国服 p3553 race, at most 8 MiB."""
    problems = standard_problems(data)
    if problems:
        return problems
    source = data["conversion"]["sourceConfiguration"]
    if source["region"] != "国服":
        problems.append(f"AI 랭킹은 현재 중국 서버(国服) 규칙의 키 입력만 지원합니다(현재 파일: {source['region']})")
    if source["resourceVersion"] != RESOURCE:
        problems.append(f"AI 랭킹은 현재 {RESOURCE} 리소스 버전의 키 입력만 지원합니다")
    if size is not None and size > MAX_BYTES:
        problems.append("파일이 AI 랭킹의 8 MB 제한을 초과했습니다. '경량화'로 키 입력 이벤트만 남긴 뒤 다시 업로드하세요")
    return problems


def caveats(data) -> list[str]:
    """Why the game may drive these keys differently than the run that wrote them, as far as the file says."""
    race = data.get("race") if isinstance(data, dict) and isinstance(data.get("race"), dict) else {}
    notes = []
    if dual_boost_auto(data):
        notes.append("이 키 입력은 '자동 더블 부스터'가 켜진 상태로 주행한 기록입니다. AI 랭킹에서는 자동 더블 부스터가 꺼지므로, 그대로 업로드하면 더블 부스터가 누락되어 경로를 이탈하거나 벽에 충돌합니다. 먼저 더블 부스터를 키 입력으로 보정해야 합니다")
    if isinstance(race.get("build"), str) and race["build"]:
        notes.append(f"이 키 입력은 튜닝된 카트로 주행한 기록입니다(튜닝 코드 {race['build']}). AI 랭킹은 순정 카트만 사용하므로 등록 시 주행 라인과 기록이 달라집니다")
    if isinstance(race.get("trainingMap"), str) and race["trainingMap"]:
        notes.append(f"이 키 입력은 투명 벽이 있는 연습 맵 {race['trainingMap']}에서 주행한 기록이며, 실제 게임에는 해당 벽이 없습니다")
    return notes


def _held(tick, index):
    keys = tick.get("keys")
    if not isinstance(keys, dict) or any(not isinstance(keys.get(key), bool) for key in KEYS):
        raise ValueError(f"{index + 1}번째 틱에 키 입력 이벤트 edges와 완전한 눌림 상태 keys가 모두 없어 업그레이드할 수 없습니다.")
    return {key: keys[key] for key in KEYS}


def upgrade(data) -> dict:
    """An export older than the standard as a standard file; a standard file comes back as it is.

    The key events are worked out from the held keys, in the order the page dispatched them, and the race goes into
    conversion.sourceConfiguration. A virtual training map becomes its base track, which is the one the game has.
    Everything else in the file stays."""
    if not is_fingering(data):
        raise ValueError(f"키 입력 JSON({FORMAT})이 아닙니다.")
    if not standard_problems(data):
        return data
    race = data.get("race")
    if not isinstance(race, dict) or not isinstance(race.get("kart"), dict):
        raise ValueError("키 입력 파일에 경기 정보(race)가 없어 업그레이드할 수 없습니다.")
    result = dict(data)
    race = dict(race)
    virtual = VIRTUAL.fullmatch(str(race.get("trackId", "")))
    if virtual:
        race.setdefault("trainingMap", race["trackId"])
        race["trackId"] = virtual[1]
    result["race"] = race
    ticks = data["ticks"]
    if any(not isinstance(tick, dict) for tick in ticks):
        raise ValueError("키 입력의 틱별 기록이 유효하지 않아 업그레이드할 수 없습니다.")
    if not all(isinstance(tick.get("edges"), list) for tick in ticks):
        before, upgraded = dict.fromkeys(KEYS, False), []
        for index, tick in enumerate(ticks):
            held = _held(tick, index)
            edges = [{"action": action, "down": held[key]} for key, action in EDGE_ORDER if held[key] != before[key]]
            upgraded.append({**tick, "edges": edges})
            before = held
        result["ticks"] = upgraded
    conversion = dict(data["conversion"]) if isinstance(data.get("conversion"), dict) else {}
    if not isinstance(conversion.get("sourceConfiguration"), dict):
        speed = race.get("speed")
        conversion["sourceConfiguration"] = {
            "track": race.get("trackId"), "kart": race["kart"].get("itemId"),
            "region": race.get("speedVersion") if isinstance(race.get("speedVersion"), str) and race.get("speedVersion") else "国服",
            "speed": speed if _integer(speed, 0, 9) else 7, "resourceVersion": RESOURCE,
            "personalNitro": not (race.get("booster") == 1 or race.get("mode") == "组队"), "startSlot": 0}
    elif virtual:
        conversion["sourceConfiguration"] = {**conversion["sourceConfiguration"], "track": race["trackId"]}
    result["conversion"] = conversion
    left = standard_problems(result)
    if left:
        raise ValueError("이 키 입력은 표준 형식으로 업그레이드할 수 없습니다: " + "; ".join(left))
    return result


def core(data) -> dict:
    """The standard core of a file, without the diagnostic extensions: what the game's AI 榜 reads, and nothing else.

    The core cannot say that its keys count on the automatic dual booster, and the AI 榜 would drive such keys
    differently, so a file that does is refused until the taps are in it (fingering_sim.dual_boost_taps)."""
    if dual_boost_auto(data):
        raise ValueError(AUTO_DUAL_BOOST_TEXT)
    data = upgrade(data)
    source = data["conversion"]["sourceConfiguration"]
    return {"format": FORMAT, "timing": {"tickMs": tick_ms(data)},
            "conversion": {"sourceConfiguration": {key: source[key] for key in
                                                   ("track", "kart", "region", "speed", "resourceVersion", "personalNitro", "startSlot")}},
            "race": {"trackId": data["race"]["trackId"], "kart": {"itemId": data["race"]["kart"]["itemId"]}, "laps": data["race"]["laps"]},
            "ticks": [{"tick": tick["tick"], "timeMs": tick["timeMs"],
                       "edges": [{"action": edge["action"], "down": edge["down"]} for edge in tick["edges"]]} for tick in data["ticks"]]}


def describe(data, size: int | None = None) -> dict:
    """What the panel and the command line say about a file."""
    if not is_fingering(data):
        return {"fingering": False, "standard": False, "ranked": False, "problems": [f"키 입력 JSON({FORMAT})이 아닙니다"], "ranking": [],
                "dualBoostAuto": False, "caveats": []}
    problems = standard_problems(data)
    ranking = [] if problems else ranking_problems(data, size)
    race = data.get("race") if isinstance(data.get("race"), dict) else {}
    ticks = data["ticks"]
    events = sum(len(tick.get("edges") or ()) for tick in ticks if isinstance(tick, dict))
    upgradable = not problems
    if problems:
        try:
            upgrade(data)
            upgradable = True
        except (ValueError, TypeError, KeyError):
            upgradable = False
    return {"fingering": True, "standard": not problems, "ranked": not problems and not ranking, "problems": problems,
            "ranking": ranking, "upgradable": upgradable, "track": race.get("trackId"),
            "kart": race.get("kart", {}).get("itemId") if isinstance(race.get("kart"), dict) else None,
            "laps": race.get("laps"), "ticks": len(ticks), "tickMs": tick_ms(data), "seconds": len(ticks) * tick_ms(data) / 1000,
            "events": events,
            "source": data.get("source"), "dualBoostAuto": dual_boost_auto(data), "caveats": caveats(data)}


def encode(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "upgrade", "core", "taps"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    raw = args.input.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, ValueError):
        raise SystemExit("유효한 UTF-8 JSON 파일이 아닙니다.") from None
    if args.command == "check":
        report = describe(data, len(raw))
        if not report["fingering"]:
            raise SystemExit(report["problems"][0])
        print(f"{report['track']} · 카트 {report['kart']} · {report['laps']}랩 · {report['ticks']}틱(틱당 {report['tickMs']}ms, {report['seconds']:.2f}초) · 키 입력 이벤트 {report['events']}개")
        if report["standard"]:
            print("키 입력 표준에 적합합니다.")
            if not report["ranked"]:
                print("AI 랭킹에 등록할 수 없습니다: " + "; ".join(report["ranking"]))
            elif report["dualBoostAuto"]:
                print("AI 랭킹에서 이 파일을 받을 수는 있지만 실제 주행 결과가 달라집니다(아래 참고). 더블 부스터 키 입력 보정: python webclone/rl/fingering.py taps <파일>")
            else:
                print("게임의 AI 랭킹에 바로 업로드할 수 있습니다.")
            for note in report["caveats"]:
                print("주의: " + note + ".")
            return 0
        print("키 입력 표준에 맞지 않습니다: " + "; ".join(report["problems"]))
        if not report["upgradable"]:
            print("누락된 내용을 복원할 수 없어 자동 업그레이드가 불가능합니다.")
        elif report["dualBoostAuto"]:
            print("표준 제정 이전에 내보낸 구버전 키 입력이며 자동 더블 부스터가 켜진 상태로 주행했습니다. 업그레이드 및 더블 부스터 키 입력 보정: python webclone/rl/fingering.py taps <파일>")
        else:
            print("표준 제정 이전에 내보낸 구버전 키 입력이며 업그레이드할 수 있습니다: python webclone/rl/fingering.py upgrade <파일>")
        return 1
    try:
        if args.command == "taps":
            import fingering_sim  # the only command that drives the kart: it needs the installed game client
            result, summary = fingering_sim.dual_boost_taps(data)
            print(fingering_sim.taps_text(summary))
        else:
            result = upgrade(data) if args.command == "upgrade" else core(data)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.command == "upgrade" and dual_boost_auto(result):
        print("주의: " + caveats(result)[0] + ".")
    suffix = {"upgrade": "-표준.json", "core": "-경량.json", "taps": "-AI랭킹.json"}[args.command]
    output = (args.output or args.input.with_name(args.input.stem + suffix)).resolve()
    if output == args.input.resolve() or output.exists():
        raise SystemExit(f"출력 파일이 이미 존재하거나 입력 파일과 동일합니다. 덮어쓰지 않도록 --output으로 다른 경로를 지정하세요: {output}")
    with output.open("xb") as stream:
        stream.write(encode(result))
    print(f"저장 완료: {output}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    raise SystemExit(main())
