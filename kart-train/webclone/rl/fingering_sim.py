"""The part of 指法标准 that has to drive the kart: putting the dual-booster taps into a file.

A file recorded with 自动双喷 (the training environment, the offline page) has no key presses for its dual boosters;
the game's AI 榜 turns 自动双喷 off, so there the kart misses them and leaves the line. bench/fingering-dual-boost.ts
replays the file both ways in the training environment and writes the taps into it when the two replays agree on
every tick. This module bundles and runs that program beside the installed game client.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):  # fingering.py runs from the command line too, where webclone is not on the path
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import config  # noqa: E402
import fingering  # noqa: E402

CLIENT = config.CLIENT
# What bench/fingering-dual-boost.ts is bundled from, next to the game client (the panel's KSV conversion shares them).
BENCH_SOURCES = ("fingering-dual-boost.ts", "kartenv.ts", "kart-profile.ts", "kart-build.ts", "route-shortcuts.ts",
                 "stationary-roads.ts", "rail-config.ts", "action-space.ts", "finish-context.ts", "obstacle-scene.ts",
                 "virtual-walls.mjs")
QUIET = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def node():
    bundled = config.TOOLS / "node" / ("node.exe" if os.name == "nt" else "node")
    return str(bundled) if bundled.is_file() else shutil.which("node")


def _same(source: Path, target: Path) -> bool:
    return target.is_file() and target.read_bytes() == source.read_bytes()


def _program(executable) -> None:
    """Bundle the converter when one of its sources is newer than the bundle."""
    changed = False
    for name, folder in [(name, config.BENCH) for name in BENCH_SOURCES] + [("live-trajectory.ts", config.LIVE)]:
        source, target = folder / name, CLIENT / name
        if not source.is_file():
            raise RuntimeError(f"변환 프로그램에 필요한 파일이 없습니다: {name}")
        if not _same(source, target):
            shutil.copyfile(source, target)
            changed = True
    bundle = CLIENT / "fingering-dual-boost.mjs"
    if changed or not bundle.is_file():
        build = subprocess.run([executable, "esbuild-bench.mjs", "fingering-dual-boost.ts", bundle.name], cwd=CLIENT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                               creationflags=QUIET)
        if build.returncode:
            bundle.unlink(missing_ok=True)
            raise RuntimeError("변환 프로그램 준비에 실패했습니다. 설치 프로그램을 다시 실행한 뒤 시도하세요.")


def _track(track: str) -> str:
    """The unpacked track beside the client; unpack it when this computer has not driven the map yet."""
    name = f"{track}-track.1s"
    if not (CLIENT / name).is_file():
        import train  # heavy, and only needed for a map nobody has trained or converted on here
        try:
            train.prepare(track)
        except SystemExit as error:
            raise ValueError(f"이 PC에 '{track}' 맵의 트랙 데이터가 없어 이 키 입력을 시뮬레이션할 수 없습니다: {error}") from None
    return name


def dual_boost_taps(data) -> tuple[dict, dict]:
    """The file with the booster-key taps that arm its dual boosters written in, and what the replay found.

    Raises ValueError when the file does not need them, cannot be driven here, or would not drive the same with them.
    The summary: taps, ticks, state ("finished", ...), raceMs, strayedAtTick (where the replay first left the kart
    states the file recorded, -1 never, None when the file has none)."""
    if not fingering.is_fingering(data):
        raise ValueError(f"키 입력 JSON({fingering.FORMAT})을 선택하세요.")
    if not fingering.dual_boost_auto(data):
        raise ValueError("이 키 입력은 이미 AI 랭킹 규칙(자동 더블 부스터 꺼짐)으로 기록되어 키 보정이 필요하지 않습니다.")
    standard = fingering.upgrade(data)
    track = standard["race"]["trackId"]
    executable = node()
    if not executable:
        raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행한 뒤 시도하세요.")
    _program(executable)
    track_file = _track(track)
    with tempfile.TemporaryDirectory(prefix="fingering-taps-") as scratch:
        source, output = Path(scratch) / "source.json", Path(scratch) / "taps.json"
        source.write_bytes(fingering.encode(standard))
        done = subprocess.run([executable, "fingering-dual-boost.mjs", str(source), track_file, str(output)], cwd=CLIENT,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                              creationflags=QUIET)
        if done.returncode or not output.is_file():
            lines = [line for line in (done.stderr or done.stdout).strip().splitlines() if "Warning" not in line and line.strip()]
            raise ValueError(lines[0] if lines and done.returncode == 1 else
                             "이 키 입력은 로컬에서 시뮬레이션할 수 없어 키를 보정하지 못했습니다." + ("\n" + "\n".join(lines[-6:]) if lines else ""))
        result = json.loads(output.read_text("utf-8"))
        try:
            summary = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            summary = {}
    if fingering.standard_problems(result) or fingering.dual_boost_auto(result):
        raise RuntimeError("키 보정 후의 입력이 표준에 맞지 않아 내보내지 않았습니다.")
    return result, summary


def taps_text(summary: dict) -> str:
    """What one conversion did, for the panel and the command line."""
    taps, state = summary.get("taps", 0), summary.get("state")
    text = f"자동 더블 부스터를 키 입력으로 보정했습니다: 부스터 키 탭 {taps}회를 추가했으며, AI 랭킹 규칙으로 리플레이한 결과가 원본과 프레임 단위로 일치합니다."
    if state == "finished" and isinstance(summary.get("raceMs"), (int, float)):
        text += f" 이 키 입력은 로컬 시뮬레이션에서 완주했으며 기록은 {summary['raceMs'] / 1000:.3f}초입니다."
    elif state:
        text += " 주의: 이 키 입력은 로컬 시뮬레이션에서 완주하지 못했습니다."
    strayed = summary.get("strayedAtTick")
    if isinstance(strayed, int) and strayed >= 0:
        text += f" 주의: 로컬 리플레이가 {strayed + 1}번째 프레임부터 파일에 기록된 차량 상태와 달라졌습니다. 다른 버전에서 내보낸 키 입력일 수 있으니 작업 카드에서 다시 내보내는 것을 권장합니다."
    return text
