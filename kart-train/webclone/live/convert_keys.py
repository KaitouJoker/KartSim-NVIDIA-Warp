"""순서화된 키 엣지 JSON을 로컬에서 가져올 수 있는 틱별 기록(실제 로컬 시뮬레이션 상태 포함)으로 독립 변환합니다.

python webclone/live/convert_keys.py "input.json" [--output "output.json"] [--duration-ms 92320]
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIENT = HERE.parent / "KartSim-src" / "client"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--duration-ms", type=int, help="원본 기록 종료 시간(기본값: 파일명에서 시간 파싱, 없으면 마지막 이벤트 다음 프레임)")
    parser.add_argument("--laps", type=int, default=0, help="기본값: 로컬 트랙의 랩 수 사용")
    args = parser.parse_args()
    if args.duration_ms is not None and args.duration_ms <= 0:
        parser.error("--duration-ms는 양의 정수여야 합니다")
    if args.laps < 0:
        parser.error("--laps는 음수일 수 없습니다")
    source = args.input.resolve()
    output = (args.output or source.with_name(source.stem + "-로컬리플레이.json")).resolve()
    if source == output or output.exists():
        parser.error("출력 파일이 이미 존재하거나 입력 파일과 동일합니다. 다른 --output 경로를 지정하세요(기존 파일은 덮어쓰지 않습니다)")
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    track = data.get("configuration", {}).get("track", "")
    if not isinstance(track, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", track):
        parser.error("입력에 유효한 configuration.track이 없습니다")
    duration = args.duration_ms
    if duration is None:
        match = re.search(r"(\d+)[分분](\d+)[秒초](\d{3})", source.stem)
        if match:
            minutes, seconds, millis = map(int, match.groups())
            duration = (minutes * 60 + seconds) * 1000 + millis
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CLIENT, text=True).strip()
    if data.get("configuration", {}).get("gameRevision") != revision:
        parser.error("기록된 게임 소스 버전이 로컬과 달라 신뢰할 수 있는 상태를 생성할 수 없습니다")
    sys.path.insert(0, str(HERE.parent / "rl"))
    import train
    train.prepare(track)
    for name in ("convert-key-edges.ts", "live-trajectory.ts"):
        shutil.copyfile(HERE / name, CLIENT / name)
    shutil.copyfile(HERE.parent / "bench" / "action-space.ts", CLIENT / "action-space.ts")
    subprocess.run(["node", "esbuild-bench.mjs", "convert-key-edges.ts", "convert-key-edges.mjs"], cwd=CLIENT, check=True)
    # The converter validates fully before the final output is installed; never overwrite source/output.
    with tempfile.TemporaryDirectory(prefix="kart-key-convert-") as scratch:
        temporary = Path(scratch) / "converted.json"
        subprocess.run(["node", "convert-key-edges.mjs", str(source), str(temporary), str(duration or 0),
                        str(args.laps), source.name, revision], cwd=CLIENT, check=True)
        with output.open("xb") as stream:
            stream.write(temporary.read_bytes())
    print(f"변환 완료: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"변환 실패: {error}") from error
