"""비활성 트랙(학습 환경에서 아직 불러올 수 없는 트랙)을 "차단 원인"별로 분류합니다. 사용법과 배경은 docs/灰色地图-要做的准备.md를 참고하세요.

  python greymaps.py         그룹별 개수 집계(스피드 트랙, 아이템 트랙)
  python greymaps.py --md    비활성 스피드 트랙을 Markdown 표로 나열

It runs bench/track-survey.ts (the page's own track reader) over the local mirror and joins the result with the map
list of newmap.py. Nothing is changed; the survey's output is track-survey.json next to the game client.
"""
import argparse
import collections
import json
import shutil

import newmap
import train

# route surface kinds (src/world/route-tag.ts) the kart's physics does nothing with (driving/vehicle-commands.ts
# handleVehicleRouteSurfaceTag acts on rails only; the stage does the warp): weather, camera and light effects
COSMETIC = {"rain", "snow", "lensflare", "flash", "shake", "wave", "zoom", "noop", "empty"}
LABELS = {"cosmetic": "화면 효과 전용 노면 마커", "rail": "레일", "warpnext": "워프", "rider-school": "라이선스 시험 안내 지점",
          "unclosed": "웹 버전에서도 미완성된 노면 마커", "moving": "움직이는 노면", "obstacle": "움직이는 장애물(웹 버전에서는 동작)",
          "object-known": "기믹(웹 버전에서 유형 인식)",
          "object-unknown": "기믹(웹 버전에 대응 처리 없음)", "error": "트랙 파일 읽기 실패", "no-laps": "게임 트랙 목록에 랩 수 정보 없음"}


def survey():
    for name in ("kart-profile.ts", "kart-build.ts", "route-shortcuts.ts", "stationary-roads.ts", "rail-config.ts",
                 "kartenv.ts", "track-survey.ts", "obstacle-scene.ts",
                 "virtual-walls.mjs"):  # other bundles are rebuilt when a shared source is newer
        if not (train.CLIENT / name).exists() or (train.BENCH / name).read_bytes() != (train.CLIENT / name).read_bytes():
            shutil.copyfile(train.BENCH / name, train.CLIENT / name)
    train.run(["node", "esbuild-bench.mjs", "track-survey.ts", "track-survey.mjs"], train.CLIENT)
    train.run(["node", "track-survey.mjs", "track-survey.json"], train.CLIENT)
    return {row["track"]: row for row in json.loads((train.CLIENT / "track-survey.json").read_text("utf-8"))}


def features(row, found):
    """What is in the way on this map, as keys of LABELS in their order."""
    if found.get("error"):
        return ("error",)
    kinds = set(found.get("surfaceKinds", {}))
    has = {"rail" if kind == "rail-rain" else kind for kind in kinds - COSMETIC}
    if kinds & COSMETIC:
        has.add("cosmetic")
    if found.get("movingTriangles") or found.get("roadIssues"):
        has.add("moving")
    if found.get("obstacles"):
        has.add("obstacle")
    for key in found.get("runtime", {}):
        has.add("object-known" if key.endswith("known-type-not-admitted") else "object-unknown")
    if not row["laps"]:
        has.add("no-laps")
    return tuple(key for key in LABELS if key in has)


def main():
    ap = argparse.ArgumentParser(description="group the maps the training environment cannot load by what is in the way")
    ap.add_argument("--md", action="store_true", help="list the grey speed maps one by one as a Markdown table")
    args = ap.parse_args()
    found, maps = survey(), newmap.maps()
    if args.md:
        print("| 트랙 | ID | 랩 수 | 차단 원인 |\n|---|---|---|---|")
        grey = [row for row in maps if row["gameType"] == "speed" and not row["trainable"]]
        for row in sorted(grey, key=lambda row: (features(row, found.get(row["track"], {})), row["track"])):
            print(f"| {row['name']} | {row['track']} | {row['laps']} | {', '.join(LABELS[key] for key in features(row, found.get(row['track'], {})))} |")
        return
    for kind, title in (("speed", "스피드 트랙"), ("item", "아이템 트랙")):
        rows = [row for row in maps if row["gameType"] == kind]
        grey = [(row, features(row, found.get(row["track"], {}))) for row in rows if not row["trainable"]]
        print(f"{title}: 총 {len(rows)}개, 학습 가능 {len(rows) - len(grey)}개, 비활성 {len(grey)}개")
        each = collections.Counter(key for _, has in grey for key in has)
        for key in LABELS:
            if each[key]:
                print(f"  {LABELS[key]} 포함: {each[key]}개")
        print("  조합별 분류(각 트랙은 한 그룹에만 집계):")
        for combo, n in collections.Counter(has for _, has in grey).most_common():
            names = [row["track"] for row, has in grey if has == combo]
            print(f"    {n:3d}개  {' + '.join(LABELS[key] for key in combo) or '(원인 미상)'}: {', '.join(names[:8])}{' …' if n > 8 else ''}")
        print()
    others = collections.Counter(row["gameType"] or "게임 트랙 목록에 없음" for row in maps if row["gameType"] not in ("speed", "item"))
    print("기타 트랙(스피드·아이템 트랙 제외): " + ", ".join(f"{name} {n}개" for name, n in others.most_common()))


if __name__ == "__main__":
    main()
