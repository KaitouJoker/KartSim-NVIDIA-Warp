"""새 트랙 훈련: 트랙 조회부터 리플레이 추출까지 한 번에 실행합니다. webclone\\rl 에서 실행하세요.

  python newmap.py list [키워드]          바로 훈련 가능한 트랙 목록: ID, 랩 수, 이름(키워드는 이름 또는 ID 일부)
  python newmap.py check 트랙             해당 트랙의 훈련 가능 여부와 랩 수 확인
  python newmap.py machines               훈련 머신 목록과 현재 실행 중인 작업 확인
  python newmap.py start 트랙 머신 [시간]  1단계: 부스터 게이지 보상을 켜고 훈련(기본 1시간)
  python newmap.py next 트랙 머신 [시간]   2단계: 현재 최고 기록 모델에서 게이지 보상 없이 이어서 훈련(기본 2시간, 반복 가능)
  python newmap.py drill 트랙 머신 구간번호 [시간] [--flying] [--entropy 값]  구간 특화: --flying 주행 중 출발, --entropy 탐색 강도(기본 0.01)
  python newmap.py custom 트랙 머신 [시간] [--from 작업[:last]] [--tag 태그] [--queue] [--dry-run] [설정…]
                                          커스텀 훈련: 시작 모델과 옵션을 직접 지정하며 미지정 항목은 기본값 사용(기본 1시간).
                                          --from 해당 트랙 작업의 모델에서 시작(작업:last 는 마지막 모델, 작업명만 쓰면 최고 기록 모델, 생략 시 처음부터).
                                          설정은 아래 KNOBS, SWITCHES 항목 사용(예: --wall-speed-penalty 2 --seed 3).
                                          --tag 작업명에 태그 추가, --queue 머신이 사용 중이면 대기열 등록, --dry-run 실제 배포 없이 명령만 출력
  python newmap.py status [트랙]          각 훈련 작업의 최고 기록 확인
  python newmap.py replay 트랙 [--job 작업[:last]]  최고 기록 모델(또는 --job 지정 모델)로 1회 주행 후 오프라인 웹판(싱글 플레이 → 리플레이 → 리그 리플레이)에 저장
  python newmap.py probe 트랙             최근 1단계의 최장 주행 진단 리플레이를 리그 리플레이에 저장
  python newmap.py probe-delete 트랙      해당 트랙의 진단 리플레이 삭제
  python newmap.py game 트랙              가장 빠른 AI 리플레이를 실제 게임에서 인식하는 파일로 변환(먼저 게임에서 해당 트랙 타임어택 완주 필요)
  python newmap.py install 트랙           위와 동일하며 게임의 플레이어 자료 폴더에 바로 설치(기존 본인 기록은 자동 백업)
  python newmap.py restore 트랙           게임 내 해당 트랙 기록을 본인 기록으로 복원
  python newmap.py stop 작업명            훈련 작업 중지(모델은 유지)

트랙은 ID(예: village_R01)를 사용하고, 머신 이름은 machines로 확인합니다. 사전 조건: 이 PC에서 작업 허브가 실행 중이어야 합니다(webclone\\farm 에서 python farm.py serve).
--repeat 조작 빈도 제어: 2=31.25Hz(기본값, 파일명 표기 생략), 1/2/4/8/16/32/64 = 62.5/31.25/15.625/7.8125/3.90625/1.953125/0.9765625Hz.
--kart 카트 번호, --kart-build 튜닝 코드(kart_build.py, 예: e1080h1080w1080b1080c132393)로 차고 튜닝을 적용해 훈련합니다.
튜닝은 차량 물리를 바꾸므로 튜닝된 작업·모델·드라이버·리플레이는 순정 카트와 분리 저장되며, 생략 시 순정 카트로 동작합니다.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import flying_pet
import frequency
import kart_build
import model_store
import race_options
import shortcut_start
import virtual_walls

HERE = Path(__file__).resolve().parent
FARM = HERE.parent / "farm"
CLIENT = HERE.parent / "KartSim-src" / "client"
GHOSTS = HERE / "ghosts"
MAPS = HERE / "maps.json"
sys.path[:0] = [str(HERE), str(FARM)]
import farm  # noqa: E402
from model_import import imported_jobs

RACE = re.compile(r"^RACE round=\d+ hours=([\d.]+) (\w+) ([\d.]+) s")
HOURS = {"start": 1.0, "next": 2.0}
# Stage 1 pays for filling the drift gauge, stage 2 continues without it: the recipe that worked on village_R01.
GAUGE_REWARD = 100
# The training environment's rules (webclone/bench/kartenv.ts). 2: the kart's collision box and the lengths of its
# transform clips are the page's (2026-11-18); 1: before that (a bigger box, shorter clips). A model only repeats its
# lap times under the rules it was trained in, so a map's best model is looked for among the jobs of the current
# rules first. Raise this number whenever the environment's physics changes.
RULES = 5  # every kart reads its own localized resources, bounds, engine grade and animation clips
# What a custom run (cmd_custom, the panel's 自己配一个训练) may set besides where it starts and how long it runs:
# (train.py option, its name on the panel, type, train.py's default, lowest, highest, what it does). The two standard
# steps leave every one of them at that default, except the gauge reward: GAUGE_REWARD from scratch, 0 when continuing.
KNOBS = [
    ("--gauge-reward", "부스터 게이지 보상", float, 0.0, 0, 1000, "게이지 1칸 충전 시 부여하는 진행도(m). 기본값: 1단계 100, 이어서 훈련 0"),
    ("--mini-boost-reward", "순간 부스터 보상", float, 0.0, 0, 50, "순간 부스터 발동 시 부여하는 진행도(m). 최대 50, 0은 미사용"),
    ("--low-speed-exceed-reward", "익시드 가속 보상", float, 0.0, 0, 100, "발동 후 약 0.4초간 8 km/h 이상 가속 시 초과분 보상(초당 최대 80 km/h 상한). 0은 미사용"),
    ("--wall-penalty", "벽 충돌 페널티", float, 0.4, 0, 50, "벽에 닿아 있는 틱(0.032초)마다 차감하는 진행도(m). 스치거나 세게 박아도 동일하게 차감"),
    ("--wall-speed-penalty", "벽 충돌 감속 페널티", float, 0.0, 0, 20, "벽 충돌로 1 km/h 감속될 때마다 차감하는 진행도(m). 강하게 충돌할수록 크게 차감, 0은 미사용"),
    ("--shortcut-reward", "지름길 보상", float, 0.0, 0, 50, "분기점에서 짧은 지름길 진입 시 1회 부여하는 진행도(m). 0은 미사용"),
    ("--ksv-time-reward", "KSV 속도 보상", float, 0.0, 0, 5, "참고 KSV와 동일 시간 대비 1m 앞설 때마다 추가 부여하는 진행도(m). 50 km/h 이상에서 동일 위치 기준으로 시간 정렬 비교, 0은 미사용"),
    ("--ksv-route-reward", "KSV 경로 보상", float, 0.0, 0, 5, "전진 1m당 참고 KSV 라인과의 거리에 따라 가감(밀착 시 최대, 약 4.7m 이탈 시 0, 그 이상 감점). 0은 미사용"),
    ("--entropy", "탐색 강도 (Entropy)", float, 0.01, 0, 0.2, "클수록 새로운 조작을 더 자주 시도하지만 기록 변동이 커집니다"),
    ("--seed", "랜덤 시드", int, 1, 0, 999999, "다른 설정은 유지하고 시드만 바꿔 재현성을 확인할 때 사용합니다"),
    ("--lr", "학습률 (LR)", float, 3e-4, 1e-6, 0.01, "매 업데이트의 가중치 변화 폭. 작으면 안정적이지만 느리고, 크면 빠르지만 불안정해질 수 있습니다"),
    ("--vf-coef", "크리틱 손실 가중치 (vf_coef)", float, 0.5, 0.05, 2.0, "PPO 총 손실에서 크리틱 손실(v_loss)의 비중. 기본 0.5, HL-Gauss에서 크리틱 영향이 과도하면 0.1~0.3으로 낮춰 조절"),
    ("--critic-bins", "HL-Gauss 분포 구간 수 (bins)", int, 51, 5, 255, "HL-Gauss 분포형 크리틱의 구간(bin) 개수(기본 51, 5~255 정수, 클수록 세밀한 분포 표현)"),
    ("--critic-vmin", "HL-Gauss 가치 하한 (vmin)", float, -10.0, -50.0, 0.0, "HL-Gauss 분포형 크리틱의 정규화 리턴 하한값(기본 -10.0, vmax보다 작아야 함)"),
    ("--critic-vmax", "HL-Gauss 가치 상한 (vmax)", float, 10.0, 0.0, 50.0, "HL-Gauss 분포형 크리틱의 정규화 리턴 상한값(기본 10.0, vmin보다 커야 함)"),
    ("--minibatch", "미니배치 크기", int, 0, 4096, 16777216, "비워두면 GPU 프로파일/단계 비율(1/8·1/16·1/32)로 자동 계산됩니다"),
    ("--official", "정식 출발선 시작 비율", float, 0.25, 0, 1, "연습 주행 중 정식 출발선에서 시작하는 비율(나머지는 트랙 중간 구간에서 시작)"),
    ("--start-section", "중간 연습 시작점", int, -1, -1, 9999, "트랙 맵에서 시작 구간 선택(미지정 시 랜덤). 연습 주행에만 적용되며 타임어택은 항상 정식 출발선에서 시작"),
    ("--local-wall-penalty", "선택 구간 추가 벽 페널티", float, 0.0, 0, 50, "트랙 맵에서 강조된 구간 내에서만 벽 충돌 시 틱당 추가로 차감하는 진행도(m). 0은 미사용"),
    ("--local-section-start", "페널티 구간 시작", int, -1, -1, 9999, "트랙 맵에서 주황색으로 강조되는 추가 페널티 구간의 시작점"),
    ("--local-section-end", "페널티 구간 끝", int, -1, -1, 9999, "트랙 맵에서 주황색으로 강조되는 추가 페널티 구간의 끝점"),
    ("--link-reward", "연계 드리프트 보상", float, 0.0, 0, 50, "연계 드리프트(B50 창 내 가속 유지 재진입) 시작 시 무충돌·기준 속도 이상일 때 부여하는 진행도(m). 0은 미사용"),
    ("--link-min-kmh", "연계 드리프트 최소 속도 (km/h)", float, 180.0, 0, 500, "연계 드리프트 보상을 인정하는 최소 속도(km/h). 기본 180"),
]
# On/off options of a custom run: (train.py option, name, what it does, the only map it works on or None).
SWITCHES = [
    ("--explore", "탐색 모드", "기록이 일시적으로 하락해도 새로운 주행 라인을 탐색합니다(자동 롤백 해제, 최고 기록 모델은 유지).", None),
    ("--reverse-start", "후진 주행 특화 훈련", "기본 꺼짐. 켜면 중간 연습 시 차체를 뒤집어 후진으로 트랙을 주행하는 법을 학습합니다.", None),
    ("--finish-drift-guard", "결승선 직전 드리프트 금지", "마지막 랩 결승선 부근에서 불필요한 게이지 충전 드리프트를 금지합니다.", None),
    ("--flying-start", "주행 중 출발 (Flying Start)", "중간 구간 연습 시 일정 속도와 게이지·부스터를 가진 상태로 시작합니다.", None),
    ("--equal-branch-progress", "분기 경로 동일 진행도 (실험)", "병렬 분기 경로가 합류 지점에서 동일한 진행도를 갖도록 계산합니다.", "village_I02"),
    ("--bf16", "BF16 혼합정밀도 가속", "기본 꺼짐(FP32/TF32). 켜면 Policy MLP 연산만 BF16 Autocast로 가속하고 손실·KL·Adam은 FP32를 유지합니다.", None),
    ("--fast-lidar", "LiDAR 고속 스캔 (단일 BVH)", "기본 꺼짐(이중 스캔). 켜면 fast 모드에서 도로 밖 레이 미스 시 strict 폴백 스캔을 생략해 속도를 높입니다.", None),
    ("--split-grad-clip", "액터/크리틱 기울기 클리핑 분리", "기본 꺼짐(전체 합산 0.5 클리핑). 켜면 액터와 크리틱을 각각 0.5로 독립 클리핑해 HL-Gauss 등 큰 크리틱 기울기가 액터 보폭을 누르는 현상을 방지합니다.", None),
    ("--link-reward-anneal", "연계 드리프트 보상 선형 감쇠", "기본 꺼짐. 켜면 훈련 진행률에 따라 연계 드리프트 보상(--link-reward)을 0까지 선형 감소시킵니다.", None),
]
TAG = re.compile(r"[A-Za-z][A-Za-z0-9]{0,15}")
POPART_RESET_MODES = ("auto", "stats", "full", "keep")
BLOCKERS = {"moving-road": "움직이는 노면이 있음", "road-descriptor": "훈련 환경이 해석하지 못하는 노면 데이터가 포함됨", "runtime-object": "동적 기믹이 있음",
            "runtime-object:visual-only movables": "충돌하지 않는 배경 전용 동적 기믹이 있음",
            "special-surface": "특수 노면이 있음", "warpnext-missing-camera": "워프 카메라 데이터가 없음", "load-error": "트랙 파일을 읽을 수 없음", "no-lap-count-in-the-track-table": "게임 트랙 테이블에 랩 수 정보가 없음",
            "game-mode": "스피드전/아이템전 트랙이 아니어서 훈련 환경과 웹 일치 여부가 검증되지 않음",
            "course-graph": "트랙 구간 경로 그래프가 불완전함"}
# Not races: BOSS fights and the "奔跑车手" variants are never trained or offered (name carries the mode as a prefix).
HIDDEN_GAME_TYPES = {"bossGame"}
HIDDEN_NAME_PREFIXES = ("[奔跑车手]",)
STATUS = {"queued": "대기 중", "running": "훈련 중", "stopping": "중지 중", "stopped": "중지됨",
          "killed": "강제 종료", "done": "완료", "failed": "오류"}


def status_of(job: dict) -> str:
    """A worker restart killed the job; keep it out of the ordinary error bucket."""
    status = job.get("status", "")
    return "killed" if status == "failed" and job.get("exit") == "worker restarted" else status


def status_text(job: dict) -> str:
    status = status_of(job)
    return STATUS.get(status, status)
KINDS = {"speed": "竞速", "item": "道具"}
GAME_FOLDER = Path("跑跑卡丁车") / "玩家资料"
FOR_GAME = HERE / "for-game"
MADE = FOR_GAME / "made.json"


def maps():
    """Every track of the resource mirror with its name, laps and whether the training harness can drive it."""
    if not MAPS.exists():
        print("첫 실행이므로 전체 트랙을 한 번 점검합니다(1~2분 소요)…", flush=True)
        import train
        train.prepare("village_R01")  # bundles track-info.mjs along with the rest
        subprocess.run(["node", "track-info.mjs", "--list", str(MAPS)], cwd=CLIENT, check=True)
    rows = [row for row in json.loads(MAPS.read_text("utf-8"))
            if row.get("gameType") not in HIDDEN_GAME_TYPES
            and not (row.get("name") or "").startswith(HIDDEN_NAME_PREFIXES)]
    by_track = {row["track"].lower(): row for row in rows}
    for entry in virtual_walls.listing():
        base = by_track.get(entry["track"].lower())
        if not base or not base.get("trainable"):
            continue
        rows.append({
            **base,
            "track": entry["id"],
            "name": f"{base.get('name') or base['track']} · 가상 벽 {entry['name']}",
            "virtual": True,
            "virtualBase": base["track"],
            "virtualName": entry["name"],
        })
    return rows


def blocker_label(blocker):
    """The picker's wording for one blocker; exact keys win over the `kind:` prefix."""
    return BLOCKERS.get(blocker) or BLOCKERS.get(blocker.split(":")[0], blocker)


def why_not(row):
    return ", ".join(dict.fromkeys(blocker_label(blocker) for blocker in row["blockers"]))


def find_map(key, trainable=True):
    rows = maps()
    row = next((row for row in rows if row["track"].lower() == key.lower()), None)
    if not row:
        close = [row for row in rows if key.lower() in row["track"].lower() or key in row["name"]]
        hint = "; 비슷한 트랙: " + ", ".join(f"{row['track']}({row['name']})" for row in close[:8]) if close else ""
        raise SystemExit(f"ID가 {key}인 트랙을 찾을 수 없습니다{hint}")
    if trainable and not row["trainable"]:
        raise SystemExit(f"{row['track']}({row['name']})은(는) 현재 바로 훈련할 수 없습니다: {why_not(row)}. python newmap.py list 에 있는 다른 트랙을 선택하세요.")
    return row


def hub():
    path = farm.STATE / "hub.json"
    imports = imported_jobs(farm.STATE, farm.RUNS)
    if not path.exists() and not imports:
        raise SystemExit("아직 작업 배포 기록이 없습니다. 먼저 webclone\\farm 에서 python farm.py serve 를 실행하고 훈련 머신을 연결하세요.")
    data = json.loads(path.read_text("utf-8")) if path.exists() else {"workers": {}, "jobs": {}}
    return {**data, "jobs": {**data["jobs"], **imports}}


def option(job, name, default=""):
    args = job["args"]
    return args[args.index(name) + 1] if name in args[:-1] else default


def races(job_name, job=None):
    """(hours into the run, outcome, seconds) of every timed race in a job's log."""
    log = model_store.output_path(job_name, "log.txt", job=job, runs_dir=farm.RUNS)
    found = (RACE.match(line) for line in (log.read_text("utf-8", "replace").splitlines() if log.exists() else []))
    return [(float(match[1]), match[2], float(match[3])) for match in found if match]


def race_collision_counts(job_name, job=None):
    """Counts for the saved best race and latest evaluation; old logs stay unknown.

    RACE times have two decimal places, but the carried best= value has full
    precision. Use its improvements to distinguish checkpoints with tied display
    times, and keep a later evaluation's count out of an earlier best score.
    """
    log = model_store.output_path(job_name, "log.txt", job=job, runs_dir=farm.RUNS)
    best, latest, best_time = None, None, None
    for line in log.read_text("utf-8", "replace").splitlines() if log.exists() else []:
        match = RACE.match(line)
        if not match:
            continue
        count = re.search(r"\bcollisions=(\d+)(?=\s|\||$)", line)
        latest = int(count[1]) if count else None
        if match[2] != "finished":
            continue
        seconds = float(match[3])
        exact = re.search(r"\|\s*best=([\d.]+)(?=\s|$)", line)
        if exact:
            seconds_best = float(exact[1])
            # A carried best from another evaluation must not inherit this count.
            if best_time is None or seconds_best < best_time:
                best = latest if abs(seconds - seconds_best) <= 0.00501 else None
                best_time = seconds_best
        elif best_time is None or seconds < best_time:
            best_time, best = seconds, latest
    return {"best": best, "last": latest}


def best_seconds(job_name, job=None):
    return min((seconds for _, outcome, seconds in races(job_name, job=job) if outcome == "finished"), default=None)


def old_rules(job):
    """Whether a job was trained before the environment's current rules."""
    return int(option(job, "--rules", "1")) != RULES


def kart_of(job):
    """The kart itemId a job was trained with. 0/absent = practice kart V1 (the original default)."""
    return int(option(job, "--kart", "0") or 0)


def pet_of(job):
    """The flying-pet itemId a job was trained with. 0/absent = no flying pet."""
    try:
        return flying_pet.normalize(option(job, "--flying-pet", "0"))
    except ValueError:
        return 0


def checked_pet(pet):
    """Canonical flying-pet itemId (0 = no flying pet); ValueError when invalid."""
    pid = flying_pet.normalize(pet)
    if not pid:
        return 0
    try:
        flying_pet.ensure_catalog(CLIENT, HERE.parent / "bench")
    except (OSError, RuntimeError):
        pass
    return flying_pet.check(pid, CLIENT)


def repeat_of(job):
    """Physics ticks per decision a job was trained with. Absent/2 = the 31.25 Hz default."""
    try:
        return int(option(job, "--repeat", str(frequency.DEFAULT_REPEAT)))
    except ValueError:
        return frequency.DEFAULT_REPEAT


def race_of(job):
    """(mode, speed version, tier) a job was trained with; absent options mean the default race."""
    return race_options.from_args(job.get("args", ()))


def add_race_args(args, race):
    return [*args, *race_options.cli_args(*race)]


def kart_row(kart):
    """{"grade", "name"} of a kart from the game's shop catalog; {} when it is not listed there."""
    try:
        shop = json.loads((HERE.parent / "api" / "api_shop_catalog.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    for item in shop.get("items", []):
        if item.get("kind") == "kart" and item.get("itemId") == kart:
            return {"grade": item.get("engineGrade"), "name": item.get("name", "")}
    return {}


def checked_build(kart, build):
    """The canonical build code for this kart; ValueError when its garage would not allow the build."""
    if not kart_build.normalize(build):
        return ""
    try:
        kart_build.ensure_catalog(CLIENT, HERE.parent / "bench")
    except (OSError, RuntimeError):
        pass  # the generation's own rules still apply, and the env server checks the build with the game's code
    row = kart_row(kart)
    return kart_build.check(build, kart_build.kart_capability(CLIENT, kart, row.get("grade"), row.get("name", "")), kart)


def standard(name, continuing):
    """What the two standard steps give an option of KNOBS: `continuing` is step 2, a run that starts from a model."""
    if name == "--gauge-reward":
        return 0.0 if continuing else float(GAUGE_REWARD)
    return next(knob[3] for knob in KNOBS if knob[0] == name)


def settings_of(job):
    """{option: value} of the KNOBS a job runs with that the standard step of its kind would have set otherwise."""
    continuing, found = bool(option(job, "--init")), {}
    for name, _, kind, default, *_ in KNOBS:
        try:
            value = kind(float(option(job, name, default)))
        except ValueError:
            continue
        if value != standard(name, continuing):
            found[name] = value
    return found


def start_of(job, names):
    """(job, "best" or "last") whose model a job started from, when that is one of `names`; None from scratch or unknown."""
    stem = option(job, "--init")[:-3] if option(job, "--init").endswith(".pt") else ""
    if stem in names:
        return stem, "best"
    if stem.endswith("-last") and stem[:-5] in names:
        return stem[:-5], "last"
    return None


def model_of(start, track, kart, data=None, repeat=None, race=None, allow_other_maps=False):
    """(job, "best" or "last", model file) for 任务 or 任务:last: a job of this kart, rhythm and race (and this map unless allow_other_maps)."""
    name, _, which = start.partition(":")
    which = which or "best"
    job = (hub() if data is None else data)["jobs"].get(name)
    map_mismatch = not job or (not allow_other_maps and option(job, "--map", "village_R01").lower() != track.lower())
    if which not in ("best", "last") or map_mismatch or kart_of(job) != kart:
        scope = "이 카트의 작업이어야 합니다" if allow_other_maps else "이 트랙과 이 카트의 작업이어야 합니다"
        raise SystemExit(f"{start}: 작업명 또는 작업명:last 형식으로 입력해야 하며, {scope}(python newmap.py status {track} 로 확인).")
    if repeat is not None and repeat_of(job) != repeat:
        raise SystemExit(f"{start}은(는) {frequency.label(repeat_of(job))} 작업이므로 {frequency.label(repeat)} 훈련에 사용할 수 없습니다. "
                         "같은 조작 빈도의 모델을 선택하세요.")
    if race is not None and race_of(job) != race_options.normalize(*race):
        raise SystemExit(f"{start}은(는) {race_options.label(*race_of(job))} 작업이므로 "
                         f"{race_options.label(*race)} 훈련에 사용할 수 없습니다. 같은 모드와 속도의 모델을 선택하세요.")
    path = model_store.weight_path(name, f"{which}.pt", job=job, runs_dir=farm.RUNS)
    if not path.is_file():
        raise SystemExit(f"{name}에 아직 " + ("완주 기록이 있는 모델이" if which == "best" else "모델이") + " 저장되지 않았습니다. 잠시 더 훈련한 뒤 다시 시도하세요.")
    return name, which, path


def best_job(map_id, kart=0, data=None, repeat=None, race=None):
    """(seconds, job) of the fastest saved model of a map, among jobs of the SAME kart only.

    Karts never share models or lap times: a job without --kart is the practice kart (0), so old practice-kart
    jobs stay in their own bucket and are never mixed with an ordinary kart's jobs (and vice versa).
    When `repeat` is given, only jobs trained at that decision rhythm qualify: a 0.98 Hz model and a 31.25 Hz
    model are not interchangeable even on the same kart and map.
    """
    timed = [(old_rules(job), best_seconds(name), name) for name, job in (hub() if data is None else data)["jobs"].items()
             if option(job, "--train-mode", "single") != "base"
             and option(job, "--map", "village_R01").lower() == map_id.lower()
             and kart_of(job) == kart and (repeat is None or repeat_of(job) == repeat)
             and (race is None or race_of(job) == race_options.normalize(*race))
             and model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS).exists()]
    timed = [entry for entry in timed if entry[1] is not None]
    if not timed:
        what = "연습카트 V1" if kart == 0 else f"카트 {kart}"
        rhythm = f"({frequency.label(repeat)})" if repeat is not None else ""
        race_text = f"({race_options.label(*race)})" if race is not None else ""
        raise SystemExit(f"{map_id}의 {what}{rhythm}{race_text}에는 아직 완주한 모델이 없습니다. 먼저 start를 실행하고 status에 기록이 뜰 때까지 기다리세요.")
    return min(timed)[1:]


def latest_first_job(map_id, kart=0, data=None, repeat=None, race=None):
    """Latest submitted fresh run that ended successfully and saved a best model."""
    data = hub() if data is None else data
    candidates = ((job.get("submitted", 0), name) for name, job in data["jobs"].items()
                  if option(job, "--train-mode", "single") != "base"
                  and option(job, "--map", "village_R01").lower() == map_id.lower()
                  and kart_of(job) == kart
                  and (repeat is None or repeat_of(job) == repeat)
                  and (race is None or race_of(job) == race_options.normalize(*race))
                  and not any(arg.split("=", 1)[0] in ("--init", "--resume", "--race") for arg in job["args"])
                  and job["status"] in ("done", "stopped") and job.get("exit") == 0
                  and model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS).is_file())
    return max(candidates, default=(0, None))[1]


def latest_first_checkpoint(map_id, kart=0, data=None, repeat=None, race=None):
    """The latest stage-1 checkpoint, including a currently running training job."""
    data = hub() if data is None else data
    if any(option(job, "--train-mode", "single") != "base"
           and option(job, "--map", "village_R01").lower() == map_id.lower() and kart_of(job) == kart
           and (repeat is None or repeat_of(job) == repeat)
           and (race is None or race_of(job) == race_options.normalize(*race)) and option(job, "--init")
           for job in data["jobs"].values()):
        return None  # once stage 2 has been run, this pair is no longer first-step-only
    candidates = ((job.get("submitted", 0), name) for name, job in data["jobs"].items()
                  if option(job, "--train-mode", "single") != "base"
                  and option(job, "--map", "village_R01").lower() == map_id.lower()
                  and kart_of(job) == kart
                  and (repeat is None or repeat_of(job) == repeat)
                  and (race is None or race_of(job) == race_options.normalize(*race))
                  and not any(arg.split("=", 1)[0] in ("--init", "--resume", "--race") for arg in job["args"])
                  and job["status"] in ("queued", "running", "done", "stopped")
                  and model_store.weight_path(name, "last.pt", job=job, runs_dir=farm.RUNS).is_file())
    return max(candidates, default=(0, None))[1]


def trains_here():
    """The normal panel starts a worker in farm/local-worker."""
    return os.environ.get("KART_TRAIN_HERE") == "1" or (farm.HERE / "local-worker").is_dir()


def free_machine(name, local, queue=False):
    """Return per-training defaults; require a free slot unless queuing is allowed."""
    data = hub()
    machine = data["workers"].get(name)
    if not machine or not machine["approved"] or machine.get("retired"):
        raise SystemExit(f"{name}이라는 사용 가능한 머신이 없습니다. python newmap.py machines 로 목록을 확인하세요.")
    if machine.get("address") == "127.0.0.1" and not local and not trains_here():
        raise SystemExit(f"{name}은(는) 현재 사용 중인 PC이므로 훈련 시 느려질 수 있습니다. 꼭 사용하려면 명령 끝에 --local을 추가하세요.")
    busy = [job for job, entry in data["jobs"].items() if entry["worker"] == name and entry["status"] in farm.ACTIVE]
    if len(busy) >= farm.capacity(machine) and not queue:
        raise SystemExit(f"{name}의 훈련 슬롯이 가득 찼습니다({len(busy)}개 작업 실행 중). 작업이 끝나길 기다리거나 python newmap.py stop {busy[0]} 로 중지하세요.")
    if farm.training_profile(machine):
        return [arg for key, value in farm.training_profile(machine).items() for arg in ("--" + key.replace("_", "-"), str(value))]
    # Env processes and races per process: what this computer ran last, else three quarters of its cores.
    for job in reversed(list(data["jobs"].values())):
        if job["worker"] == name and option(job, "--workers") and option(job, "--envs") and float(option(job, "--hours", "1")) >= 0.1:
            return ["--workers", option(job, "--workers"), "--envs", option(job, "--envs")]
    processes = max(2, min(16, int(machine.get("info", {}).get("cpus", 8)) * 3 // 4))
    return ["--workers", str(processes), "--envs", str(max(4, 192 // processes))]


def _fit_job_name(base, suffix="", limit=None):
    max_len = limit or getattr(farm, "MAX_NAME_LEN", 128)
    candidate = f"{base}{suffix}"
    if len(candidate) <= max_len:
        return candidate
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:6]
    tail = f"-{digest}{suffix}"
    keep = max(1, max_len - len(tail))
    prefix = base[:keep].rstrip("._-") or base[:keep]
    return f"{prefix}{tail}"


def existing_job_names(used=None):
    """Collect job names already claimed in hub.json, canonical/nested models/, or farm.RUNS."""
    names = set(used or ())
    models_root = model_store.current_models_root()
    for root in (models_root, farm.RUNS):
        if not root or not root.is_dir():
            continue
        try:
            for child in root.iterdir():
                if not child.is_dir():
                    continue
                names.add(child.name)
                if root == models_root:
                    loras = child / "loras"
                    if loras.is_dir():
                        try:
                            for lora in loras.iterdir():
                                if lora.is_dir():
                                    names.add(lora.name)
                        except OSError:
                            pass
        except OSError:
            pass
    return names


def submit(machine, base, args, after=None, after_which="best"):
    # Persist the new-run default in the job, so queued work has a reviewable mode.
    if not any(flag in args for flag in ("--resume", "--finish-aware", "--no-finish-aware")):
        args = [*args, "--finish-aware"]
    used = existing_job_names(hub()["jobs"])
    max_len = getattr(farm, "MAX_NAME_LEN", 128)
    candidates = (_fit_job_name(base, suffix, max_len) for suffix in ("", *(f"-{n}" for n in range(2, 1000))))
    job = next(name for name in candidates if name not in used)
    payload = {"cmd": "submit", "worker": machine, "job": job, "args": args}
    after = str(after or "").strip() or None
    if after:
        if after_which not in ("best", "last"):
            raise SystemExit("--after-which 값은 best 또는 last여야 합니다.")
        payload["after"] = after
        payload["after_which"] = after_which
    farm.ask(payload)
    return job


def cmd_list(key=""):
    rows = sorted((row for row in maps() if key.lower() in row["track"].lower() or key in row["name"]), key=lambda row: row["track"].lower())
    good = [row for row in rows if row["trainable"]]
    for row in good:
        print(f"{row['track']:<30}{row['laps']} 랩  {KINDS.get(row['gameType'], row['gameType'])}  {row['name']}")
    print(f"총 {len(good)}개 트랙을 바로 훈련할 수 있습니다." + (f" 키워드와 일치하지만 현재 훈련할 수 없는 트랙이 {len(rows) - len(good)}개 더 있으며, 원인은 python newmap.py check 트랙 으로 확인하세요." if len(rows) > len(good) else ""))


def cmd_check(key):
    row = find_map(key, trainable=False)
    audit = row.get("routeAudit", {})
    route = (f"메인 루프 {audit['lapSections']}개 구간 폐합"
             + (f", 메인 루프 외 미사용 분기 {audit['terminalBranches']}개" if audit.get("terminalBranches") else ""))
    print(f"{row['track']}({row['name'] or '트랙 테이블에 이름 없음'}): " + (f"훈련 가능, {row['laps']}랩, {KINDS.get(row['gameType'], row['gameType'])} 트랙; {route}."
                                                                    if row["trainable"] else f"현재 바로 훈련 불가: {why_not(row)}; {route}."))


def cmd_machines():
    data = hub()
    for name, machine in data["workers"].items():
        if machine.get("retired"):
            continue
        busy = [job for job, entry in data["jobs"].items() if entry["worker"] == name and entry["status"] in farm.ACTIVE]
        silent = time.time() - machine.get("seen", 0)
        state = ("승인 대기 중" if not machine["approved"] else f"연결 끊김({silent / 60:.0f}분 동안 응답 없음)" if silent > 120
                 else f"작업 {len(busy)}개 / 동시 최대 {farm.capacity(machine)}개: {', '.join(busy)}" if busy else "대기 중(유휴)")
        where = "이 PC" if machine.get("address") == "127.0.0.1" else machine.get("address", "?")
        print(f"{name:<22}{where:<18}{machine.get('info', {}).get('cpus', '?')} 논리 스레드  {state}")


def kart_suffix(kart):
    """Job-name suffix for a kart. Practice kart keeps the original names so all old data is untouched."""
    return "" if kart == 0 else f"-k{kart}"


def _resolve_and_append_shortcut_start(args: list[str], track: str, sc_name: str, sc_prob, copy_to_pack: bool = True):
    name = str(sc_name or "").strip()
    prob = float(0.0 if sc_prob is None else sc_prob)
    if not (0.0 <= prob <= 1.0):
        raise SystemExit(f"--shortcut-start-prob 값은 0~1 범위여야 합니다(현재 값: {prob:g}).")
    if not name or prob <= 0.0:
        return None
    cfg = shortcut_start.load_shortcut_start(name, expected_track=track)
    src = Path(cfg["path"])
    if copy_to_pack:
        farm.PACK.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, farm.PACK / src.name)
    args += ["--shortcut-start", src.name, "--shortcut-start-prob", f"{prob:g}"]
    return cfg, prob


def cmd_train(command, key, machine, hours, local, kart=0, borrow_kart=None, from_first=None, seed=None,
              repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT, bf16=False, minibatch=None, lr=None,
              critic_loss="mse", critic_bins=None, critic_vmin=None, critic_vmax=None, critic_popart_reset="auto",
              link_reward=None, link_min_kmh=None, link_reward_anneal=False,
              sc_start="", sc_prob=0.0):
    row = find_map(key)
    size = free_machine(machine, local)
    suffix = kart_suffix(kart) + race_options.tag(*race)
    rhythm = frequency.tag(repeat)
    args = add_race_args(["--map", row["track"], "--hours", f"{hours:g}", "--rules", str(RULES), *size], race)
    if repeat != frequency.DEFAULT_REPEAT:
        args += ["--repeat", str(repeat)]
    if kart:
        args += ["--kart", str(kart)]
    if seed is not None:
        args += ["--seed", str(seed)]
    if bf16:
        args.append("--bf16")
    if minibatch is not None and int(minibatch) > 0:
        args += ["--minibatch", str(int(minibatch))]
    if lr is not None and float(lr) > 0:
        args += ["--lr", f"{float(lr):g}"]
    if critic_loss in ("hl_gauss", "hl_gauss_popart"):
        args += ["--critic-loss", critic_loss]
        def_vmin, def_vmax = (-5.0, 5.0) if critic_loss == "hl_gauss_popart" else (-10.0, 10.0)
        eff_vmin = float(critic_vmin) if critic_vmin is not None else def_vmin
        eff_vmax = float(critic_vmax) if critic_vmax is not None else def_vmax
        if eff_vmin >= eff_vmax:
            raise SystemExit("HL-Gauss 가치 하한(--critic-vmin)은 상한(--critic-vmax)보다 작아야 합니다.")
        if critic_bins is not None:
            args += ["--critic-bins", str(int(critic_bins))]
        if critic_vmin is not None:
            args += ["--critic-vmin", f"{float(critic_vmin):g}"]
        if critic_vmax is not None:
            args += ["--critic-vmax", f"{float(critic_vmax):g}"]
    popart_reset = str(critic_popart_reset or "auto").strip() or "auto"
    if popart_reset not in POPART_RESET_MODES:
        raise SystemExit("--critic-popart-reset 값은 auto, stats, full 또는 keep여야 합니다.")
    if critic_loss == "hl_gauss_popart" and popart_reset != "auto":
        args += ["--critic-popart-reset", popart_reset]
    if link_reward is not None:
        lr_w = float(link_reward)
        if not 0.0 <= lr_w <= 50.0:
            raise SystemExit("연계 드리프트 보상(--link-reward) 값은 0~50 범위여야 합니다.")
        if lr_w > 0.0:
            args += ["--link-reward", f"{lr_w:g}"]
    if link_min_kmh is not None:
        lmk = float(link_min_kmh)
        if not 0.0 <= lmk <= 500.0:
            raise SystemExit("연계 드리프트 최소 속도(--link-min-kmh) 값은 0~500 범위여야 합니다.")
        if lmk != 180.0:
            args += ["--link-min-kmh", f"{lmk:g}"]
    if link_reward_anneal:
        args.append("--link-reward-anneal")
    _resolve_and_append_shortcut_start(args, row["track"], sc_start, sc_prob, copy_to_pack=True)
    if command == "start":
        farm.pack([row["track"]])
        job = submit(machine, f"{row['track']}-s1{suffix}{rhythm}", [*args, "--gauge-reward", str(GAUGE_REWARD)])
        print(f"RESULT {machine}에 배포됨: 작업 {job} ({row['name']}, {row['laps']}랩, 1단계, {hours:g}시간).")
    else:
        # 显式借走线：从 borrow_kart 车型在这张图的最快模型起步（只读复制，绝不动那辆车的目录）。
        # 不借（默认）时和以前完全一样：从本车自己的最快模型接着练。
        donor = borrow_kart if borrow_kart is not None else kart
        # A build belongs to one kart, so a borrowed line always comes from the donor's stock-kart model:
        # that is also how a built kart starts from the line its own stock model already drives.
        donor_race = race[:3] if borrow_kart is not None else race
        if from_first is not None:
            source = latest_first_job(row["track"], kart, repeat=repeat, race=race)
            if not source or source != from_first:
                raise SystemExit("최근 1단계의 사용 가능한 체크포인트가 변경되었습니다. 패널을 새로고침한 뒤 다시 선택하세요.")
            seconds = best_seconds(source)
        else:
            seconds, source = best_job(row["track"], donor, repeat=repeat, race=donor_race)
        note = ", 구 규칙 기준 기록" if old_rules(hub()["jobs"][source]) else ""
        farm.pack([row["track"]])
        shutil.copyfile(model_store.weight_path(source, "best.pt", job=hub()["jobs"].get(source), runs_dir=farm.RUNS),
                        farm.PACK / f"{source}.pt")
        extra = []
        if borrow_kart is not None:
            # A run that borrowed a start is tagged: recorded in the job and in train.py's config.json.
            extra += ["--borrow-kart", str(borrow_kart)]
        borrow_suffix = f"-b{borrow_kart}" if borrow_kart is not None else ""
        job = submit(machine, f"{row['track']}-s2{suffix}{borrow_suffix}{rhythm}",
                     [*args, "--init", f"{source}.pt", "--gauge-reward", "0", *extra])
        who = ("이 카트의 최근 1단계 모델" if from_first is not None else
               "이 카트 순정 상태의 최고 기록 모델" if borrow_kart == kart else
               f"카트 {borrow_kart}의 최고 기록 모델" if borrow_kart is not None else "이 카트의 최고 기록 모델")
        result = f"({seconds:.2f}초{note})" if seconds is not None else ""
        print(f"RESULT {machine}에 배포됨: 작업 {job} ({row['name']}, 2단계, {hours:g}시간), {who} {source}{result}에서 시작."
              + (" 빌려온 것은 주행 라인뿐이며 기록은 이 카트의 물리로 새로 측정됩니다." if borrow_kart is not None else ""))
    print(f"몇 분 뒤 python newmap.py status {row['track']} 로 기록을 확인하세요.")


def cmd_drill(key, machine, section, hours, local, flying=False, entropy=None, kart=0,
              repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    """从这张图最好的模型起步，练习局只在指定赛道段起步。整圈计时仍从正式起点，成绩可和别的任务直接比。"""
    row = find_map(key)
    size = free_machine(machine, local)
    seconds, source = best_job(row["track"], kart, repeat=repeat, race=race)
    note = ", 구 규칙 기준 기록" if old_rules(hub()["jobs"][source]) else ""
    farm.pack([row["track"]])
    shutil.copyfile(model_store.weight_path(source, "best.pt", job=hub()["jobs"].get(source), runs_dir=farm.RUNS),
                    farm.PACK / f"{source}.pt")
    args = add_race_args(["--map", row["track"], "--hours", f"{hours:g}", "--rules", str(RULES), *size,
                          "--init", f"{source}.pt", "--gauge-reward", "0", "--start-section", str(section)], race)
    if repeat != frequency.DEFAULT_REPEAT:
        args += ["--repeat", str(repeat)]
    if kart:
        args += ["--kart", str(kart)]
    if flying:
        args.append("--flying-start")
    if entropy is not None:
        args.extend(["--entropy", f"{entropy:g}"])
    suffix = ("f" if flying else "") + (f"e{entropy:g}" if entropy is not None else "") + kart_suffix(kart) \
        + race_options.tag(*race) + frequency.tag(repeat)
    job = submit(machine, f"{row['track']}-drill{section}{suffix}", args)
    print(f"RESULT {machine}에 배포됨: 구간 특화 작업 {job} ({row['name']}, {section}번 구간 집중{' · 주행 중 출발' if flying else ''}"
          f"{f' · 탐색 강도 {entropy:g}' if entropy is not None else ''}, {hours:g}시간), "
          f"{source} 모델({seconds:.2f}초{note})에서 이어서 훈련합니다.")
    print("전체 랩 타임은 정식 출발선 기준으로 측정되므로 다른 작업과 바로 비교할 수 있습니다. 기록이 떨어지면 이 작업을 stop하고 사용하지 마세요.")


def cmd_custom(key, machine, hours, local, kart=0, start=None, settings=None, switches=(), tag="", queue=False, dry_run=False,
               repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT, ksv_reference=None, critic_loss="mse",
               arch="", min_repress_ticks=None, critic_popart_reset="auto", after=None, after_which="best",
               sc_start="", sc_prob=0.0):
    """自己配的一次训练：从哪起步、练多久、KNOBS 和 SWITCHES 里的设置都自己定，没给的和标准两步一样。

    With nothing set it submits exactly what start (no `start`) or next (a `start`) would, under another job name.
    """
    row = find_map(key)
    data, settings = hub(), dict(settings or {})
    labels = {name: label for name, label, *_ in KNOBS}
    after = str(after or "").strip() or None
    after_which = str(after_which or "best").strip() or "best"
    if after and after_which not in ("best", "last"):
        raise SystemExit("--after-which 값은 best 또는 last여야 합니다.")
    if tag and not TAG.fullmatch(tag):
        raise SystemExit("--tag 는 영문자로 시작하는 영문자·숫자 조합으로 최대 16자여야 합니다(예: wsp2).")
    for name, label, _, _, low, high, _ in KNOBS:
        if name in settings and not low <= settings[name] <= high:
            raise SystemExit(f"{label}({name}) 값은 {low:g}~{high:g} 범위여야 합니다(현재 값: {settings[name]:g}).")
    if float(settings.get("--critic-vmin", -10.0)) >= float(settings.get("--critic-vmax", 10.0)):
        raise SystemExit("HL-Gauss 가치 하한(--critic-vmin)은 상한(--critic-vmax)보다 작아야 합니다.")
    base_track = virtual_walls.base_track(row["track"])
    for name, label, _, only in SWITCHES:
        if name in switches and only and only.lower() != base_track.lower():
            raise SystemExit(f"{label}({name}) 옵션은 {only} 트랙에서만 사용할 수 있습니다.")
    if after:
        source, which, model = None, None, None
        queue = True
    else:
        source, which, model = model_of(start, row["track"], kart, data, repeat=repeat, race=race, allow_other_maps=True) if start else (None, None, None)
    size = free_machine(machine, local, queue)
    waiting = [name for name, entry in data["jobs"].items() if entry["worker"] == machine and entry["status"] in farm.ACTIVE]
    settings.setdefault("--gauge-reward", standard("--gauge-reward", bool(source or after)))
    ksv_weights = (settings.get("--ksv-time-reward", 0) or 0) + (settings.get("--ksv-route-reward", 0) or 0)
    if ksv_weights > 0 and not ksv_reference:
        raise SystemExit("KSV 속도 보상 또는 경로 보상이 0보다 크지만 --ksv-reference 참고 파일이 지정되지 않았습니다.")
    if ksv_reference and ksv_weights <= 0:
        raise SystemExit("KSV 참고 파일을 선택했지만 속도 보상과 경로 보상이 모두 0입니다. 최소 한 항목을 0보다 크게 설정하세요.")
    if ksv_reference:
        if not re.fullmatch(r"[0-9a-f]{12}", ksv_reference):
            raise SystemExit("KSV 참고 ID가 올바르지 않습니다. 패널에서 다시 업로드해 주세요.")
        saved = farm.STATE / "ksv-references" / f"{ksv_reference}.json"
        try:
            reference = json.loads(saved.read_text("utf-8"))
        except (OSError, ValueError):
            raise SystemExit("업로드한 KSV 참고 파일을 찾을 수 없습니다. 다시 업로드해 주세요.") from None
        if str(reference.get("track", "")).lower() != base_track.lower():
            raise SystemExit(f"이 KSV 파일은 {reference.get('track')} 트랙용이며 {base_track} 트랙용이 아닙니다.")
        stored = farm.PACK / f"ksv-ref-{ksv_reference}.json"
        stored.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(saved, stored)
    args = add_race_args(["--map", row["track"], "--hours", f"{hours:g}", "--rules", str(RULES), *size], race)
    if repeat != frequency.DEFAULT_REPEAT:
        args += ["--repeat", str(repeat)]
    if kart:
        args += ["--kart", str(kart)]
    if source:
        args += ["--init", f"{source}.pt" if which == "best" else f"{source}-last.pt"]
    if ksv_reference:
        args += ["--ksv-reference", f"ksv-ref-{ksv_reference}.json"]
    arch = str(arch or "").strip()
    if arch and arch != "mlp_82":
        import model_registry
        try:
            model_registry.get_backbone(arch)
        except ValueError as error:
            raise SystemExit(str(error))
        args += ["--train-mode", "single", "--arch", arch]
    if min_repress_ticks is not None:
        mrt_val = int(min_repress_ticks)
        if not 0 <= mrt_val <= 60:
            raise SystemExit("--min-repress-ticks 값은 0~60 범위여야 합니다.")
        args += ["--min-repress-ticks", str(mrt_val)]
    if critic_loss in ("hl_gauss", "hl_gauss_popart"):
        args += ["--critic-loss", critic_loss]
    popart_reset = str(critic_popart_reset or "auto").strip() or "auto"
    if popart_reset not in POPART_RESET_MODES:
        raise SystemExit("--critic-popart-reset 값은 auto, stats, full 또는 keep여야 합니다.")
    if critic_loss == "hl_gauss_popart" and popart_reset != "auto":
        args += ["--critic-popart-reset", popart_reset]
    sc_info = _resolve_and_append_shortcut_start(args, row["track"], sc_start, sc_prob, copy_to_pack=(not dry_run))
    for name, _, kind, default, *_ in KNOBS:
        if name in settings and (name == "--gauge-reward" or settings[name] != default):
            args += [name, str(settings[name]) if kind is int else f"{settings[name]:g}"]
    args += [name for name, *_ in SWITCHES if name in switches]
    if "--eval-every" not in args:
        auto_eval = farm.recommended_eval_every(
            data["workers"].get(machine), arch=arch or "mlp_82", bf16=("--bf16" in switches)
        )
        if auto_eval != 20:
            args += ["--eval-every", str(auto_eval)]
    changed = ([f"{labels[name]} {value:g}" for name, value in settings_of({"args": args}).items()]
               + [label for name, label, *_ in SWITCHES if name in switches]
               + ([f"아키텍처 {arch}"] if arch and arch != "mlp_82" else [])
               + ([f"키 입력 쿨다운 {int(min_repress_ticks)}틱"] if min_repress_ticks is not None else [])
               + (["크리틱 적응형 HL-Gauss" if critic_loss == "hl_gauss_popart" else "크리틱 HL-Gauss"] if critic_loss in ("hl_gauss", "hl_gauss_popart") else [])
               + ([f"PopArt 초기화 {popart_reset}"] if critic_loss == "hl_gauss_popart" and popart_reset != "auto" else [])
               + ([f"KSV 참고 {reference.get('source', ksv_reference)}"] if ksv_reference else [])
               + ([f"지름길 시작 {sc_info[0]['file']} ({sc_info[1] * 100:g}%)"] if sc_info else []))
    base = f"{row['track']}-x{kart_suffix(kart)}{race_options.tag(*race)}{frequency.tag(repeat)}" \
        + ("-ksv" if ksv_reference else "") \
        + (f"-{tag}" if tag else "")
    if dry_run:
        print(f"RESULT 드라이런 결과이며 실제 배포되지 않았습니다. {machine}에 배포될 작업(이름 {base}, 중복 시 번호 추가): {' '.join(args)}")
        return
    farm.pack([row["track"]])
    if source and not after:
        shutil.copyfile(model, farm.PACK / args[args.index("--init") + 1])
    job = submit(machine, base, args, after=after, after_which=after_which)
    seconds = best_seconds(source) if source and which == "best" else None
    source_map = option(data["jobs"][source], "--map", "village_R01") if source else ""
    map_note = f" [{source_map}]" if source_map and source_map.lower() != row["track"].lower() else ""
    origin = (f"{after} 완료 후 " + ("마지막 모델" if after_which == "last" else "최고 기록 모델") + "에서 시작 예정"
              if after else "처음부터 시작" if not source
              else f"{source}{map_note}의 " + ("마지막 모델" if which == "last" else "최고 기록 모델")
              + (f"({seconds:.2f}초)" if seconds is not None else "") + "에서 시작")
    print(f"RESULT {machine}에 배포됨: 작업 {job} ({row['name']}, 커스텀, {hours:g}시간), {origin}."
          + (f" 기본 설정과의 차이: {', '.join(changed)}." if changed else " 기본 설정과 동일합니다.")
          + (f" {machine}의 훈련 슬롯이 가득 차 있어 빈 슬롯이 생기면 자동으로 시작됩니다."
             if len(waiting) >= farm.capacity(data["workers"][machine]) else ""))
    print(f"몇 분 뒤 python newmap.py status {row['track']} 로 기록을 확인하세요.")


def cmd_status(key=""):
    names = {row["track"].lower(): row["name"] for row in maps()}
    shown = 0
    for name, job in hub()["jobs"].items():
        map_id = option(job, "--map", "village_R01")
        if key and map_id.lower() != key.lower():
            continue
        shown += 1
        timed, best = races(name), best_seconds(name)
        stage = "2단계" if option(job, "--init") else "1단계"
        if best is None:
            result = "아직 완주 기록 없음" + (f"(훈련 {timed[-1][0]:.2f}시간)" if timed else "")
        else:
            hours, outcome, seconds = timed[-1]
            result = f"훈련 {hours:.2f}시간, 최고 {best:.2f}초, 최근 주행 " + (f"{seconds:.2f}초" if outcome == "finished" else f"미완주({outcome})")
        print(f"{name:<26}{names.get(map_id.lower(), map_id)}  {stage}  {job['worker']}  {status_text(job)}  {result}"
              + ("  (구 규칙)" if old_rules(job) else ""))
    if not shown:
        print("훈련 작업이 없습니다." if not key else f"{key} 트랙의 훈련 작업이 아직 없습니다.")


def replay_driver(kart, repeat=None, race=None):
    """Replay name for one kart, race and rhythm; defaults keep the original name."""
    base = f"AI-k{kart}" if kart else "AI"
    return base + (race_options.tag(*race) if race is not None else "") \
        + (frequency.tag(repeat) if repeat is not None else "")


def probe_driver(kart, repeat=None, race=None):
    base = f"AI-probe-k{kart}" if kart else "AI-probe"
    return base + (race_options.tag(*race) if race is not None else "") \
        + (frequency.tag(repeat) if repeat is not None else "")


def _read_replay_metadata(path):
    try:
        metadata = json.loads(path.with_suffix(".rules.json").read_text("utf-8"))
        return metadata if isinstance(metadata, dict) else {}
    except (OSError, ValueError):
        return {}


def replay_repeat(path, marked=None, _metadata=None):
    """The rhythm a saved replay was driven at: filename marker, sidecar, then source job name."""
    if marked:
        return int(marked)
    metadata = _read_replay_metadata(path) if _metadata is None else _metadata
    value = metadata.get("repeat") if isinstance(metadata, dict) else None
    if isinstance(value, int) and not isinstance(value, bool) and frequency.valid(value):
        return value
    source = metadata.get("source") if isinstance(metadata, dict) else None
    match = re.search(r"-rpt(\d+)(?:-|$)", source) if isinstance(source, str) else None
    if match and frequency.valid(int(match[1])):
        return int(match[1])
    return frequency.DEFAULT_REPEAT


def replay_race(path, markers=None, _metadata=None):
    """The race a saved replay was driven at: sidecar first, then its filename markers."""
    metadata = _read_replay_metadata(path) if _metadata is None else _metadata
    if isinstance(metadata, dict):
        try:
            return race_options.from_row(metadata)
        except ValueError:
            pass
    return race_options.from_markers(markers if markers is not None else race_options.split_markers(path.stem))


def _saved_replays(kart, track, driver, repeat, race=None, probe=False):
    if kart is None:
        base = r"AI(?:-k\d+)?" if not probe else r"AI-probe(?:-k\d+)?"
        glob = f"{track or '*'}_{'AI-probe*' if probe else 'AI*'}_*.ksv"
    else:
        base, glob = re.escape(driver), f"{track or '*'}_{driver}*_*.ksv"
    markers = rf"(?:{race_options.TAG_PATTERN})(?:-{race_options.TAG_PATTERN})*"
    pattern = re.compile(rf"(?P<track>[A-Za-z0-9_]+)_{base}(?P<race>{markers})?"
                         rf"(?:-rpt(?P<repeat>\d+))?_(?P<ms>\d+)\.ksv")
    target_race = race_options.normalize(*race) if race is not None else None
    for path in GHOSTS.glob(glob):
        match = pattern.fullmatch(path.name)
        if not match or (track is not None and match["track"] != track):
            continue
        meta = None
        if repeat is not None and not match["repeat"]:
            meta = _read_replay_metadata(path)
        if repeat is not None and replay_repeat(path, match["repeat"], _metadata=meta) != repeat:
            continue
        if target_race is not None:
            if meta is None:
                meta = _read_replay_metadata(path)
            if replay_race(path, race_options.split_markers(match["race"] or ""), _metadata=meta) != target_race:
                continue
        yield path, match["track"], int(match["ms"])


def replays(kart=0, track=None, repeat=None, race=None):
    # None lists the union of all karts; the default still means the practice kart only.
    driver = "AI" if kart is None else replay_driver(kart)
    yield from _saved_replays(kart, track, driver, repeat, race)


def probe_replays(kart=0, track=None, repeat=None, race=None):
    """Diagnostic replays are deliberately separate from official AI replays and records."""
    driver = "AI-probe" if kart is None else probe_driver(kart)
    yield from _saved_replays(kart, track, driver, repeat, race, probe=True)


def cmd_probe(key, kart=0, repeat=None, race=race_options.DEFAULT):
    row = find_map(key)
    source = latest_first_checkpoint(row["track"], kart, repeat=repeat, race=race)
    if not source:
        raise SystemExit("이 트랙에는 종료된 1단계 체크포인트가 아직 없습니다(1단계를 중지하거나 완료한 뒤 진단 리플레이를 생성하세요).")
    if repeat is None:
        repeat = repeat_of(hub()["jobs"][source])
    checkpoint = model_store.weight_path(source, "last.pt", job=hub()["jobs"].get(source), runs_dir=farm.RUNS)
    GHOSTS.mkdir(exist_ok=True)
    driver = probe_driver(kart, repeat, race)
    with tempfile.TemporaryDirectory(prefix="probe-", dir=GHOSTS) as scratch:
        temp, model = Path(scratch) / "replay.tmp", Path(scratch) / "model.pt"
        shutil.copyfile(checkpoint, model)
        race_args = [sys.executable, "-X", "utf8", "-u", str(HERE / "train.py"),
                     "--map", row["track"], "--name", "ghost-probe", "--race", "--races", "1",
                     "--init", str(model), "--ksv", str(temp), "--ksv-name", driver, "--repeat", str(repeat)]
        if kart:
            race_args += ["--kart", str(kart)]
        print(f"{source}의 1단계 체크포인트로 진단 리플레이를 생성하는 중(최장 도달 구간 확인)…", flush=True)
        env = {**os.environ, "KART_KSV_PARTIAL": "1", "KART_EVAL_SECONDS": "300"}
        run = subprocess.run(race_args, cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        output = run.stdout + run.stderr
        saved = re.search(r"RESULT ghost saved: .* \(([\d.]+) s\)", output)
        if run.returncode != 0 or not saved or not temp.exists():
            detail = output[-2500:].strip() or f"(진단 하위 프로세스 출력 없음; 종료 코드 {run.returncode})"
            raise SystemExit("진단 리플레이를 내보내지 못했습니다:\n" + detail)
        ms = round(float(saved[1]) * 1000)
        final = GHOSTS / f"{row['track']}_{driver}_{ms}.ksv"
        old_replays = list(probe_replays(kart, row["track"], repeat=repeat, race=race))
        temp.replace(final)
        final.with_suffix(".rules.json").write_text(json.dumps({
            "rules": RULES, "kart": kart, "source": source, "repeat": repeat, "diagnostic": True,
            **race_options.fields(race)}), "utf-8")
        for old, _, _ in old_replays:
            if old != final:
                old.unlink(missing_ok=True)
    print(f"RESULT 진단 리플레이 저장 완료: {final.name} ({ms / 1000:.3f}초, 출처 {source}).")


def cmd_probe_delete(key, kart=0, repeat=None, race=race_options.DEFAULT):
    row = find_map(key, trainable=False)
    deleted = 0
    for path, _, _ in list(probe_replays(kart, row["track"], repeat=repeat, race=race)):
        path.unlink(missing_ok=True)
        deleted += 1
    print(f"RESULT 진단 리플레이 {deleted}개를 삭제했습니다." if deleted else "이 트랙에는 삭제할 진단 리플레이가 없습니다.")


def cmd_replay(key, kart=0, start=None, repeat=None, race=race_options.DEFAULT):
    """Race a model once on this computer and keep the replay: the map's best model, or the one of 任务 / 任务:last."""
    row = find_map(key)
    data = hub()
    if start:
        source, which, trained = model_of(start, row["track"], kart, data, repeat=repeat, race=race)
        # A replay of "the last race" has to use the weights that evaluation ran
        # with; last.pt has moved on by the time someone clicks it.
        eval_snap = model_store.weight_path(source, "eval.pt", job=data["jobs"].get(source), runs_dir=farm.RUNS)
        if which == "last" and eval_snap.is_file():
            trained = eval_snap
        if repeat is None:
            repeat = repeat_of(data["jobs"][source])
        seconds = best_seconds(source) if which == "best" else None
    else:
        (seconds, source), which = best_job(row["track"], kart, data, repeat=repeat, race=race), "best"
        if repeat is None:
            repeat = repeat_of(data["jobs"][source])
        trained = model_store.weight_path(source, "best.pt", job=data["jobs"].get(source), runs_dir=farm.RUNS)
    GHOSTS.mkdir(exist_ok=True)
    driver = replay_driver(kart, repeat, race)
    model, ghost = GHOSTS / f"{source}-best.tmp.pt", GHOSTS / f"{row['track']}-{driver}-new.tmp"
    shutil.copyfile(trained, model)
    what = "최근 평가 모델" if which == "last" else "모델" + (f"(훈련 최고 {seconds:.2f}초)" if seconds is not None else "")
    print(f"{source}의 {what}로 이 PC에서 1회 주행 중입니다. 약 1분 정도 걸립니다(트랙이 길수록 더 소요됨)…", flush=True)
    race_args = [sys.executable, "-X", "utf8", "-u", str(HERE / "train.py"), "--map", row["track"], "--name", "ghost-export", "--race", "--races", "1",
                 "--init", str(model), "--ksv", str(ghost), "--repeat", str(repeat)]
    race_args += race_options.cli_args(*race)
    if kart:
        race_args += ["--kart", str(kart)]  # replay must be driven with the same kart physics it was trained on
    # Exporting a full recording on this computer can outlast the trainer's 30 s eval budget.
    # Keep a finite deadline, as for diagnostic recordings, and allow an explicit override.
    env = {**os.environ, "KART_KSV_PARTIAL": "1", "KART_EVAL_SECONDS": os.environ.get("KART_EVAL_SECONDS", "300")}
    run = subprocess.run(race_args, cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    output = run.stdout + run.stderr  # the env server reports the saved file on stderr
    saved = re.search(r"RESULT ghost saved: .* \(([\d.]+) s\)", output)
    if run.returncode != 0 or not saved or not ghost.exists():
        raise SystemExit("리플레이를 내보내지 못했습니다:\n" + output[-1500:])
    ms = round(float(saved[1]) * 1000)
    race_result = re.search(r"RESULT map=\S+ laps=\d+ deterministic: outcome=(\w+)", output)
    if not race_result:
        raise SystemExit("리플레이는 생성되었으나 경기 종료 상태가 없어 분류할 수 없습니다:\n" + output[-1500:])
    if race_result[1] != "finished":
        diagnostic_driver = probe_driver(kart, repeat, race)
        final = GHOSTS / f"{row['track']}_{diagnostic_driver}_{ms}.ksv"
        ghost.replace(final)
        final.with_suffix(".rules.json").write_text(json.dumps({
            "rules": RULES, "kart": kart, "source": source, "repeat": repeat,
            "diagnostic": True, "outcome": race_result[1], **race_options.fields(race),
        }), "utf-8")
        model.unlink(missing_ok=True)
        print(f"RESULT 미완주로 진단 리플레이로 저장됨: {final.name} ({ms / 1000:.3f}초, 종료 사유 {race_result[1]}). 전체 주행 과정을 확인할 수 있으며 완주 기록에는 포함되지 않습니다.")
        return
    # The file has to say the same time, and hold the 7 s countdown before the kart leaves the grid.
    check = subprocess.run(["node", "ksv-info.mjs", str(ghost), row["track"]], cwd=CLIENT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace").stdout
    moved = re.search(r"first moves at stamp \d+, ([\d.]+) s into the file", check)
    if f"time={ms / 1000:.3f} s" not in check or not moved or not 7.0 <= float(moved[1]) <= 8.0:
        raise SystemExit("내보낸 리플레이 검증에 실패하여 목록에 추가하지 않았습니다(기록 또는 출발 시점 불일치):\n" + check[-600:])
    final = GHOSTS / f"{row['track']}_{driver}_{ms}.ksv"
    ghost.replace(final)
    model.replace(GHOSTS / f"{source}-{ms / 1000:.3f}s.pt")
    final.with_suffix(".rules.json").write_text(json.dumps({
        "rules": RULES, "kart": kart, "source": source, "repeat": repeat, **race_options.fields(race)}), "utf-8")
    print(f"RESULT 리플레이 저장 완료: {final.name} ({ms / 1000:.3f}초). 오프라인 웹판 → 싱글 플레이 → 리플레이 → 리그 리플레이에서 \"{row['name']} {driver}\" 항목을 찾으세요.")


def player_folder():
    """Where the game keeps its recordings. Documents can be moved to another drive, so Windows is asked for it."""
    if os.environ.get("KART_PLAYER_FOLDER"):  # tests point this at a scratch folder
        return Path(os.environ["KART_PLAYER_FOLDER"])
    if os.name != "nt":  # the game is Windows only: elsewhere this folder does not exist and everything about it finds nothing
        return Path.home() / "Documents" / GAME_FOLDER
    import ctypes
    documents = ctypes.create_unicode_buffer(260)
    ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents)
    return Path(documents.value) / GAME_FOLDER


_DIGEST_CACHE = {}
_MADE_CACHE = {"key": None, "value": frozenset()}


def digest(path):
    path = Path(path)
    try:
        st = path.stat()
        stamp_key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    cache_key = str(path)
    hit = _DIGEST_CACHE.get(cache_key)
    if hit is not None and hit[0] == stamp_key:
        return hit[1]
    val = hashlib.sha256(path.read_bytes()).hexdigest()
    _DIGEST_CACHE[cache_key] = (stamp_key, val)
    return val


def made():
    """Digests of every file made here for the game: what tells them from the player's own recordings."""
    try:
        st = MADE.stat()
        made_stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        made_stamp = None
    ksvs = []
    if FOR_GAME.is_dir():
        for path in FOR_GAME.rglob("*.ksv"):
            try:
                st = path.stat()
                ksvs.append((path, (st.st_mtime_ns, st.st_size)))
            except OSError:
                continue
    key = (made_stamp, tuple((str(p), s) for p, s in ksvs))
    if _MADE_CACHE["key"] == key:
        return _MADE_CACHE["value"]
    kept = set(json.loads(MADE.read_text("utf-8"))) if made_stamp is not None else set()
    result = kept | {digest(path) for path, _ in ksvs}
    _MADE_CACHE["key"] = key
    _MADE_CACHE["value"] = result
    return result


def game_recording(track):
    """(the recording the game has for a map or None, the player's own recordings that were moved aside - oldest first)."""
    folder = player_folder()
    current = sorted(folder.glob(f"{track}_*.ksv"))
    aside = sorted(folder.glob(f"{track}_*.ksv.backup*"), key=lambda path: path.stat().st_mtime)
    return (current[0] if current else None), aside


def game_file(row, kart=0, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    """The fastest AI drive of a map inside the game's own recording of it: (file, its seconds, where the game expects it)."""
    track = row["track"]
    drives = sorted(replays(kart, track, repeat=repeat, race=race), key=lambda replay: replay[2])
    if not drives:
        raise SystemExit(f"현재 카트로 이 트랙에서 생성된 AI 리플레이가 없습니다. 먼저 리플레이를 내보내세요(python newmap.py replay {track} --kart {kart}).")
    # The game only takes a recording whose header it wrote itself, so the drive goes into the player's own recording of this map.
    current, aside = game_recording(track)
    host = current or (aside[-1] if aside else None)
    if not host:
        raise SystemExit(f"문서\\{GAME_FOLDER} 폴더에서 이 트랙의 리플레이({track}_숫자.ksv)를 찾지 못했습니다.\n"
                         "게임은 자체 저장한 리플레이 헤더만 인식하므로, 먼저 게임에서 이 트랙 타임어택을 1회 완주한 뒤 다시 실행하세요.")
    target = host.with_name(host.name.split(".ksv")[0] + ".ksv")
    out = (FOR_GAME / track / replay_driver(kart) if kart else FOR_GAME / track) / target.name
    out.parent.mkdir(parents=True, exist_ok=True)
    run = subprocess.run(["node", "ksv-graft.mjs", str(drives[0][0]), str(host), str(out), track], cwd=CLIENT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    done = re.search(r"time=([\d.]+) s .* drive kept: true", run.stdout)
    if run.returncode != 0 or not done or not out.exists():
        out.unlink(missing_ok=True)
        raise SystemExit("게임용 리플레이 파일을 생성하지 못했습니다:\n" + re.sub(r"\S*[\\/]", "", (run.stdout + run.stderr)[-600:]))
    MADE.write_text(json.dumps(sorted(made())), "utf-8")
    return out, done[1], target


def cmd_game(key, kart=0, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    row = find_map(key)
    out, seconds, target = game_file(row, kart, repeat, race)
    kept = game_recording(row["track"])[1]
    print(f"RESULT 생성 완료: {out.relative_to(HERE.parent.parent)} ({row['name']}, AI {seconds}초). 게임 적용 방법:\n"
          f"  1. 문서\\{GAME_FOLDER} 폴더를 엽니다. " + (f"본인 기록은 이미 백업되어 있으므로({kept[-1].name}) 이 단계는 건너뜁니다.\n" if kept else
                                              f"기존 {target.name} 파일의 이름을 바꿔 백업해 두세요(예: 끝에 .backup 추가).\n") +
          f"  2. 방금 생성된 {out.name} 파일을 해당 폴더에 복사하세요" + ("(같은 이름의 기존 파일 덮어쓰기)" if kept else "") + ". 파일명은 변경하지 마세요.\n"
          "  3. 게임에 들어가 평소 본인 고스트와 대결하던 메뉴를 열면 상대가 AI로 바뀝니다.\n"
          "본인 기록으로 되돌리려면 복사한 파일을 삭제하고 백업 파일의 이름을 원래대로 복원하세요.\n"
           f"(이 과정은 python newmap.py install {row['track']} --kart {kart} 로 자동 적용할 수 있으며, 복원은 restore 를 사용하세요.)")


def cmd_install(key, kart=0, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    row = find_map(key)
    out, seconds, target = game_file(row, kart, repeat, race)
    note = "게임 폴더에 기존 트랙 리플레이가 없었습니다"
    if target.exists():
        if digest(target) == digest(out):
            print(f"RESULT 게임 폴더에 이미 동일한 파일이 적용되어 있습니다({row['name']}, AI {seconds}초).")
            return
        if digest(target) in made():
            note = "기존에 적용되어 있던 이전 AI 파일을 새 파일로 교체했습니다"
        else:
            backup = target.with_name(target.name + ".backup")
            if backup.exists() and digest(backup) != digest(target):  # an earlier backup is never written over
                backup = target.with_name(f"{target.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}")
            if not backup.exists():
                shutil.copyfile(target, backup)
            if digest(backup) != digest(target):
                raise SystemExit("본인 기록 백업에 실패하여 게임 폴더를 변경하지 않았습니다.")
            note = f"본인 기록을 {backup.name} 파일로 백업했습니다"
    shutil.copyfile(out, target)
    if digest(target) != digest(out):
        raise SystemExit(f"게임 폴더에 복사한 뒤 검증에 실패했습니다. 본인 기록 복원(python newmap.py restore {row['track']})을 실행해 주세요.")
    print(f"RESULT 게임 적용 완료: {row['name']} 트랙의 상대가 이제 AI({seconds}초)입니다. {note}. 게임에서 평소 본인 고스트와 대결하는 메뉴로 들어가 겨뤄 보세요.")


def cmd_restore(key):
    row = find_map(key)
    current, aside = game_recording(row["track"])
    if not aside:
        raise SystemExit("복원할 백업 기록이 없습니다" + (": 현재 게임 폴더에 있는 파일이 본인 기록입니다." if current and digest(current) not in made() else "."))
    backup = aside[-1]
    target = backup.with_name(backup.name.split(".ksv")[0] + ".ksv")
    if target.exists() and digest(target) != digest(backup) and digest(target) not in made():
        raise SystemExit(f"게임 폴더의 {target.name}은(는) AI 파일이 아니므로(새로 달성한 본인 기록일 수 있음) 변경하지 않았습니다.")
    shutil.copyfile(backup, target)
    if digest(target) != digest(backup):
        raise SystemExit(f"복원 후 검증에 실패했습니다. {backup.name} 파일을 직접 복사하여 {target.name}으로 이름을 변경해 주세요.")
    print(f"RESULT 본인 기록({target.name})으로 복원했습니다. 백업 파일 {backup.name}은(는) 그대로 유지됩니다.")


def main():
    local = "--local" in sys.argv
    argv = [arg for arg in sys.argv[1:] if arg != "--local"]
    # --kart N selects the kart itemId (0/absent = practice kart V1). Parsed globally so every command can use it.
    kart = 0
    if "--kart" in argv:
        at = argv.index("--kart")
        if at + 1 >= len(argv):
            raise SystemExit("--kart 뒤에 카트 번호를 지정해야 합니다(예: --kart 1430).")
        kart = int(argv[at + 1])
        argv = argv[:at] + argv[at + 2:]
    # --repeat N: physics ticks each decision holds. 2 is 31.25 Hz (the default);
    # 1/2/4/8/16/32/64 are 62.5/31.25/15.625/7.8125/3.90625/1.953125/0.9765625 Hz.
    repeat = frequency.DEFAULT_REPEAT
    if "--repeat" in argv:
        at = argv.index("--repeat")
        if at + 1 >= len(argv):
            raise SystemExit(f"--repeat 뒤에 {frequency.MIN_REPEAT}~{frequency.MAX_REPEAT} 사이의 정수를 지정해야 합니다.")
        try:
            repeat = int(argv[at + 1])
        except ValueError:
            raise SystemExit(f"--repeat 뒤에 {frequency.MIN_REPEAT}~{frequency.MAX_REPEAT} 사이의 정수를 지정해야 합니다.")
        if not frequency.valid(repeat):
            raise SystemExit(f"--repeat 값은 {frequency.MIN_REPEAT}~{frequency.MAX_REPEAT} 범위여야 합니다.")
        argv = argv[:at] + argv[at + 2:]
    # --mode / --speed-version / --speed-tier: the race settings every model, driver and replay is isolated by.
    def take_option(name, default):
        if name not in argv:
            return default
        at = argv.index(name)
        if at + 1 >= len(argv):
            raise SystemExit(f"{name} 뒤에 값을 지정해야 합니다.")
        value = argv[at + 1]
        del argv[at:at + 2]
        return value
    try:
        race = race_options.normalize(take_option("--mode", race_options.DEFAULT_MODE),
                                      take_option("--speed-version", race_options.DEFAULT_VERSION),
                                      take_option("--speed-tier", race_options.DEFAULT_TIER),
                                      # --kart-build: the kart's garage build; it isolates results like mode and speed.
                                      checked_build(kart, take_option("--kart-build", "")),
                                      # --flying-pet: category-52 flying pet; isolates results like mode, speed and build.
                                      checked_pet(take_option("--flying-pet", "0")))
    except ValueError as error:
        raise SystemExit(str(error))
    # --borrow-kart N: explicitly start this kart's step-2 from kart N's fastest model on the same map.
    # Absent = never borrow. Explicit 0 borrows the practice kart.
    borrow_kart = None
    if "--borrow-kart" in argv:
        at = argv.index("--borrow-kart")
        if at + 1 >= len(argv):
            raise SystemExit("--borrow-kart 뒤에 카트 번호를 지정해야 합니다(예: --borrow-kart 0).")
        borrow_kart = int(argv[at + 1])
        argv = argv[:at] + argv[at + 2:]
    from_first = None
    if "--from-first" in argv:
        at = argv.index("--from-first")
        if at + 1 >= len(argv):
            raise SystemExit("--from-first 뒤에 최근 1단계 작업명을 지정해야 합니다.")
        from_first = argv[at + 1]
        argv = argv[:at] + argv[at + 2:]
    command, *rest = argv or [""]
    seed = None
    train_bf16 = False
    train_minibatch = None
    train_lr = None
    train_critic_loss = "mse"
    train_critic_bins = None
    train_critic_vmin = None
    train_critic_vmax = None
    train_critic_popart_reset = "auto"
    train_link_reward = None
    train_link_min_kmh = None
    train_link_reward_anneal = False
    train_sc_start = ""
    train_sc_prob = 0.0
    if command in HOURS:
        if "--shortcut-start" in rest:
            at = rest.index("--shortcut-start")
            if at + 1 >= len(rest):
                raise SystemExit("--shortcut-start 뒤에 설정 파일명을 지정해야 합니다.")
            train_sc_start = str(rest[at + 1]).strip()
            rest = rest[:at] + rest[at + 2:]
        if "--shortcut-start-prob" in rest:
            at = rest.index("--shortcut-start-prob")
            if at + 1 >= len(rest):
                raise SystemExit("--shortcut-start-prob 뒤에 0~1 사이의 숫자를 지정해야 합니다.")
            try:
                train_sc_prob = float(rest[at + 1])
            except ValueError:
                raise SystemExit("--shortcut-start-prob 뒤에 0~1 사이의 숫자를 지정해야 합니다.")
            if not 0.0 <= train_sc_prob <= 1.0:
                raise SystemExit("--shortcut-start-prob 값은 0~1 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--bf16" in rest:
            train_bf16 = True
            rest = [a for a in rest if a != "--bf16"]
        if "--link-reward-anneal" in rest:
            train_link_reward_anneal = True
            rest = [a for a in rest if a != "--link-reward-anneal"]
        if "--link-reward" in rest:
            at = rest.index("--link-reward")
            if at + 1 >= len(rest):
                raise SystemExit("--link-reward 뒤에 숫자를 지정해야 합니다.")
            try:
                train_link_reward = float(rest[at + 1])
            except ValueError:
                raise SystemExit("--link-reward 뒤에 숫자를 지정해야 합니다.")
            if not 0.0 <= train_link_reward <= 50.0:
                raise SystemExit("--link-reward 값은 0~50 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--link-min-kmh" in rest:
            at = rest.index("--link-min-kmh")
            if at + 1 >= len(rest):
                raise SystemExit("--link-min-kmh 뒤에 숫자를 지정해야 합니다.")
            try:
                train_link_min_kmh = float(rest[at + 1])
            except ValueError:
                raise SystemExit("--link-min-kmh 뒤에 숫자를 지정해야 합니다.")
            if not 0.0 <= train_link_min_kmh <= 500.0:
                raise SystemExit("--link-min-kmh 값은 0~500 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--minibatch" in rest:
            at = rest.index("--minibatch")
            if at + 1 >= len(rest):
                raise SystemExit("--minibatch 뒤에 정수를 지정해야 합니다.")
            try:
                train_minibatch = int(rest[at + 1])
            except ValueError:
                raise SystemExit("--minibatch 뒤에 정수를 지정해야 합니다.")
            if not 4096 <= train_minibatch <= 16777216:
                raise SystemExit("--minibatch 값은 4096~16777216 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--lr" in rest:
            at = rest.index("--lr")
            if at + 1 >= len(rest):
                raise SystemExit("--lr 뒤에 숫자를 지정해야 합니다.")
            try:
                train_lr = float(rest[at + 1])
            except ValueError:
                raise SystemExit("--lr 뒤에 숫자를 지정해야 합니다.")
            if not 1e-6 <= train_lr <= 0.01:
                raise SystemExit("--lr 값은 1e-6~0.01 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--critic-loss" in rest:
            at = rest.index("--critic-loss")
            if at + 1 >= len(rest):
                raise SystemExit("--critic-loss 뒤에 mse, hl_gauss 또는 hl_gauss_popart를 지정해야 합니다.")
            train_critic_loss = str(rest[at + 1]).strip()
            if train_critic_loss not in ("mse", "hl_gauss", "hl_gauss_popart"):
                raise SystemExit("--critic-loss 값은 mse, hl_gauss 또는 hl_gauss_popart여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--critic-popart-reset" in rest:
            at = rest.index("--critic-popart-reset")
            if at + 1 >= len(rest):
                raise SystemExit("--critic-popart-reset 뒤에 auto, stats, full 또는 keep을 지정해야 합니다.")
            train_critic_popart_reset = str(rest[at + 1]).strip()
            if train_critic_popart_reset not in POPART_RESET_MODES:
                raise SystemExit("--critic-popart-reset 값은 auto, stats, full 또는 keep여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--critic-bins" in rest:
            at = rest.index("--critic-bins")
            if at + 1 >= len(rest):
                raise SystemExit("--critic-bins 뒤에 5~255 사이의 정수를 지정해야 합니다.")
            try:
                train_critic_bins = int(rest[at + 1])
            except ValueError:
                raise SystemExit("--critic-bins 뒤에 5~255 사이의 정수를 지정해야 합니다.")
            if not 5 <= train_critic_bins <= 255:
                raise SystemExit("--critic-bins 값은 5~255 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--critic-vmin" in rest:
            at = rest.index("--critic-vmin")
            if at + 1 >= len(rest):
                raise SystemExit("--critic-vmin 뒤에 숫자를 지정해야 합니다.")
            try:
                train_critic_vmin = float(rest[at + 1])
            except ValueError:
                raise SystemExit("--critic-vmin 뒤에 숫자를 지정해야 합니다.")
            if not -50.0 <= train_critic_vmin <= 0.0:
                raise SystemExit("--critic-vmin 값은 -50~0 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--critic-vmax" in rest:
            at = rest.index("--critic-vmax")
            if at + 1 >= len(rest):
                raise SystemExit("--critic-vmax 뒤에 숫자를 지정해야 합니다.")
            try:
                train_critic_vmax = float(rest[at + 1])
            except ValueError:
                raise SystemExit("--critic-vmax 뒤에 숫자를 지정해야 합니다.")
            if not 0.0 <= train_critic_vmax <= 50.0:
                raise SystemExit("--critic-vmax 값은 0~50 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
        if "--seed" in rest:
            at = rest.index("--seed")
            if at + 1 >= len(rest):
                raise SystemExit("--seed 뒤에 0~999999 사이의 정수를 지정해야 합니다.")
            try:
                seed = int(rest[at + 1])
            except ValueError:
                raise SystemExit("--seed 뒤에 0~999999 사이의 정수를 지정해야 합니다.")
            if not 0 <= seed <= 999_999:
                raise SystemExit("--seed 값은 0~999999 범위여야 합니다.")
            rest = rest[:at] + rest[at + 2:]
    if from_first is not None and (command != "next" or borrow_kart is not None):
        raise SystemExit("--from-first 는 2단계에서만 사용할 수 있으며 다른 카트에서 라인을 빌려올 수 없습니다.")
    if command == "list" and len(rest) <= 1:
        cmd_list(*rest)
    elif command == "check" and len(rest) == 1:
        cmd_check(rest[0])
    elif command == "machines" and not rest:
        cmd_machines()
    elif command == "drill":
        flying = "--flying" in rest
        parts = [a for a in rest if a != "--flying"]
        entropy = None
        if "--entropy" in parts:
            at = parts.index("--entropy")
            if at + 1 >= len(parts):
                raise SystemExit("--entropy 뒤에 숫자를 지정해야 합니다(예: --entropy 0.05).")
            entropy = float(parts[at + 1])
            parts = parts[:at] + parts[at + 2:]
        if len(parts) in (3, 4):
            cmd_drill(parts[0], parts[1], int(parts[2]), float(parts[3]) if len(parts) == 4 else 1.0, local, flying, entropy,
                      kart, repeat, race)
        else:
            raise SystemExit(__doc__)
    elif command == "custom":
        if borrow_kart is not None:
            raise SystemExit("custom 에서는 다른 카트의 모델을 빌려올 수 없습니다. 다른 카트의 주행 라인을 빌려오려면 next 에 --borrow-kart 를 사용하세요.")
        kinds = {name: kind for name, _, kind, *_ in KNOBS}
        settings, switches, parts, chosen, words = {}, [], [], {"--from": None, "--after": None, "--after-which": "best", "--tag": "", "--ksv-reference": None, "--critic-loss": "mse", "--critic-popart-reset": "auto", "--arch": "", "--min-repress-ticks": None, "--shortcut-start": "", "--shortcut-start-prob": None}, iter(rest)
        for word in words:
            if word in kinds or word in chosen:
                value = next(words, None)
                if value is None:
                    raise SystemExit(f"{word} 뒤에 값을 지정해야 합니다.")
                if word in chosen:
                    chosen[word] = value
                    continue
                try:
                    settings[word] = kinds[word](value)
                except ValueError:
                    raise SystemExit(f"{word} 뒤에 {'정수' if kinds[word] is int else '숫자'}를 지정해야 합니다(현재 값: {value}).")
            elif word in [name for name, *_ in SWITCHES]:
                switches.append(word)
            elif word.startswith("--") and word not in ("--queue", "--dry-run"):
                raise SystemExit(f"custom 에서 알 수 없는 옵션입니다: {word}. 설정 가능한 옵션: {' '.join([*kinds, *(name for name, *_ in SWITCHES)])}")
            else:
                parts.append(word)
        flags, parts = [word for word in parts if word.startswith("--")], [word for word in parts if not word.startswith("--")]
        if len(parts) not in (2, 3):
            raise SystemExit(__doc__)
        if chosen["--critic-loss"] not in ("mse", "hl_gauss", "hl_gauss_popart"):
            raise SystemExit("--critic-loss 값은 mse, hl_gauss 또는 hl_gauss_popart여야 합니다.")
        if chosen["--critic-popart-reset"] not in POPART_RESET_MODES:
            raise SystemExit("--critic-popart-reset 값은 auto, stats, full 또는 keep여야 합니다.")
        mrt_val = None
        if chosen["--min-repress-ticks"] is not None:
            try:
                mrt_val = int(chosen["--min-repress-ticks"])
            except ValueError:
                raise SystemExit("--min-repress-ticks 뒤에 0~60 사이의 정수를 지정해야 합니다.")
            if not 0 <= mrt_val <= 60:
                raise SystemExit("--min-repress-ticks 값은 0~60 범위여야 합니다.")
        if chosen["--after-which"] not in ("best", "last"):
            raise SystemExit("--after-which 값은 best 또는 last여야 합니다.")
        sc_prob_val = 0.0
        if chosen["--shortcut-start-prob"] is not None:
            try:
                sc_prob_val = float(chosen["--shortcut-start-prob"])
            except ValueError:
                raise SystemExit("--shortcut-start-prob 뒤에 0~1 사이의 숫자를 지정해야 합니다.")
            if not 0.0 <= sc_prob_val <= 1.0:
                raise SystemExit("--shortcut-start-prob 값은 0~1 범위여야 합니다.")
        cmd_custom(parts[0], parts[1], float(parts[2]) if len(parts) == 3 else 1.0, local, kart, chosen["--from"], settings, switches,
                   chosen["--tag"], "--queue" in flags, "--dry-run" in flags, repeat, race, chosen["--ksv-reference"],
                   critic_loss=chosen["--critic-loss"], arch=str(chosen["--arch"] or "").strip(), min_repress_ticks=mrt_val,
                   critic_popart_reset=chosen["--critic-popart-reset"],
                   after=chosen["--after"], after_which=chosen["--after-which"],
                   sc_start=str(chosen["--shortcut-start"] or "").strip(), sc_prob=sc_prob_val)
    elif command in HOURS and len(rest) in (2, 3):
        if borrow_kart == kart and not race_options.build_of(race):
            raise SystemExit("자기 자신에게 빌려올 수는 없습니다. --borrow-kart 에는 다른 카트 번호를 입력하세요.")
        cmd_train(command, rest[0], rest[1], float(rest[2]) if len(rest) == 3 else HOURS[command],
                  local, kart, borrow_kart, from_first, seed, repeat, race,
                  bf16=train_bf16, minibatch=train_minibatch, lr=train_lr, critic_loss=train_critic_loss,
                  critic_bins=train_critic_bins, critic_vmin=train_critic_vmin, critic_vmax=train_critic_vmax,
                  critic_popart_reset=train_critic_popart_reset,
                  link_reward=train_link_reward, link_min_kmh=train_link_min_kmh,
                  link_reward_anneal=train_link_reward_anneal,
                  sc_start=train_sc_start, sc_prob=train_sc_prob)
    elif command == "status" and len(rest) <= 1:
        cmd_status(*rest)
    elif command == "replay" and (len(rest) == 1 or len(rest) == 3 and rest[1] == "--job"):
        cmd_replay(rest[0], kart, rest[2] if len(rest) == 3 else None, repeat, race)
    elif command == "probe" and len(rest) == 1:
        cmd_probe(rest[0], kart, repeat, race)
    elif command == "probe-delete" and len(rest) == 1:
        cmd_probe_delete(rest[0], kart, repeat, race)
    elif command in ("game", "install") and len(rest) == 1:
        {"game": cmd_game, "install": cmd_install}[command](rest[0], kart, repeat, race)
    elif command == "restore" and len(rest) == 1:
        cmd_restore(rest[0])
    elif command == "stop" and len(rest) == 1:
        farm.ask({"cmd": "stop", "job": rest[0]})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
