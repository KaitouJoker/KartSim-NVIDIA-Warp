"""AI 现场开车（网页里看训练好的 AI 跑真图）的工具。在 webclone\\live 里运行。

  python live.py driver 图 [--kart 编号]  导出这张图和车型的最优 AI 司机（默认练习车），并与训练端核对
  python live.py page           开离线驾驶页面（自己开 / AI / 指法重放）：需要时先打包、给练出成绩的图补齐 AI 司机，再开服务并打开浏览器（http://127.0.0.1:8895/），关掉窗口即停
  python live.py drivers        给所有练出成绩的图补齐 AI 司机，有更好的模型就换成新的（page 开头会自动做这一步）
  python live.py build          重新打包 AI 页面（网页版源码加上 AI 接管的几处调用）
  python live.py selftest 图    自检：后台开一个浏览器让 AI 在页面里跑完这张图，逐拍和训练端的记录核对（比这张图的成绩多一分钟左右）
  python live.py selftest 图 [--kart 编号] [--uncapped | --hz60]  指定车型；--uncapped 检查高刷新率，--hz60 模拟普通 60 Hz 显示器

图用编号（例如 village_R01）。做好的司机文件在 webclone\\live\\drivers 里，打包好的页面在
webclone\\KartSim-src\\client\\dist-ai 里，都只留在本机。
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request
import webbrowser
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "rl")]
import config
import flying_pet
import frequency
import kart_build
import model_store
import process_lifetime
import race_options
from action_space import encode_actions  # noqa: E402

CLIENT = config.CLIENT
DRIVERS = config.LIVE_DRIVERS
PAGE = config.CLIENT / "dist-ai"
PORT = config.LIVE_PORT
# what a driver file holds besides the model; files of another version are made again (outdated_drivers)
DRIVER_VERSION = 8
# copied next to the game client and bundled there, like the training environment (train.prepare)
SOURCES = ["action-space.ts", "finish-context.ts", "route-shortcuts.ts", "stationary-roads.ts", "rail-config.ts",
           "foundation-sensors.ts", "ray-grid.ts",
           "live-policy.ts", "live-observe.ts", "live-driver.ts", "live-ref.ts", "obstacle-scene.ts",
           "virtual-walls.mjs"]
PAGE_SOURCES = ["live-clock.ts", "live-hook.ts", "live-appearance.ts", "live-policy.ts", "live-observe.ts", "live-driver.ts", "live-trajectory.ts",
                "live-replays.ts", "action-space.ts", "finish-context.ts", "vite.ai.config.ts"]


def source_file(name):
    return (config.BENCH if name in ("action-space.ts", "finish-context.ts", "route-shortcuts.ts",
                                     "stationary-roads.ts", "rail-config.ts", "obstacle-scene.ts",
                                     "foundation-sensors.ts", "ray-grid.ts",
                                     "virtual-walls.mjs") else HERE) / name


def bundle_reference(train):
    stale = False
    for name in SOURCES:
        src, dst = source_file(name), CLIENT / name
        if not dst.exists() or src.read_bytes() != dst.read_bytes():
            shutil.copyfile(src, dst)
            stale = True
    # train.prepare() bundles the training environment first; live-ref has to be redone whenever that changed too
    newest = max((CLIENT / name).stat().st_mtime for name in [*SOURCES, "kartenv.ts", "kartrl.ts"])
    out = CLIENT / "live-ref.mjs"
    if stale or not out.exists() or out.stat().st_mtime < newest:
        train.run(["node", "esbuild-bench.mjs", "live-ref.ts", "live-ref.mjs"], CLIENT)


def driver_id(track_id, kart, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    """One driver per map/kart/race/rhythm: all defaults keep the original names."""
    base = f"{track_id}-k{kart}" if kart else track_id
    return base + race_options.tag(*race) + frequency.tag(repeat)


def kart_name(kart):
    if not kart:
        return "연습용 카트 V1"
    try:
        path = config.API / "api_shop_catalog.json"
        return next(item["name"] for item in json.loads(path.read_text("utf-8"))["items"]
                    if item.get("kind") == "kart" and item.get("itemId") == kart)
    except (OSError, ValueError, StopIteration):
        return f"카트 {kart}"


def driver_profile_digest(kart):
    """Invalidate only drivers whose real resource-derived kart configuration changed."""
    import train
    # The panel asks for every map/kart on each refresh; parsing the large
    # profile file each time dominated the inventory. Re-read only on change.
    try:
        stat = (train.CLIENT / "kart-profiles.json").stat()
    except OSError:
        return train.kart_profile_digest(kart)
    key = (kart, stat.st_mtime_ns, stat.st_size)
    if key not in PROFILE_DIGESTS:
        PROFILE_DIGESTS[key] = train.kart_profile_digest(kart)
    return PROFILE_DIGESTS[key]


PROFILE_DIGESTS = {}


def training_finish_drift_guard(run_dir):
    """Read the training switch; missing config means a legacy run."""
    for candidate in (Path(run_dir) / "config.json", Path(run_dir) / "output" / "config.json"):
        try:
            cfg = json.loads(candidate.read_text("utf-8"))
            return cfg.get("finish_drift_guard") is True
        except (OSError, ValueError):
            continue
    return False


class DriverBuildBusy(SystemExit):
    pass


@contextmanager
def driver_build_lock():
    """Panel updates and page startup share temporary files and the reference bundle."""
    DRIVERS.mkdir(exist_ok=True)
    with (DRIVERS / ".driver-build.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise DriverBuildBusy("다른 창에서 AI 드라이버를 생성 중입니다. 완료된 뒤 다시 업데이트해 주세요.") from None
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def cmd_driver(key, kart=0, repeat=None, race=race_options.DEFAULT):
    with driver_build_lock():
        _cmd_driver(key, kart, frequency.DEFAULT_REPEAT if repeat is None else repeat, race)


def _cmd_driver(key, kart=0, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    import numpy as np
    import newmap
    import train

    # newmap prepends rl/ to sys.path, and rl/export_policy.py has a different API. Load our file explicitly,
    # even when the training exporter has already been imported and cached under the same module name.
    spec = importlib.util.spec_from_file_location("_kart_live_export_policy", HERE / "export_policy.py")
    export_policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_policy)

    row = newmap.find_map(key)
    track_id = row["track"]
    if newmap.virtual_walls.is_virtual(track_id):
        raise SystemExit("이 가상 벽 트랙은 학습 전용(인게임에 투명 벽 없음)이므로 AI 드라이버를 생성할 수 없습니다.")
    trained, source = newmap.best_job(track_id, kart, repeat=repeat, race=race)
    track_file, about = train.prepare(track_id)
    laps = int(about.get("laps") or row["laps"])
    bundle_reference(train)
    DRIVERS.mkdir(exist_ok=True)
    ident = driver_id(track_id, kart, repeat, race)
    model, draft, prefix = DRIVERS / f"{ident}.tmp.pt", DRIVERS / f"{ident}.tmp.json", DRIVERS / ident
    source_job = newmap.hub()["jobs"].get(source)
    shutil.copyfile(model_store.weight_path(source, "best.pt", job=source_job, runs_dir=newmap.farm.RUNS), model)  # a copy: training may replace the file meanwhile
    try:
        metadata = {"kart": kart, "kartName": kart_name(kart), "repeat": repeat,
                    **race_options.fields(race),
                    "speed": race_options.speed(*race), "booster": race_options.booster(race[0]),
                    "profileDigest": driver_profile_digest(kart),
                    "finishDriftGuard": training_finish_drift_guard(
                        model_store.output_dir(source, job=source_job, runs_dir=newmap.farm.RUNS)),
                    "builderDigest": driver_builder_digest()}
        if race_options.build_of(race):
            # A driver of a built kart only takes over a kart with the same build in the game's garage.
            metadata["buildLabel"] = kart_build.label(race_options.build_of(race))
        export_policy.export(model, draft, track_id, row["name"], laps, 0, source, metadata)
        print(f"{source} 모델(학습 최고 기록 {trained:.2f}초)로 CLI 검증 주행 2회를 진행합니다 (약 30초 소요)…", flush=True)
        def reference_run():
            return subprocess.run(["node", "live-ref.mjs", track_file, "practiceV1-param.xml", str(draft), str(laps), str(prefix)],
                                  cwd=CLIENT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        run = reference_run()
        # Some older runs were recorded before the finish-drift switch was made
        # part of the training config. If the tagged mode fails but the legacy
        # mode reproduces the trainer exactly, keep the legacy mode in the driver
        # metadata instead of making the live driver alter a verified model.
        if run.returncode != 0 and metadata["finishDriftGuard"]:
            legacy_metadata = {**metadata, "finishDriftGuard": False}
            export_policy.export(model, draft, track_id, row["name"], laps, 0, source, legacy_metadata)
            legacy = reference_run()
            if legacy.returncode == 0:
                metadata = legacy_metadata
                run = legacy
                print("RESULT 구모델 호환: 학습 당시 규칙(피니시 드리프트 제한 해제)으로 검증 통과", flush=True)
        print(run.stdout.strip(), flush=True)
        if run.returncode != 0:
            raise SystemExit("생성 실패: 웹 주행 결과와 학습 환경이 일치하지 않습니다 (위 RESULT 참고).\n" + run.stderr[-800:])
        ref = json.loads(Path(f"{prefix}-ref.json").read_text("utf-8"))
        # the same observations through the trainer's own torch code: does the page's arithmetic pick the same keys?
        seen = np.fromfile(f"{prefix}-obs.bin", dtype="<f4").reshape(len(ref["actions"]), -1)
        torch_actions = encode_actions(export_policy.reference(model, seen)).tolist()
        other = sum(1 for a, b in zip(torch_actions, ref["policyActions"]) if a != b)
        print(f"RESULT torch 대조: 총 {len(torch_actions)}회 결정 중 학습 측 알고리즘과 다른 입력 {other}회")
        if other:
            raise SystemExit("생성 실패: 동일한 입력에 대해 웹 페이지와 학습 측 알고리즘의 키 입력이 다릅니다.")
        # The page refuses takeover if its real kart differs from this verified reference.
        export_policy.export(model, draft, track_id, row["name"], laps, ref["seconds"], source,
                             {**metadata, "tuning": ref["tuning"], "rules": ref["rules"],
                               "trained": trained, "driverVersion": DRIVER_VERSION})
        draft.replace(prefix.with_suffix(".json"))
        failed_note(ident).unlink(missing_ok=True)
    finally:
        model.unlink(missing_ok=True)
        draft.unlink(missing_ok=True)
    print(f"RESULT AI 드라이버 생성 완료: {ident} ({row['name']} · {metadata['kartName']}), {laps}랩 {ref['seconds']:.3f}초, 원본 {source}.")


def failed_note(ident):
    return DRIVERS / f"{ident}.failed"


def driver_builder_digest():
    """Retry cached failures after the driver builder or exporter is fixed, keeping good drivers intact."""
    digest = hashlib.sha256()
    for path in [*(source_file(name) for name in ("live.py", "export_policy.py", "live-ref.ts")),
                 config.BENCH / "kartenv.ts", config.BENCH / "kart-build.ts", config.BENCH / "kartrl.ts",
                 config.BENCH / "route-shortcuts.ts",
                 config.BENCH / "stationary-roads.ts", config.BENCH / "rail-config.ts",
                 config.BENCH / "obstacle-scene.ts", config.BENCH / "ray-grid.ts", config.BENCH / "foundation-sensors.ts",
                 config.BENCH / "virtual-walls.mjs"]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def driver_inventory(data=None):
    """One status per map/kart/rhythm, using the same model and validity rules as the exporter."""
    import newmap

    data = newmap.hub() if data is None else data
    best = {}
    result = []
    for job in data["jobs"].values():
        if newmap.option(job, "--train-mode", "single") == "base":
            continue
        track, kart = newmap.option(job, "--map", "village_R01").lower(), newmap.kart_of(job)
        if newmap.virtual_walls.is_virtual(track):
            continue
        repeat = newmap.repeat_of(job)
        race = newmap.race_of(job)
        key = (track, kart, repeat, *race)
        if key in best:
            continue
        try:
            track_id = newmap.find_map(track)["track"]
            best[key] = (track_id, kart, repeat, race, *newmap.best_job(track_id, kart, data=data, repeat=repeat, race=race))
        except SystemExit as error:
            best[key] = None  # no model that finished a race yet, or a map that cannot be trained any more
            result.append({"track": track, "kart": kart, "repeat": repeat, **race_options.fields(race),
                           "state": "untrained", "reason": str(error)})
    builder = driver_builder_digest()
    for track_id, kart, repeat, race, seconds, job in filter(None, best.values()):
        ident = driver_id(track_id, kart, repeat, race)
        made, failed = DRIVERS / f"{ident}.json", failed_note(ident)
        try:
            file = json.loads(made.read_text("utf-8")) if made.is_file() else None
        except (OSError, ValueError):
            file = None
        if not isinstance(file, dict):
            file = None
        version = DRIVER_VERSION
        try:
            profile_digest = driver_profile_digest(kart)
        except (OSError, ValueError, KeyError) as error:
            result.append({"track": track_id, "kart": kart, "repeat": repeat, **race_options.fields(race),
                           "state": "unavailable", "reason": str(error)})
            continue
        model = {"source": job, "trained": seconds, "repeat": repeat, "driverVersion": version,
                 **race_options.fields(race),
                 "profileDigest": profile_digest, "builderDigest": builder}
        # Drivers made before race settings existed carry no mode/speed fields; they are solo/CN/standard.
        saved = {**file, "mode": file.get("mode", race_options.DEFAULT_MODE),
                 "speedVersion": file.get("speedVersion", race_options.DEFAULT_VERSION),
                 "speedTier": file.get("speedTier", race_options.DEFAULT_TIER)} if isinstance(file, dict) else None
        current = saved is not None and saved.get("kart", 0) == kart \
            and int(saved.get("repeat", frequency.DEFAULT_REPEAT)) == repeat \
            and all(saved.get(name) == value for name, value in model.items())
        try:
            previous_failure = json.loads(failed.read_text("utf-8")) == {**model, "builder": builder}
        except (OSError, ValueError):
            previous_failure = False
        why = "아직 없음" if not file else "구버전으로 생성됨" if file.get("driverVersion") != version else "현재 최고 기록 모델이 아님"
        result.append({"track": track_id, "kart": kart, "repeat": repeat, **model,
                       "state": "current" if current else "failed" if previous_failure else "outdated" if file else "missing",
                       "reason": "최신 AI 드라이버입니다. 게임 페이지를 새로고침해 사용하세요" if current else why})
    return result


def outdated_drivers():
    """Startup skips cached failures; explicit panel updates can retry them."""
    return [(row["track"], row["kart"], row["repeat"],
             race_options.from_row(row, race_options.DEFAULT),
             row["reason"], row["trained"], row["source"])
            for row in driver_inventory() if row["state"] in ("missing", "outdated")]


def cmd_drivers():
    """Makes missing/outdated drivers. Cached failures are retried when the best model or builder changes."""
    import train
    train.ensure_kart_profiles()
    todo = outdated_drivers()
    if not todo:
        print("기록이 나온 모든 트랙에 최신 최고 모델 기준 AI 드라이버가 준비되어 있습니다.", flush=True)
        return
    for number, (track_id, kart, repeat, race, why, seconds, job) in enumerate(todo, 1):
        ident = driver_id(track_id, kart, repeat, race)
        print(f"[{number}/{len(todo)}] {ident} AI 드라이버 ({why}) 생성 중 (개당 약 30초~1분 소요)…", flush=True)
        try:
            cmd_driver(track_id, kart, repeat, race)
        except DriverBuildBusy:
            raise  # another export is not evidence that this model cannot be made into a driver
        except (SystemExit, Exception) as error:  # one map failing does not stop the others or the page
            DRIVERS.mkdir(exist_ok=True)
            failed_note(ident).write_text(
                json.dumps({"source": job, "trained": seconds, "repeat": repeat,
                            **race_options.fields(race),
                            "driverVersion": DRIVER_VERSION,
                            "profileDigest": driver_profile_digest(kart),
                            "builderDigest": driver_builder_digest(),
                            "builder": driver_builder_digest()}), "utf-8")
            print(f"RESULT {ident} AI 드라이버 생성 실패, 건너뜁니다: {error}", flush=True)


def page_sources_digest():
    digest = hashlib.sha256()
    for name in PAGE_SOURCES:
        digest.update(source_file(name).read_bytes())
    for patch in sorted((config.WEBCLONE / "upstream").glob("*.patch")):
        digest.update(patch.name.encode("utf-8"))
        digest.update(patch.read_bytes())
    return digest.hexdigest()


def build(force):
    """Bundles the page when it is missing or was made from other live-*.ts sources. True when it bundled."""
    stamp, wanted = PAGE / "ai-build.json", page_sources_digest()
    if not force and (PAGE / "index.html").is_file() and stamp.is_file() \
            and json.loads(stamp.read_text("utf-8")).get("sources") == wanted:
        return False
    print("AI 오프라인 주행 페이지 번들링 중 (약 10~20초 소요)…", flush=True)
    for name in PAGE_SOURCES:
        shutil.copyfile(source_file(name), CLIENT / name)
    # The client's own vite.config.ts stamps a build with the resource manifest it reads from ../mirror (the
    # KartSim repository layout). This project keeps the resources in webclone/site, so the manifest the page
    # will really be served with is put where the client looks for it. Pages still take resources from site first.
    manifest, expected = config.SITE / "__p3553" / "resources", config.MIRROR / "__p3553" / "resources"
    if manifest.is_file() and not (expected.is_file() and expected.read_bytes() == manifest.read_bytes()):
        expected.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(manifest, expected)
    result = subprocess.run("npx vite build --config vite.ai.config.ts", cwd=CLIENT, shell=True,
                            env={**os.environ, "VITE_MULTIPLAYER_SAME_ORIGIN": "1"},
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = result.stdout + result.stderr
    (HERE / "ai-build.log").write_text(output, "utf-8")
    if result.returncode != 0 or not (PAGE / "index.html").is_file():
        raise SystemExit("AI 페이지 번들링 실패 (전체 로그: webclone/live/ai-build.log):\n" + output)
    stamp.write_text(json.dumps({"sources": wanted}), "utf-8")
    print("RESULT AI 페이지 번들링 완료.", flush=True)
    return True


def driver_tracks():
    return sorted(path.stem for path in DRIVERS.glob("*.json") if not path.name.endswith(("-ref.json", ".tmp.json")))


def ai_page_status(url):
    try:
        with urllib.request.urlopen(url + "ai/ping", timeout=2) as reply:
            status = json.load(reply)
            return status if status.get("server") == "kart-ai-live" else None
    except (OSError, ValueError):
        return None


def cmd_page(port, open_browser, refresh=True):
    url = f"http://127.0.0.1:{port}/"
    built = build(False)
    if refresh:
        try:
            cmd_drivers()
        except (SystemExit, Exception) as error:
            print(f"AI 드라이버 최신화 확인 실패 (페이지는 정상 실행되며 기존 AI 드라이버 사용 가능): {error}", flush=True)
    status = ai_page_status(url)
    if status:
        if status.get("driverIndexVersion", 1) < 2:
            raise SystemExit("구버전 AI 페이지 서버가 아직 실행 중입니다. 해당 콘솔 창을 닫고 학습 패널 오른쪽 상단에서 오프라인 주행을 다시 시작해 주세요.")
        # the running server reads the page files on every request, so a fresh bundle only needs a reload
        print(f"AI 페이지가 이미 실행 중입니다: {url}" + (" (방금 다시 번들링했으니 브라우저를 새로고침하세요)" if built else ""))
        if open_browser:
            process_lifetime.open_url(url)
        return
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"포트 {port}이(가) 다른 프로그램에서 사용 중이어서 AI 페이지를 열 수 없습니다. 다른 포트로 실행하세요: python live.py page --port 8796")
    tracks = driver_tracks()
    if tracks:
        print(f"AI 드라이버: {', '.join(tracks)}. 기본으로 AI가 활성화되며 해당 트랙 타임어택 진입 시 AI가 주행합니다. (F8: 수동/AI 전환)")
    else:
        print("아직 생성된 AI 드라이버가 없습니다. 직접 주행하거나 키 입력 리플레이를 불러올 수 있으며, 학습 패널에서 기록을 만든 뒤 다시 여세요.")
    print("이 창을 닫으면 서버가 종료됩니다.", flush=True)
    if open_browser:
        threading.Timer(1.5, process_lifetime.open_url, [url]).start()
    raise SystemExit(subprocess.run([sys.executable, str(HERE / "serve-live.py"), "--port", str(port)]).returncode)


def find_browser():
    for name in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
        for root in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            path = Path(os.environ.get(root) or "") / name
            if path.is_file():
                return path
    for path in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                 "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                 *(shutil.which(name) or "" for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"))):
        if path and Path(path).is_file():
            return Path(path)
    raise SystemExit("Chrome 또는 Edge를 찾을 수 없어 자가 테스트를 실행할 수 없습니다 (AI 페이지 자체는 정상 사용 가능).")


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def stop(process):
    if process.poll() is not None:
        return
    if os.name == "nt":  # the browser is a tree of processes
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def cmd_selftest(key, uncapped=False, kart=0, hz60=False, repeat=frequency.DEFAULT_REPEAT,
                 race=race_options.DEFAULT):
    import newmap

    track_id = newmap.find_map(key)["track"]
    ident = driver_id(track_id, kart, repeat, race)
    ref = DRIVERS / f"{ident}-ref.json"
    if not ref.is_file() or not (DRIVERS / f"{ident}.json").is_file():
        extra = "".join(f" {value}" for value in race_options.cli_args(*race))
        extra += "" if repeat == frequency.DEFAULT_REPEAT else f" --repeat {repeat}"
        raise SystemExit(f"이 트랙·카트·모드·주기 조합의 AI 드라이버가 없습니다. 먼저 실행하세요: python live.py driver {track_id} --kart {kart}{extra}")
    build(False)
    browser = find_browser()
    # its own server, browser and browser profile: an open AI page and your own browser are left alone
    page_port, debug_port = free_port(), free_port()
    profile = Path(tempfile.mkdtemp(prefix="kart-ai-selftest-"))
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    server = subprocess.Popen([sys.executable, str(HERE / "serve-live.py"), "--port", str(page_port)], **quiet)
    chrome = subprocess.Popen([str(browser), "--headless=new", f"--remote-debugging-port={debug_port}",
                               f"--user-data-dir={profile}", "--window-size=1280,720", "--mute-audio", "--no-first-run",
                               "--autoplay-policy=no-user-gesture-required",
                               # frames as fast as the computer draws them, like a display faster than the steps
                               *(["--disable-frame-rate-limit", "--disable-gpu-vsync"] if uncapped else []),
                               "about:blank"], **quiet)
    try:
        mode = "60hz" if hz60 else "uncapped" if uncapped else ""
        code = subprocess.run(["node", str(HERE / "live-selftest.mjs"), str(debug_port),
                               f"http://127.0.0.1:{page_port}/", str(ref), *([mode] if mode else [])]).returncode
    finally:
        stop(chrome)
        stop(server)
        shutil.rmtree(profile, ignore_errors=True)
    raise SystemExit(code)


def main():
    command, *rest = sys.argv[1:] or [""]
    if command in ("driver", "selftest"):
        parser = argparse.ArgumentParser(prog=f"live.py {command}")
        parser.add_argument("track")
        parser.add_argument("--kart", type=int, default=0)
        parser.add_argument("--repeat", type=int, default=frequency.DEFAULT_REPEAT)
        parser.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE)
        parser.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION)
        parser.add_argument("--speed-tier", default=race_options.DEFAULT_TIER)
        parser.add_argument("--kart-build", default="", help="카트 파츠/개조 코드 (기본값: 순정 카트)")
        parser.add_argument("--flying-pet", type=int, default=0, help="플라잉 펫 번호 (0 = 미장착)")
        if command == "selftest":
            display = parser.add_mutually_exclusive_group()
            display.add_argument("--uncapped", action="store_true")
            display.add_argument("--hz60", action="store_true")
        args = parser.parse_args(rest)
        if args.kart < 0:
            parser.error("--kart는 0 이상의 카트 번호여야 합니다")
        if not frequency.valid(args.repeat):
            parser.error(f"--repeat 값은 {frequency.MIN_REPEAT}~{frequency.MAX_REPEAT} 사이여야 합니다")
        try:
            race = race_options.normalize(args.mode, args.speed_version, args.speed_tier, args.kart_build, args.flying_pet)
        except ValueError as error:
            parser.error(str(error))
        if command == "driver":
            cmd_driver(args.track, args.kart, args.repeat, race)
        else:
            cmd_selftest(args.track, args.uncapped, args.kart, args.hz60, args.repeat, race)
    elif command == "drivers" and not rest:
        cmd_drivers()
    elif command == "build" and not rest:
        build(True)
    elif command == "page":
        port, open_browser, refresh = PORT, True, True
        while rest:
            option = rest.pop(0)
            if option == "--no-open":
                open_browser = False
            elif option == "--no-refresh":
                refresh = False
            elif option == "--port" and rest and rest[0].isdigit():
                port = int(rest.pop(0))
            else:
                print(__doc__)
                raise SystemExit(2)
        cmd_page(port, open_browser, refresh)
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
