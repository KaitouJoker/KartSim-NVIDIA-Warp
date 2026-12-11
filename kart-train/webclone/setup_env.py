"""Prepare a computer for the web line (offline web version, training panel, training, AI page). Windows / macOS / Linux.

  python setup_env.py            check everything and do the steps that are missing
  python setup_env.py --check    only report, change nothing
  python setup_env.py --venv     always put the Python packages into <project>/.venv
  python setup_env.py --no-venv  always put them into the Python that runs this

What it prepares:
  1. a validated CPU or CUDA runtime in <project>/.venv, using the same installer as remote workers.
     The launchers and local training worker reuse it.
  2. the game client sources this project builds on, in webclone/KartSim-src, plus the changes kept in
     upstream/*.patch. Inside a KartSim checkout (this project is its kart-train folder) they are a build copy of
     that checkout's own client folder, refreshed whenever client/ changes, so the trainer and the game run one
     physics. The stand-alone package downloads the client folder of the public repository at the commit it was
     developed against, as an archive from GitHub or a GitHub proxy (no git needed), checked against that commit.
  3. the npm packages of KartSim-src/client
  4. the two files the bundles expect next to the client sources
  5. the resource mirror webclone/site (4.5 GB): the web page files from kartweb.app, then the packs from kartweb.app,
     GitHub LFS or a GitHub proxy, fastest first, each checked against its sha256. Interrupted downloads resume.
Then it bundles the training environment and unpacks one track, which exercises all of the above.
Running it again is harmless: finished steps are skipped.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "KartSim-src"
CLIENT = SRC / "client"
CACHE = ROOT / ".cache"
SITE = HERE / "site"
VENV = ROOT / ".venv"
MANIFEST = HERE / "probe2" / "___p3553_resources.json"
# nothing copies these next to the client sources by itself; the bundles are made and run there
PLACED = {"esbuild-bench.mjs": HERE / "bench" / "esbuild-bench.mjs", "practiceV1-param.xml": HERE / "evidence" / "practiceV1-param.xml",
          # kart/character look of exported ghosts (train.py --ksv-look default)
          "result_r01.ksv": HERE / "evidence" / "result_r01.ksv"}
CHECK_ONLY = "--check" in sys.argv
PROBLEMS = []
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "farm"))
import mirror as mirror_tool
import worker as runtime
import upstream_src


def say(mark, text):
    print(f"[{mark}] {text}", flush=True)


def problem(text):
    PROBLEMS.append(text)
    say("부족", text)


def quiet(command, cwd=None):
    """Runs a command without showing it: (exit code, what it printed)."""
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              shell=isinstance(command, str), env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    except OSError as error:
        return 1, str(error)
    return done.returncode, (done.stdout + done.stderr).strip()


def shown(command, cwd=None):
    """Runs a long command with its own output on the screen. True when it worked."""
    say("진행", command if isinstance(command, str) else " ".join(str(part) for part in command))
    # the pointer files of the 4.5 GB resource packs are enough here: git-lfs must not download the packs themselves
    return subprocess.run(command, cwd=cwd, shell=isinstance(command, str), env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}).returncode == 0


def tools():
    if sys.version_info < (3, 10):
        problem(f"Python 버전이 너무 낮습니다 ({sys.version.split()[0]}): Python 3.11(python.org)을 설치해 주세요.")
    else:
        say("완료", f"Python {sys.version.split()[0]}")
    hints = {"node": "Node.js: nodejs.org에서 LTS 버전(22 이상)을 설치한 뒤 터미널 창을 다시 열어 주세요.",
             "npm": "npm: Node.js와 함께 설치됩니다."}
    for name, hint in hints.items():
        if not shutil.which(name):
            problem(f"찾을 수 없음 — {hint}")
            continue
        code, out = quiet(f"{name} --version")
        say("완료", f"{name} {out.splitlines()[0] if code == 0 and out else ''}")
        if name == "node" and code == 0 and out.lstrip("v").split(".")[0].isdigit() and int(out.lstrip("v").split(".")[0]) < 22:
            problem(f"Node.js 버전이 너무 낮습니다 ({out}): 22 이상 LTS 버전을 설치해 주세요.")
    return all(shutil.which(name) for name in hints)


def packages():
    """Prepare the runtime the shipped launchers use, with real device validation."""
    venv_python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    in_place = "--no-venv" in sys.argv and "--venv" not in sys.argv
    target = Path(sys.executable) if in_place else venv_python
    if CHECK_ONLY:
        info = runtime.probe_python(target) if target.exists() else None
        if not info or (runtime.cuda_supported() and info["device"] != "cuda"):
            return problem("학습 환경이 장치 검증을 통과하지 못했습니다. setup을 실행해 자동 설치/복구해 주세요.")
    else:
        try:
            info = runtime.prepare_python(ROOT, in_place=in_place, reuse_current=False)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            return problem(f"학습 환경 설치 실패: {error}; 문제 해결 후 setup을 다시 실행해 주세요.")
    say("완료", f"학습 환경: {info['device']} · Torch {info['torch']} · {info.get('gpu') or 'CPU'} ({info['python']})")
    return Path(info["python"])


def upstream():
    """webclone/KartSim-src with upstream/*.patch applied: a build copy of the surrounding KartSim checkout's client
    folder, or (stand-alone package) the commit this project was developed against."""
    source = upstream_src.repository(ROOT)
    if source is not None:
        if not upstream_repository(source):
            return False
    elif not upstream_pinned():
        return False
    for patch in sorted((HERE / "upstream").glob("*.patch")):
        state = upstream_src.apply_patch(SRC, patch.read_text("utf-8"), check_only=CHECK_ONLY)
        if state == "applied":
            say("완료", f"패치 {patch.name} 이미 적용됨")
        elif state == "missing":
            problem(f"패치 {patch.name}가 아직 적용되지 않았습니다.")
        elif state == "done":
            say("완료", f"패치 {patch.name} 적용 완료")
        elif source is not None:
            return problem(f"패치 {patch.name} 적용 실패: 저장소 client/의 해당 코드가 변경되어 webclone/upstream/{patch.name}을 현재 client/에 맞게 수정해야 합니다.")
        else:
            return problem(f"패치 {patch.name} 적용 실패: KartSim-src/client의 해당 코드가 수정되었습니다. webclone/KartSim-src를 삭제한 뒤 다시 실행하면 새로 내려받습니다.")
    return True


def upstream_repository(source):
    """KartSim-src/client as an up-to-date build copy of the checkout's own client folder."""
    if upstream_src.present(SRC, source):
        return say("완료", "게임 클라이언트 소스: 저장소 client/ (빌드 사본 webclone/KartSim-src 최신 상태)") or True
    if CHECK_ONLY:
        return problem("저장소 client/ 소스가 변경되었으나 학습용 빌드 사본 webclone/KartSim-src가 아직 동기화되지 않았습니다.")
    modules = None
    if CLIENT.is_dir() and not (SRC / upstream_src.SYNCED).is_file():
        # A copy that did not come from this checkout (the stand-alone package's download, say): keep it aside
        # rather than mixing files. Its npm packages move over when both want exactly the same ones.
        aside = SRC / f"client.old-{int(time.time())}"
        CLIENT.rename(aside)
        say("진행", f"KartSim-src/client가 저장소 client/에서 동기화된 사본이 아니어서 {aside.name}(으)로 백업했습니다")
        lock = aside / "package-lock.json"
        if (aside / "node_modules").is_dir() and lock.is_file() and lock.read_bytes() == (source / "package-lock.json").read_bytes():
            modules = aside / "node_modules"
    try:
        mark, written, removed = upstream_src.sync(source, SRC)
    except OSError as error:
        return problem(f"저장소 client/에서 게임 클라이언트 소스 동기화 실패 ({error}).")
    if modules is not None and not (CLIENT / "node_modules").exists():
        modules.rename(CLIENT / "node_modules")
    say("완료", f"게임 클라이언트 소스: 저장소 client/에서 webclone/KartSim-src로 동기화 완료 (변경 {written}개, 삭제 {removed}개, 버전 {mark[:7]})")
    return True


def upstream_pinned():
    """KartSim-src/client at the commit the stand-alone package was developed against."""
    commit = upstream_src.COMMIT[:7]
    if not upstream_src.present(SRC):
        if (SRC / ".git" / "HEAD").is_file() and CLIENT.is_dir():
            return problem(f"webclone/KartSim-src가 다른 버전의 git 저장소(필요 버전: {commit})여서 건드리지 않았습니다.")
        if CHECK_ONLY:
            return problem("게임 클라이언트 소스 webclone/KartSim-src가 아직 다운로드되지 않았습니다.")
        if CLIENT.is_dir():  # a copy of unknown version: keep it aside rather than mixing files
            aside = SRC / f"client.old-{int(time.time())}"
            CLIENT.rename(aside)
            say("진행", f"KartSim-src/client 버전을 알 수 없어 {aside.name}(으)로 백업했습니다")
        try:
            upstream_src.fetch(SRC, CACHE, say=lambda text: say("진행", text))
        except OSError as error:
            return problem(f"게임 클라이언트 소스 다운로드 실패 ({error}). 네트워크가 복구되면 다시 실행해 주세요. 중단된 지점부터 이어받습니다.")
    say("완료", f"게임 클라이언트 소스 KartSim-src @ {commit} (무결성 확인 완료)")
    return True


def npm_packages():
    if (CLIENT / "node_modules" / "esbuild" / "package.json").exists() and (CLIENT / "node_modules" / "vite" / "package.json").exists():
        return say("완료", "npm 패키지 설치됨 (KartSim-src/client/node_modules)") or True
    if CHECK_ONLY:
        return problem("npm 패키지가 아직 설치되지 않았습니다 (KartSim-src/client).")
    if not (shown("npm ci", CLIENT) or shown("npm install", CLIENT)) or not (CLIENT / "node_modules" / "esbuild" / "package.json").exists():
        return problem("npm 패키지 설치 실패. 위 npm 오류를 확인해 주세요 (대부분 네트워크 문제입니다).")
    say("완료", "npm 패키지 설치 완료")
    return True


def placed():
    for name in placed_files(CLIENT):
        if CHECK_ONLY:
            return problem(f"KartSim-src/client에 {name} 파일이 아직 없습니다.")
        shutil.copyfile(PLACED[name], CLIENT / name)
    say("완료", "번들 스크립트, 연습 카트 파라미터, 리플레이 외형 템플릿을 KartSim-src/client에 배치 완료")
    return True


def placed_files(client=CLIENT):
    """Names in PLACED that are missing or differ from their packaged source."""
    return [name for name, source in PLACED.items()
            if not (client / name).is_file() or (client / name).read_bytes() != source.read_bytes()]


def page_ok(path):
    """The page index files setup depends on; a truncated download must not count as present."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        if path.name == "archive-index":
            zlib.decompress(path.read_bytes())
        elif path.name == "resources" and path.parent.name == "__p3553":
            json.loads(path.read_text("utf-8"))
    except (OSError, ValueError, zlib.error):
        return False
    return True


def mirror():
    wanted = json.loads(MANIFEST.read_text("utf-8"))["files"]
    packs = SITE / "p3553"

    def missing():
        wrong = [f["name"] for f in wanted if not (packs / f["name"]).is_file() or (packs / f["name"]).stat().st_size != f["size"]]
        page = [name for name in ("index.html", "__p3553/archive-index", "__p3553/resources") if not page_ok(SITE / name)]
        return wrong, page

    def missing_assets():
        """Page assets discovered by mirror.py, which setup must not silently skip."""
        state = HERE / "state.json"
        if not state.is_file():
            return []
        try:
            refs = json.loads(state.read_text("utf-8")).get("refs", [])
        except (OSError, ValueError):
            return []
        return [ref for ref in refs if not mirror_tool.ok(ref) or mirror_tool.is_html_error(ref)]

    wrong, page = missing()
    assets = missing_assets()
    if (wrong or page or assets) and not CHECK_ONLY:
        size = sum(f["size"] for f in wanted if f["name"] in set(wrong)) / 1073741824
        say("진행", f"게임 리소스 다운로드: 웹 파일{'' if page else ' (이미 있음)'}"
                  f"{f', 페이지 에셋 {len(assets)}개' if assets else ''}, 리소스 팩 {len(wrong)}개 약 {size:.1f} GB. "
                  "언제든 창을 닫아도 되며 다시 실행하면 이어서 다운로드합니다.")
        if page or assets:
            shown([sys.executable, str(HERE / "mirror.py"), "sync"], HERE)
            shown([sys.executable, str(HERE / "mirror.py"), "binaries"], HERE)
        if wrong:
            shown([sys.executable, str(HERE / "fetch_packs.py")], HERE)
        wrong, page = missing()
        assets = missing_assets()
    if not wrong and not page and not assets:
        say("완료", f"리소스 미러 webclone/site: 리소스 팩 {len(wanted)}개 모두 존재 및 크기 정상 (이 도구로 받은 파일은 개별 검증 완료; 복사해 온 경우 python webclone/verify.py로 검증 가능)")
        return True
    problem(f"리소스 미러 webclone/site 불완전: 리소스 팩 {len(wrong)}/{len(wanted)}개 누락"
            + (f", 웹 파일 {', '.join(page)} 누락" if page else "")
            + (f", 페이지 에셋 {len(assets)}개 누락" if assets else "") + ". "
            + ("setup을 실행하면 자동으로 다운로드합니다." if CHECK_ONLY else "네트워크가 끊겼을 가능성이 높습니다. setup을 다시 실행하면 완료된 파일은 건너뛰고 이어받습니다."))


def exercise(python):
    """Bundles the training environment and unpacks one track: Python packages, node, the sources, the patch and the mirror together."""
    code, out = quiet([str(python), "-c", "import sys; sys.path.insert(0, sys.argv[1]); import train; print('TRACK', train.prepare('village_R01')[0])",
                       str(HERE / "rl")])
    if code == 0 and "TRACK village_R01-track.1s" in out:
        return say("완료", "시범 실행: 학습 환경 번들링 완료, 트랙 '빌리지 고가의 질주' 추출 성공")
    problem("시범 실행 실패 (학습 환경 번들링 및 트랙 추출):\n" + out[-800:])


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    print(f"프로젝트 폴더: {ROOT}\n" + ("(점검 전용 — 변경 사항 없음)\n" if CHECK_ONLY else ""), flush=True)
    marker = ROOT / '.cache' / 'setup-ok'
    if not CHECK_ONLY:
        marker.unlink(missing_ok=True)  # start.bat keeps installing until a run finishes cleanly
    have_tools = tools()
    python = packages()
    ready = have_tools and upstream() and npm_packages() and placed()
    have_mirror = mirror()
    if python and ready and have_mirror and not CHECK_ONLY:
        exercise(python)
    if os.name != "nt" and not CHECK_ONLY:  # a zip made on Windows loses the "can be double-clicked" mark of the Mac launchers
        for path in ROOT.glob("*.command"):
            path.chmod(path.stat().st_mode | 0o111)
    print()
    if PROBLEMS:
        print(f"아직 {len(PROBLEMS)}개 항목이 완료되지 않았습니다 (위 [부족] 표시 확인). 해결 후 다시 실행하면 완료된 단계는 건너뜁니다.")
        raise SystemExit(1)
    if not CHECK_ONLY:
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("ok", "utf-8")
    print("모든 준비가 완료되었습니다." + ("" if CHECK_ONLY else " 앞으로 start.bat(Mac: start.command)을 실행해 학습 패널을 열 수 있으며, 오프라인 주행은 패널 오른쪽 상단에서 시작합니다."))


if __name__ == "__main__":
    main()
