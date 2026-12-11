"""패널 환경 점검: 각 항목이 독립적으로 실패하여 페이지에서 해결 방법을 안내할 수 있습니다."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import config


def item(name, status, detail, fix=False):
    return {"name": name, "status": status, "detail": detail, "fix": bool(fix)}


def _command(command, timeout=30):
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return result.returncode, (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return 1, str(error)


def _runtime(root):
    executable = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.exists():
        return item("학습 환경", "bad", ".venv의 Python을 찾을 수 없습니다. '복구'를 클릭해 설치를 실행하세요.", True)
    script = ("import json,sys\n"
              "try:\n import torch\n\n"
              "except Exception as e:\n print(json.dumps({'error':str(e)})); raise SystemExit(1)\n"
              "cuda=torch.cuda.is_available()\n"
              "print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,"
              "'device':'cuda' if cuda else 'cpu','gpu':torch.cuda.get_device_name(0) if cuda else ''}))")
    code, output = _command([executable, "-c", script])
    if code:
        return item("학습 환경", "bad", f".venv의 Python/Torch를 실행할 수 없습니다: {output[-300:]}. '복구'를 클릭하세요.", True)
    try:
        info = json.loads(output.splitlines()[-1])
        device = info.get("device", "cpu")
        gpu = f" · {info.get('gpu')}" if info.get("gpu") else ""
        return item("학습 환경", "ok", f"Python {info.get('python', '?')} · Torch {info.get('torch', '?')} · {device}{gpu}")
    except (ValueError, IndexError):
        return item("학습 환경", "bad", "Torch 버전을 읽지 못했습니다. '복구'를 클릭해 학습 환경을 다시 설치하세요.", True)


def _upstream(root, setup):
    src = root / "webclone" / "KartSim-src"
    try:
        if not setup.upstream_src.present(src):
            return item("게임 프론트엔드 소스 및 패치", "bad", "게임 프론트엔드 소스가 준비되지 않았습니다. '복구'를 클릭해 설치를 실행하세요.", True)
        for patch in sorted((root / "webclone" / "upstream").glob("*.patch")):
            state = setup.upstream_src.apply_patch(src, patch.read_text("utf-8"), check_only=True)
            if state not in ("done", "applied"):
                return item("게임 프론트엔드 소스 및 패치", "bad", f"패치 {patch.name}이(가) 올바르게 적용되지 않았습니다. '복구'를 클릭하세요.", True)
        return item("게임 프론트엔드 소스 및 패치", "ok", f"고정 버전 {setup.upstream_src.COMMIT[:7]} 및 패치 확인 완료")
    except Exception as error:
        return item("게임 프론트엔드 소스 및 패치", "bad", f"읽을 수 없음: {error}. '복구'를 클릭하세요.", True)


def _placed(root, setup):
    try:
        client = root / "webclone" / "KartSim-src" / "client"
        missing = setup.placed_files(client) if hasattr(setup, "placed_files") else [name for name, source in setup.PLACED.items()
                   if not (client / name).is_file() or (client / name).read_bytes() != source.read_bytes()]
        if missing:
            return item("설치 파일", "bad", f"누락되었거나 내용이 일치하지 않음: {', '.join(missing)}. '복구'를 클릭하세요.", True)
        return item("설치 파일", "ok", f"{len(setup.PLACED)}개 파일 확인 완료 (result_r01.ksv 포함)")
    except Exception as error:
        return item("설치 파일", "bad", f"읽을 수 없음: {error}. '복구'를 클릭하세요.", True)


def _mirror(root, setup):
    try:
        wanted = json.loads(setup.MANIFEST.read_text("utf-8"))["files"]
        packs = setup.SITE / "p3553"
        wrong = [entry for entry in wanted if not (packs / entry["name"]).is_file()
                 or (packs / entry["name"]).stat().st_size != entry["size"]]
        page = [name for name in ("index.html", "__p3553/archive-index", "__p3553/resources")
                if not (setup.SITE / name).is_file()]
        if wrong or page:
            return item("리소스 미러", "bad", f"누락되었거나 크기가 일치하지 않음: 리소스 {len(wrong)}/{len(wanted)}, 웹 파일 {len(page)}. '복구'를 클릭하세요.", True)
        total = sum(entry["size"] for entry in wanted)
        return item("리소스 미러", "ok", f"리소스 파일 {len(wanted)}개, {total / 1073741824:.1f} GB (크기 기준 확인)")
    except Exception as error:
        return item("리소스 미러", "bad", f"읽을 수 없음: {error}. '복구'를 클릭하세요.", True)


def _ports(root, ports, listening, hub_reader, service_probe, hub_port=config.FARM_PORT):
    rows = []
    for port in ports:
        try:
            occupied = bool(listening(port))
            if occupied:
                own_home = False
                home = ""
                if port == hub_port:
                    try:
                        home = hub_reader()
                        own_home = bool(home) and Path(home).resolve() == root / "webclone" / "farm"
                    except Exception:
                        pass
                if port == hub_port and own_home:
                    rows.append(item(f"포트 {port}", "ok", "이 프로젝트의 작업 분배 프로그램이 사용 중"))
                else:
                    identity = service_probe(port) if service_probe else ""
                    if identity:
                        rows.append(item(f"포트 {port}", "ok", identity))
                    else:
                        detail = f"다른 프로젝트 인스턴스가 사용 중: {home}" if home else "이미 사용 중이며 이 프로젝트 서비스인지 확인할 수 없습니다. 패널이 비정상 동작하면 충돌하는 프로그램을 종료하세요."
                        rows.append(item(f"포트 {port}", "warn", detail))
            else:
                rows.append(item(f"포트 {port}", "ok", "사용 가능"))
        except Exception as error:
            rows.append(item(f"포트 {port}", "warn", f"읽을 수 없음: {error}"))
    return rows


def collect(root, setup, listening, hub_reader, worker_online, disk_usage=None, setup_output="", service_probe=None,
            ports=(config.FARM_PORT, config.WORKER_DASHBOARD_PORT, config.LIVE_PORT)):
    """입력 의존성만으로 결과를 수집합니다. 외부 함수는 테스트에서 대체할 수 있습니다."""
    rows = [_runtime(root), _upstream(root, setup), _placed(root, setup), _mirror(root, setup)]
    rows.extend(_ports(Path(root).resolve(), ports, listening, hub_reader, service_probe, ports[0]))
    try:
        free = (disk_usage or shutil.disk_usage)(root).free
        gb = free / 1073741824
        rows.append(item("디스크 여유 공간", "bad" if gb < 2 else "warn" if gb < 10 else "ok", f"여유 {gb:.1f} GB"))
    except Exception as error:
        rows.append(item("디스크 여유 공간", "warn", f"읽을 수 없음: {error}"))
    rows.append(item("로컬 워커", "ok" if worker_online else "warn", "온라인" if worker_online else "오프라인입니다. start.bat을 실행해 패널에 다시 연결하세요."))
    return {"items": rows, "setup": setup_output, "updated": time.time()}

