"""Start the panel's hub and local worker inside the panel process lifetime."""
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import farm
import worker

LOCAL_FOLDER = farm.HERE / "local-worker"
LOGS = farm.HERE.parents[1] / "logs"


def admin(body):
    request = urllib.request.Request(f"http://127.0.0.1:{farm.PORT}/admin", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError(result["error"])
    if not isinstance(result.get("lines"), list):
        raise RuntimeError("작업 허브 포트에서 인식할 수 없는 응답을 반환했습니다.")
    return result


def spawn(script, args, log_name):
    LOGS.mkdir(parents=True, exist_ok=True)
    options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} \
        if os.name == "nt" else {"start_new_session": True}
    with (LOGS / log_name).open("ab") as output:
        return subprocess.Popen([sys.executable, "-u", "-X", "utf8", str(script), *args], cwd=script.parent,
                                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, **options)


def check_hub_home():
    """Refuse a hub that answers on our port but belongs to another copy of the project."""
    home = admin({"cmd": "workers"}).get("home")
    if not home or Path(home).resolve() != farm.HERE:
        raise RuntimeError(f"포트 {farm.PORT}이(가) 다른 프로젝트의 작업 허브에서 사용 중입니다 ({home or '구버전, 경로 알 수 없음'}). "
                           "해당 프로젝트 패널에서 '백그라운드 서비스 중지'를 누르거나 해당 farm.py 프로세스를 종료한 뒤 다시 열어 주세요.")


def ensure_hub():
    try:
        check_hub_home()
        return
    except OSError:
        # Do not mistake a different service on the port for a working farm hub.
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", farm.PORT)) == 0:
                raise RuntimeError(f"포트 {farm.PORT}이(가) 이미 사용 중이지만 정상적인 작업 허브가 아닙니다.")
    child = spawn(farm.HERE / "farm.py", ["serve"], "panel-hub.log")
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError("작업 허브 시작 실패. logs/panel-hub.log를 확인해 주세요.")
        try:
            check_hub_home()
            return
        except OSError:
            time.sleep(.2)
    raise RuntimeError("작업 허브 시작 시간 초과. logs/panel-hub.log를 확인해 주세요.")


def local_key(data):
    """Keep the old machine's credentials when migrating from the manual join command."""
    LOCAL_FOLDER.mkdir(parents=True, exist_ok=True)
    destination = LOCAL_FOLDER / "key.txt"
    record = data.get("workers", {}).get(socket.gethostname(), {})
    candidates = [destination, Path.home() / "kart-farm" / "key.txt", farm.HERE / "key.txt"]
    for path in candidates:
        try:
            key = path.read_text("utf-8").strip()
        except OSError:
            continue
        if hashlib.sha256(key.encode()).hexdigest() == record.get("key"):
            if path != destination:
                destination.write_text(key, "utf-8")
            return key
    try:
        with destination.open("x", encoding="utf-8") as output:
            output.write(secrets.token_hex(16))
    except FileExistsError:
        pass
    return destination.read_text("utf-8").strip()


def worker_running(hub_urls):
    # Check the worker's real OS lock, rather than relying on a heartbeat left by a closed window.
    for url in set(hub_urls):
        try:
            handle = worker.instance_lock(url)
        except SystemExit:
            return True
        handle.close()
    return False


def local_worker_running(lan_address):
    return worker_running([f"http://{host}:{farm.PORT}" for host in
                           ("127.0.0.1", "localhost", lan_address(), socket.gethostname())])


def stop_services(lan_address):
    """Drain only this machine; keep the hub alive until final uploads are acknowledged."""
    try:
        admin({"cmd": "stop-services"})
    except RuntimeError as error:
        if "unknown command" in str(error):
            raise RuntimeError("현재 실행 중인 작업 허브가 구버전 프로세스입니다. 백그라운드 서비스를 재시작해야 중지 버튼을 사용할 수 있습니다.") from error
        raise
    except OSError:
        if local_worker_running(lan_address):
            raise RuntimeError("작업 허브에 연결할 수 없으며 로컬 워커가 아직 실행 중입니다. 작업 허브를 먼저 복구한 뒤 중지해 주세요.")
        return "작업 허브와 로컬 워커가 중지되었습니다."
    try:
        deadline = time.monotonic() + 180
        while local_worker_running(lan_address):
            if time.monotonic() >= deadline:
                raise RuntimeError("로컬 워커가 아직 종료되지 않아 작업 허브를 유지합니다. logs/panel-local-worker.log를 확인한 뒤 다시 시도해 주세요.")
            time.sleep(.5)
        admin({"cmd": "shutdown"})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", farm.PORT)) != 0:
                    return "작업 허브와 로컬 워커가 중지되었습니다. 대기 중인 작업은 유지됩니다."
            time.sleep(.2)
        raise RuntimeError("작업 허브가 아직 종료되지 않았습니다. logs/panel-hub.log를 확인해 주세요.")
    except Exception:
        try:
            admin({"cmd": "cancel-stop-services"})
        except (OSError, RuntimeError):
            pass
        raise


def ensure_services(data_reader, lan_address):
    """Return only after an actual worker heartbeat; no training is submitted here."""
    ensure_hub()
    hub = f"http://127.0.0.1:{farm.PORT}"
    aliases = [hub, f"http://localhost:{farm.PORT}", f"http://{lan_address()}:{farm.PORT}",
               f"http://{socket.gethostname()}:{farm.PORT}"]
    data = data_reader()
    if worker_running(aliases):
        # An existing worker may have used a legacy tag. Keep its credentials and running jobs untouched.
        record = data.get("workers", {}).get(socket.gethostname())
        if record:
            key = local_key(data) if record.get("key") else ""
            if key and hashlib.sha256(key.encode()).hexdigest() == record["key"]:
                # Mark LAN-connected legacy local workers too, without rotating credentials.
                admin({"cmd": "local-worker", "name": socket.gethostname(), "key": key})
            elif not record.get("approved"):
                admin({"cmd": "approve", "name": socket.gethostname()})
        return "작업 허브와 로컬 워커가 이미 실행 중이어서 그대로 연결했습니다."
    key = local_key(data)
    admin({"cmd": "local-worker", "name": socket.gethostname(), "key": key})
    started = time.time()
    child = spawn(farm.HERE / "worker.py", [hub, str(LOCAL_FOLDER)], "panel-local-worker.log")
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError("로컬 워커 시작 실패. logs/panel-local-worker.log를 확인해 주세요.")
        machine = data_reader().get("workers", {}).get(socket.gethostname(), {})
        if machine.get("approved") and machine.get("seen", 0) >= started:
            return f"작업 허브와 로컬 학습 PC ({socket.gethostname()})가 자동으로 시작되었습니다."
        time.sleep(.5)
    raise RuntimeError("로컬 워커 연결이 시간 내에 완료되지 않았습니다. logs/panel-local-worker.log를 확인해 주세요.")
