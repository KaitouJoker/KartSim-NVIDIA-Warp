"""Training worker: asks the hub for work, trains, and sends logs and models back.

  python worker.py http://<hub computer>:8865 [FOLDER [TAG]]

One worker per computer and hub manages up to four independent trainings in one window.
TAG is retained for legacy identities. Keep the window open. It only runs the train.py that the hub's package contains, and only makes
outgoing connections to the hub.
"""
import hashlib
import importlib.util
import io
import json
import ctypes
import importlib
import os
import platform
import re
import runpy
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

UPLOADS = (
    "log.txt", "progress.csv", "config.json", "cohort_spec.json", "metrics.jsonl", "manifest.json",
    "best.pt", "last.pt", "eval.pt", "farthest.pt", "best_lora.pt", "last_lora.pt",
    "best.ksv", "best_fingering.json",
)
STOP_GRACE_SECONDS = 45
WORKER_VERSION = 7


def write_text_best_effort(path: Path, text: str, attempts: int = 5) -> bool:
    """Update a status file without treating a transient Windows sharing error as fatal."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temporary.write_text(text, "utf-8")
        for attempt in range(attempts):
            try:
                temporary.replace(path)
                return True
            except OSError:
                if attempt + 1 == attempts:
                    return False
                time.sleep(0.01 * (attempt + 1))
    except OSError:
        return False
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def failure_reason(text):
    """Return the exception from a trainer log instead of its trailing RESULT line."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    starts = [i for i, line in enumerate(lines)
              if line.startswith("Traceback (most recent call last)")]
    if starts:
        for line in reversed(lines[starts[-1] + 1:]):
            stripped = line.strip()
            if stripped.startswith(("Traceback (most recent call last)", "During handling of the above exception",
                                    "The above exception was the direct cause", "RESULT ")):
                continue
            if not line[:1].isspace():
                return stripped[:400]
    for line in reversed(lines):
        if not line.startswith("RESULT shortcutEntries="):
            return line.strip()[:400]
    return None


def memory_mb(available=False):
    """Read physical RAM, including available memory for admission of local work."""
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                            ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                            ("total_page_file", ctypes.c_ulonglong), ("avail_page_file", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                            ("avail_extended_virtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (status.avail_phys if available else status.total_phys) // (1024 * 1024)
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:" if available else "MemTotal:"):
                    return int(line.split()[1]) // 1024
        if sys.platform == "darwin":
            if available:
                result = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3, check=True)
                page_size = int(re.search(r"page size of (\d+) bytes", result.stdout)[1])
                pages = sum(int(match[1]) for match in re.finditer(
                    r"Pages (?:free|inactive|speculative):\s+(\d+)", result.stdout))
                return pages * page_size // (1024 * 1024)
            result = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                    text=True, timeout=3, check=True)
            return int(result.stdout.strip()) // (1024 * 1024)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None
    return None


def physical_memory_mb():
    return memory_mb()


def available_memory_mb():
    return memory_mb(available=True)


def reserved_cpu_count(count, percent):
    return max(1, count * (100 - percent) // 100)


def apply_training_affinity(percent):
    """Limit only the training tree; Node/Python children inherit this CPU set."""
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        handle = kernel.GetCurrentProcess()
        allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(handle, ctypes.byref(allowed), ctypes.byref(system)):
            raise OSError("학습 프로세스의 CPU 선호도를 읽을 수 없습니다.")
        cpus = [bit for bit in range(ctypes.sizeof(allowed) * 8) if allowed.value & (1 << bit)]
        mask = sum(1 << bit for bit in cpus[:reserved_cpu_count(len(cpus), percent)])
        if not kernel.SetProcessAffinityMask(handle, mask):
            raise OSError("학습 프로세스의 CPU 예약을 설정할 수 없습니다.")
    elif hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus[:reserved_cpu_count(len(cpus), percent)])


def instance_lock(hub):
    """Hold an OS lock shared by all folders/tags for this computer and hub."""
    folder = Path.home() / ".kart-farm-locks"
    folder.mkdir(exist_ok=True)
    identity = hashlib.sha256(hub.rstrip("/").lower().encode()).hexdigest()[:24]
    handle = open(folder / f"{identity}.lock", "a+b")
    if handle.tell() == 0:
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
        handle.close()
        raise SystemExit("이 PC는 이미 해당 작업 호스트에 연결되어 있습니다. PowerShell 창은 하나만 유지해 주세요.")
    return handle


def choose_python(folder=None):
    """Initial path only; dispatch waits for prepare_python to validate the runtime."""
    target = runtime_python(folder) if folder is not None else Path(sys.executable)
    return target if target.exists() else Path(sys.executable)


def runtime_python(folder):
    return Path(folder) / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def probe_python(executable):
    """Validate actual CUDA execution, including kernels for newer GPU architectures."""
    script = (
        "import json,sys,numpy,torch\n"
        "cuda=torch.cuda.is_available()\n"
        "cuda_error=''\n"
        "gpu=''\n"
        "if torch.version.cuda and not cuda:\n"
        "    try:\n"
        "        torch.cuda.init()\n"
        "    except Exception as error:\n"
        "        cuda_error=f'{type(error).__name__}: {error}'\n"
        "if cuda:\n"
        "    gpu=torch.cuda.get_device_name(0)\n"
        "device='cuda' if cuda else 'cpu'\n"
        "test_error=''\n"
        "try:\n"
        "    x=torch.ones((32,32),device=device)\n"
        "    value=(x@x).sum().item()\n"
        "    assert value==32768\n"
        "except Exception as error:\n"
        "    test_error=f'{type(error).__name__}: {error}'\n"
        "print(json.dumps(dict(python=sys.executable,torch=torch.__version__,"
        "device=device,gpu=gpu,cuda_available=cuda,cuda_version=torch.version.cuda,"
        "cuda_error=cuda_error,test_error=test_error,"
        "cuda_ok=bool(cuda and not test_error) or not torch.version.cuda)))"
    )
    try:
        result = subprocess.run([str(executable), "-c", script], capture_output=True, text=True,
                                timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0:
            return json.loads(result.stdout.strip().splitlines()[-1])
        stderr = result.stderr if isinstance(result.stderr, str) else str(result.stderr or "")
        say(f"학습 환경 검증 실패({executable}): {stderr.strip()[-1000:]}")
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        say(f"학습 환경 검증 실패({executable}): {error}")
    return None


def nvidia_executable():
    executable = shutil.which("nvidia-smi")
    if not executable and os.name == "nt":
        candidate = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        executable = str(candidate) if candidate.exists() else None
    return executable


def nvidia_present():
    executable = nvidia_executable()
    if executable:
        try:
            result = subprocess.run([executable, "--query-gpu=name", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=15,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return result.returncode == 0 and bool(result.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    return False


def cuda_supported():
    """Whether the installed CUDA Torch wheel can plausibly run this NVIDIA GPU.

    The cu128 wheels no longer contain kernels for Pascal and older cards (for
    example the Quadro P620, compute capability 6.1).  nvidia-smi alone sees
    those cards, so use its compute capability and driver queries before
    downloading a multi-gigabyte CUDA wheel. CUDA 12.8 needs an NVIDIA driver
    from the 570.26 family or newer on Windows. If an older driver cannot
    answer a query, retain the old behavior and let the real Torch probe decide.
    """
    if not nvidia_present():
        return False
    executable = nvidia_executable()
    if not executable:
        return True
    try:
        # Old nvidia-smi builds reject the compute_cap field outright; check the
        # driver alone first so a too-old driver can't fall through to cu128.
        driver_query = subprocess.run([executable, "--query-gpu=driver_version", "--format=csv,noheader"],
                                      capture_output=True, text=True, timeout=15,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if driver_query.returncode == 0 and isinstance(driver_query.stdout, str):
            for value in driver_query.stdout.splitlines():
                driver = re.search(r"^\s*(\d+)\.(\d+)", value)
                if driver and int(driver[1]) * 100 + int(driver[2]) < 57026:
                    return False
        result = subprocess.run([executable, "--query-gpu=driver_version,compute_cap", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=15,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode != 0 or not isinstance(result.stdout, str):
            return True
        capabilities = []
        for value in result.stdout.splitlines():
            fields = [field.strip() for field in value.split(",")]
            driver = re.search(r"^(\d+)\.(\d+)", fields[0]) if fields else None
            capability = re.search(r"(\d+)\.(\d+)", fields[-1]) if fields else None
            if driver and int(driver[1]) * 100 + int(driver[2]) < 57026:
                return False
            if capability:
                capabilities.append(int(capability[1]) * 10 + int(capability[2]))
        if not capabilities:
            return True
        return max(capabilities) >= 75
    except (OSError, ValueError, subprocess.SubprocessError):
        return True


TORCH_INDEXES = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cpu": "https://download.pytorch.org/whl/cpu",
}
TORCH_PACKAGE = "torch>=2.7,<3"


def prepare_python(folder, *, in_place=False, reuse_current=True):
    """Install an isolated worker runtime; never silently train on CPU on an NVIDIA host."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    target = Path(sys.executable) if in_place else runtime_python(folder)
    gpu = cuda_supported()
    if nvidia_present() and not gpu:
        say("NVIDIA GPU가 감지되었지만 현재 CUDA Torch가 GPU 연산 능력 또는 드라이버 버전 요구 사항을 충족하지 않아 CPU 학습 환경을 사용합니다.")
    configured = os.environ.get("KART_FARM_CUDA_PYTHON") if reuse_current else None
    if configured:
        info = probe_python(configured)
        if (not info or (info.get("python") and Path(info["python"]).resolve() != Path(configured).resolve())
                or info.get("device") != "cuda"):
            raise RuntimeError("KART_FARM_CUDA_PYTHON에 지정된 환경에서 CUDA를 실행할 수 없습니다. 해당 환경 변수를 수정하거나 제거해 주세요.")
        return info

    def valid_probe(executable, info):
        if not info:
            return False
        reported = info.get("python")
        return not reported or Path(reported).resolve() == Path(executable).resolve()

    if target.exists():
        info = probe_python(target)
        if valid_probe(target, info) and (not gpu or info["device"] == "cuda"):
            return info
    # The full installer prepares <project>/.venv. Local workers reuse that
    # validated environment instead of downloading another CUDA wheel.
    project = Path(__file__).resolve().parents[2]
    project_python = runtime_python(project)
    if (reuse_current and folder.name == "local-worker" and project_python != target and project_python.exists()
            and (project / "webclone" / "setup_env.py").is_file()):
        info = probe_python(project_python)
        if valid_probe(project_python, info) and (not gpu or info["device"] == "cuda"):
            return info
    if not gpu and reuse_current:
        info = probe_python(sys.executable)
        if valid_probe(sys.executable, info):
            return info
    say(f"{'GPU' if gpu else 'CPU'} 학습 환경을 준비하는 중: {target}")
    say("최초 설치 시 대용량 학습 패키지의 압축을 해제하므로 다운로드 완료 후 약 3분 정도 소요될 수 있습니다. 창을 닫지 말고 기다려 주세요.")
    mirror = "https://mirrors.aliyun.com/pypi/simple"

    def install(args):
        result = subprocess.run(args, stdin=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise RuntimeError(f"학습 환경 설치에 실패했습니다(종료 코드 {result.returncode}). 위 설치 로그를 확인한 뒤 다시 시도해 주세요.")

    if not target.exists():
        say("독립 Python 환경을 생성하는 중…")
        install([sys.executable, "-m", "venv", str(folder / ".venv")])
    say("기본 의존성을 설치하는 중입니다. 다운로드 완료 후 일시적으로 진행 속도가 표시되지 않을 수 있습니다…")
    install([str(target), "-m", "pip", "install", "--upgrade", "pip", "--index-url", mirror])
    install([str(target), "-m", "pip", "install", "numpy>=1.26", "--index-url", mirror])
    if gpu:
        install([str(target), "-m", "pip", "install", "warp-lang>=1.20.0", "--index-url", mirror])
    # Use the official PyTorch wheel index for both CUDA and CPU builds.
    # pip selects a wheel compatible with this interpreter and resolves the
    # wheel's dependencies from the same official index.
    flavor = "cu128" if gpu else "cpu"
    torch_index = TORCH_INDEXES[flavor]
    say(f"PyTorch 공식 저장소에서 {'CUDA 12.8' if gpu else 'CPU'} 버전 Torch를 설치하는 중: {torch_index}")
    say("Torch를 다운로드하고 설치하는 중입니다. 다운로드 진행률은 pip에 표시됩니다…")
    install([str(target), "-m", "pip", "install", "--upgrade", "--force-reinstall",
             TORCH_PACKAGE, "--index-url", torch_index])
    say("Torch 설치가 완료되었습니다. CUDA/CPU 실제 동작 검증을 실행하는 중…")
    info = probe_python(target)
    if not info or (gpu and (info["device"] != "cuda" or not info.get("cuda_ok", True))):
        detail = ""
        if info:
            detail = (f"torch.cuda.is_available={info.get('cuda_available')}, "
                      f"Torch CUDA={info.get('cuda_version') or '없음'}, "
                      f"GPU={info.get('gpu') or '인식 안 됨'}"
                      + (f", 초기화 오류={info['cuda_error']}" if info.get('cuda_error') else "")
                      + (f", 테스트 오류={info['test_error']}" if info.get('test_error') else ""))
        raise RuntimeError("학습 환경 설치 후 장치 검증을 통과하지 못했습니다"
                           + (f"({detail})" if detail else "")
                           + ". 작업 수신을 일시 중지합니다. python-setup.log를 확인해 주세요.")
    return info


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def write_dashboard_state(folder, trainings, port):
    """Publish a complete dashboard snapshot without exposing partial JSON."""
    state = folder / "worker_dashboard_state.json"
    temporary = state.with_suffix(".json.tmp")
    payload = json.dumps(load_dashboard_snapshot(folder, trainings, port), ensure_ascii=False)
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(state)


def load_dashboard_snapshot(folder, trainings, port):
    # Keep dashboard imports out of the worker's hot loop after startup.
    import worker_dashboard
    return worker_dashboard.snapshot(folder, trainings, port)


def start_dashboard_process(script, folder, port, hub):
    args = [sys.executable, str(script), "--serve", hub, str(folder), str(port), str(os.getpid())]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(args, cwd=folder, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags)


def dashboard_started(process, wait=3):
    """A page that cannot bind its port exits at once; its output is discarded."""
    try:
        process.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        return True
    return False


def load_dashboard(hub, folder):
    """Load the optional companion module, fetching it for older join scripts."""
    try:
        return importlib.import_module("worker_dashboard")
    except ModuleNotFoundError as error:
        if error.name != "worker_dashboard":
            raise
    destination = folder / "worker_dashboard.py"
    try:
        request = urllib.request.Request(hub.rstrip("/") + "/worker_dashboard.py")
        with urllib.request.urlopen(request, timeout=15) as response:
            source = response.read()
        if not source.startswith(b'"""Small read-only dashboard'):
            raise OSError("hub returned an unexpected dashboard module")
        destination.write_bytes(source)
        importlib.invalidate_caches()
        return importlib.import_module("worker_dashboard")
    except (OSError, urllib.error.URLError, ImportError) as error:
        raise SystemExit(
            "학습 상태 페이지 모듈 다운로드에 실패했습니다. 먼저 작업 호스트에서 farm.py serve를 재시작한 뒤 worker를 다시 실행해 주세요."
            f"\n다운로드 주소: {hub.rstrip('/')}/worker_dashboard.py\n원인: {error}"
        ) from error


def missing():
    problems = []
    if not shutil.which("node"):
        problems.append("Node.js를 찾을 수 없습니다: nodejs.org에서 LTS 버전을 다운로드해 설치한 뒤 PowerShell을 다시 열어 주세요.")
    return problems


class Training:
    def __init__(self, manager, index):
        self.folder = manager.folder if index == 0 else manager.folder / f"slot-{index + 1}"
        self.pack = self.folder / "pack"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.call, self.python = manager.call, manager.python
        self.process = self.job = self.log = self.finished = None
        self.stop_requested_at = None
        self.sent = {}

    def installed(self):
        version = self.pack / "VERSION"
        return version.read_text() if version.exists() else ""

    def install(self, version):
        say("학습 패키지 다운로드 중…")
        archive = zipfile.ZipFile(io.BytesIO(self.call("/package")))
        self.pack.mkdir(exist_ok=True)
        for name in archive.namelist():
            if name == Path(name).name:
                target_file = self.pack / name
            elif re.fullmatch(r"warp_env/[A-Za-z0-9_]+\.py", name):
                (self.pack / "warp_env").mkdir(exist_ok=True)
                target_file = self.pack / name
            else:
                raise SystemExit("학습 패키지에 허용되지 않은 경로가 포함되어 있어 거부되었습니다.")
            target_file.write_bytes(archive.read(name))
        (self.pack / "VERSION").write_text(version)

    def start(self, job, version):
        if version != self.installed():
            self.install(version)
        run = self.pack / "runs" / job["name"]
        if run.exists():
            archive = self.pack / "archive"
            archive.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
            destination = archive / f"{job['name']}-{stamp}"
            suffix = 2
            while destination.exists():
                destination = archive / f"{job['name']}-{stamp}-{suffix}"
                suffix += 1
            run.replace(destination)
        run.mkdir(parents=True, exist_ok=True)
        self.log = open(run / "log.txt", "ab")
        # A panel-managed worker has no console to inherit. Without CREATE_NO_WINDOW,
        # Windows allocates a blank console even though all output goes to the log.
        flags = (getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) |
                 getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) |
                 getattr(subprocess, "CREATE_NO_WINDOW", 0))
        raw_args = list(job["args"])
        if "--race" not in raw_args and "--sim-for" not in raw_args:
            # Strip farm auto-load / CPU 192-env overrides so Warp GPU runs at full RTX 5090 batch size.
            drop_value_flags = {"--workers", "--envs", "--rollout", "--minibatch", "--env-backend", "--graph-steps", "--warp-parity", "--eval-every"}
            cleaned = []
            i = 0
            while i < len(raw_args):
                tok = raw_args[i]
                if tok == "--auto-load":
                    i += 1
                    continue
                if tok in drop_value_flags:
                    i += 2
                    continue
                if any(tok.startswith(f + "=") for f in drop_value_flags):
                    i += 1
                    continue
                cleaned.append(tok)
                i += 1
            raw_args = [
                *cleaned,
                "--env-backend", "warp",
                "--workers", "1",
                "--envs", "32768",
                "--rollout", "256",
                "--minibatch", "2097152",
                "--graph-steps", "32",
                "--warp-parity", "fast",
                "--eval-every", "20",
            ]
        args = [str(self.python), "-u", "train.py", *raw_args, "--name", job["name"]]
        # A local worker can enforce a conservative CPU profile without changing
        # jobs intended for the larger farm machines, even if a job requests more.
        for option, variable in (("--workers", "KART_FARM_WORKERS"),
                                 ("--torch-threads", "KART_FARM_TORCH_THREADS")):
            limit = os.environ.get(variable)
            if not limit or not limit.isdigit() or int(limit) < 1:
                continue
            # Auto balancing owns worker count and keeps the batch at 192.
            # A legacy launcher cap must not silently shrink that batch.
            if option == "--workers" and "--auto-load" in args:
                continue
            if option in args:
                index = args.index(option)
                if index + 1 < len(args) and args[index + 1].isdigit():
                    args[index + 1] = str(min(int(args[index + 1]), int(limit)))
            else:
                args += [option, limit]
        if job.get("reserve_percent"):
            # Apply affinity before train.py imports Torch or launches any children.
            args = [str(self.python), "-u", str(Path(__file__).resolve()), "--train-reserved",
                    str(job["reserve_percent"]), *args[3:]]
        try:
            self.process = subprocess.Popen(args,
                                            cwd=self.pack, stdin=subprocess.DEVNULL,
                                            stdout=self.log, stderr=subprocess.STDOUT, creationflags=flags)
        except OSError:
            self.log.close()
            raise
        self.job, self.sent, self.stop_requested_at = job, {}, None
        say(f"학습 시작 {job['name']} ({self.python}): {' '.join(args[3:])}")

    def upload(self):
        run = self.pack / "runs" / self.job["name"]
        for name in UPLOADS:
            path = run / name
            if not path.exists():
                alt = run / "output" / name
                if alt.exists():
                    path = alt
                else:
                    continue
            stamp = (path.stat().st_mtime_ns, path.stat().st_size)
            if self.sent.get(name) != stamp:
                self.call(f"/upload?job={self.job['name']}&file={name}", raw=path.read_bytes())
                self.sent[name] = stamp
        for base_dir in (run, run / "output"):
            for folder, suffix in (("records", ".ksv"), ("records", ".json")):
                for path in sorted((base_dir / folder).glob(f"*{suffix}")):
                    if path.name.startswith("."):
                        continue
                    name = f"{folder}/{path.name}"
                    stamp = (path.stat().st_mtime_ns, path.stat().st_size)
                    if self.sent.get(name) != stamp:
                        self.call(f"/upload?job={self.job['name']}&file={name}", raw=path.read_bytes())
                        self.sent[name] = stamp

    def collect(self):
        if self.process and self.process.poll() is not None:
            self.log.close()
            self.finished = {"job": self.job["name"], "exit": self.process.returncode}
            if self.process.returncode != 0:
                # The panel only shows "오류"; ship the reason the trainer printed.
                log = self.pack / "runs" / self.job["name"] / "log.txt"
                try:
                    reason = failure_reason(log.read_text("utf-8", "replace"))
                    if reason:
                        self.finished["error"] = reason
                except OSError:
                    pass
            say(f"학습 {self.job['name']} 종료(종료 코드 {self.process.returncode})")
            self.process = None
        if self.finished or self.process:
            self.upload()

    def stop(self, force=False):
        if not self.process:
            return
        (self.pack / "runs" / self.job["name"] / "STOP").touch()
        if self.stop_requested_at is None:
            self.stop_requested_at = time.monotonic()
        if (force or time.monotonic() - self.stop_requested_at >= STOP_GRACE_SECONDS) and self.process.poll() is None:
            say(f"학습 {self.job['name']} 중지 시간 초과로 학습 프로세스 트리를 강제 종료합니다.")
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], timeout=10,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.process.kill()


class Worker:
    def __init__(self, hub, folder, tag=""):
        self.hub, self.folder = hub.rstrip("/"), folder
        folder.mkdir(parents=True, exist_ok=True)
        key_file = folder / "key.txt"
        if not key_file.exists():
            key_file.write_text(secrets.token_hex(16))
        name = (platform.node() or "worker") + (f"-{tag}" if tag else "")
        self.headers = {"X-Worker": name, "X-Key": key_file.read_text().strip()}
        self.python = choose_python(folder)
        self.python_setup = None
        self.python_wait = ""
        self.python_info = {}
        self.python_state = "unknown"
        self.python_request = 0
        self.trainings = []
        self.slots = 1
        self.dashboard = None
        self.dashboard_port = None
        self.resource_wait = ""
        self.shutdown_requested = False

    def call(self, path, body=None, raw=None):
        data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.hub + path, data, self.headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()

    def step(self, draining=False):
        for training in self.trainings:
            training.collect()
        reply = json.loads(self.call("/poll", {
            "jobs": [t.job["name"] for t in self.trainings if t.process],
            "finished": [t.finished for t in self.trainings if t.finished], "draining": draining,
            "available_memory_mb": available_memory_mb(),
            "load_reports": self.load_reports(),
            "python_wait": self.python_wait,
            "python_runtime": self.python_info,
            "python_state": self.python_state,
            "python_request": self.python_request,
        }))
        for training in self.trainings:
            training.finished = None  # retained until uploads AND poll succeeded
        self.slots = reply.get("slots", 1)
        self.resource_wait = reply.get("resource_wait", "")
        self.shutdown_requested = self.shutdown_requested or reply.get("shutdown", False)
        request = reply.get("prepare_python", 0)
        if (type(request) is int and request > self.python_request and not draining
                and not self.shutdown_requested and not any(t.process for t in self.trainings)):
            if self.python_setup is None:
                self.start_python_setup()
            self.python_request = request
        for training in self.trainings:
            if training.process and (draining or training.job["name"] in reply["stop"]):
                training.stop()
        for job in reply["jobs"]:
            training = next((t for t in self.trainings if not t.process and not t.finished), None)
            if training is None:
                training = Training(self, len(self.trainings))
                self.trainings.append(training)
            try:
                training.start(job, reply["package"])
            except OSError as error:
                training.job, training.sent = job, {}
                training.finished = {"job": job["name"], "exit": f"start failed: {error}"}
                say(f"학습 {job['name']} 시작 실패: {error}")
        for training in self.trainings:
            if training.process and training.job["name"] in reply.get("load_profiles", {}) and not draining:
                run = training.pack / "runs" / training.job["name"]
                target = run / "load-request.json"
                request = reply["load_profiles"][training.job["name"]]
                if not target.exists() or target.read_text("utf-8") != json.dumps(request):
                    write_text_best_effort(target, json.dumps(request))

    def start_python_setup(self):
        # Keep heartbeats, the panel and shutdown responsive while large wheels download.
        self.python_wait = "학습 환경을 준비하는 중입니다(최초 실행 시 CUDA Torch 다운로드가 필요할 수 있음). 자세한 내용은 python-setup.log를 확인하세요."
        self.python_state = "preparing"
        try:
            with (self.folder / "python-setup.log").open("ab") as output:
                self.python_setup = subprocess.Popen(
                    [sys.executable, "-u", "-X", "utf8", str(Path(__file__).resolve()),
                     "--setup-python", str(self.folder.resolve())],
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    **({"start_new_session": True} if os.name != "nt" else {}))
        except OSError as error:
            self.python_state = "failed"
            self.python_wait = f"학습 환경 준비 실패: {error}. 패널에서 설치 재시도를 클릭할 수 있습니다."
            say(self.python_wait)

    def check_python_setup(self):
        if self.python_setup is None or self.python_setup.poll() is None:
            return
        code = self.python_setup.returncode
        self.python_setup = None
        try:
            result = json.loads((self.folder / "python-runtime.json").read_text("utf-8"))
            if code != 0 or "error" in result:
                raise ValueError(result.get("error", f"종료 코드 {code}"))
            self.python = Path(result["python"])
            self.python_info = result
            self.python_wait = ""
            self.python_state = "ready"
            say(f"학습 환경 준비 완료: {self.python}; Torch {result['torch']}; device={result['device']} {result['gpu']}")
        except (OSError, ValueError, KeyError) as error:
            self.python_state = "failed"
            self.python_wait = f"학습 환경 준비에 실패하여 작업 수신을 일시 중지합니다: {error}. python-setup.log를 확인해 문제를 해결한 뒤 패널에서 설치를 다시 시도해 주세요."
            say(self.python_wait)

    def stop_python_setup(self):
        if self.python_setup is None or self.python_setup.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(self.python_setup.pid), "/T", "/F"],
                           timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            import signal
            try:
                os.killpg(self.python_setup.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.python_setup.wait(timeout=15)
        self.python_setup = None

    def load_reports(self):
        reports = {}
        for training in self.trainings:
            if training.process:
                try:
                    value = json.loads((training.pack / "runs" / training.job["name"] / "load-status.json").read_text("utf-8"))
                    if isinstance(value, dict):
                        value["age"] = time.time() - value.get("sample", 0)
                        reports[training.job["name"]] = value
                except (OSError, ValueError):
                    pass
        return reports

    def shutdown(self):
        say("학습 결과를 저장하고 전송한 뒤 종료합니다…")
        deadline = time.monotonic() + STOP_GRACE_SECONDS
        for training in self.trainings:
            training.stop()
        while any(t.process or t.finished for t in self.trainings):
            for training in self.trainings:
                training.stop(force=time.monotonic() >= deadline)
            try:
                self.step(draining=True)
            except OSError as error:
                say(f"종료 중 일시적으로 결과를 전송할 수 없습니다: {error}")
                # Keep pending results until uploads and the final poll both succeed.
            time.sleep(1)

    def run(self):
        self.start_python_setup()
        dashboard_module = load_dashboard(self.hub, self.folder)
        dashboard_port = int(os.environ.get("KART_WORKER_DASHBOARD_PORT") or dashboard_module.DEFAULT_PORT)
        try:
            self.dashboard_port = dashboard_port
            write_dashboard_state(self.folder, self.trainings, dashboard_port)
            self.dashboard = start_dashboard_process(Path(dashboard_module.__file__), self.folder,
                                                      dashboard_port, self.hub)
            if dashboard_started(self.dashboard):
                say(f"학습 상태 페이지 시작됨: http://0.0.0.0:{dashboard_port}/ (동일 네트워크에서 이 PC의 IP로 접속 가능)")
            else:
                say(f"학습 상태 페이지를 시작할 수 없습니다: 포트 {dashboard_port}이(가) 이미 사용 중입니다(이전 상태 페이지가 종료되지 않았을 가능성이 높습니다). "
                    "학습에는 영향이 없으며, 명령줄에 worker_dashboard가 포함된 python 프로세스를 종료한 뒤 worker를 다시 실행하면 됩니다.")
        except OSError as error:
            say(f"학습 상태 페이지가 포트 {dashboard_port}에서 수신 대기할 수 없습니다: {error}")
        info = {"cpus": os.cpu_count(), "memory_mb": physical_memory_mb(),
                "system": platform.system(), "python": platform.python_version(),
                "worker_version": WORKER_VERSION}
        say(f"로컬 워커 식별자: {self.headers['X-Worker']}; PC당 학습 창은 하나만 유지하면 됩니다.")
        approved, told = False, ""
        last_hello = 0

        def tell(text):
            nonlocal told
            if text != told:
                say(text)
                told = text

        while True:
            try:
                self.check_python_setup()
                if not approved or time.monotonic() - last_hello >= 60:
                    hello = json.loads(self.call("/hello", info))
                    last_hello = time.monotonic()
                    if hello.get("protocol", 1) < 4:
                        tell("연결되었습니다. 호스트가 스케줄러를 업데이트할 때까지 이 창을 그대로 유지해 주세요.")
                        time.sleep(5)
                        continue
                    approved = hello["approved"]
                    tell("호스트에 연결되었습니다. 작업을 대기 중입니다." if approved else f"호스트에 연결되었습니다. 승인 대기 중(호스트명: {self.headers['X-Worker']})…")
                if approved:
                    self.step()
                    if self.shutdown_requested:
                        self.shutdown()
                        return
                    running = sum(t.process is not None for t in self.trainings)
                    text = f"학습 중: {running}/{self.slots}개 작업." if running else f"호스트에 연결되었습니다. 작업 대기 중(최대 동시 {self.slots}개)."
                    tell(self.python_wait or text + (f" {self.resource_wait}" if self.resource_wait else ""))
            except urllib.error.HTTPError as error:
                approved = approved and error.code != 403
                tell(f"호스트가 요청을 거부했습니다({error.code}). 잠시 후 다시 시도합니다…")
            except OSError as error:
                tell(f"호스트에 연결할 수 없습니다. 잠시 후 다시 시도합니다…({error})")
            if self.dashboard_port is not None:
                try:
                    write_dashboard_state(self.folder, self.trainings, self.dashboard_port)
                except OSError as error:
                    say(f"학습 상태 페이지 스냅샷 저장 실패: {error}")
            time.sleep(5)

    def stop_dashboard(self):
        if not self.dashboard or self.dashboard.poll() is not None:
            return
        self.dashboard.terminate()
        try:
            self.dashboard.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.dashboard.kill()
            self.dashboard.wait(timeout=5)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--setup-python":
        folder = Path(sys.argv[2]).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        try:
            result = prepare_python(folder)
        except Exception as error:
            result = {"error": str(error)}
        temporary = folder / "python-runtime.json.tmp"
        temporary.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
        temporary.replace(folder / "python-runtime.json")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        raise SystemExit(1 if "error" in result else 0)
    if len(sys.argv) > 2 and sys.argv[1] == "--train-reserved":
        percent = int(sys.argv[2])
        if not 10 <= percent <= 20:
            raise SystemExit("invalid training reserve percentage")
        apply_training_affinity(percent)
        sys.argv = ["train.py", *sys.argv[3:]]
        sys.path.insert(0, str(Path.cwd()))
        runpy.run_path("train.py", run_name="__main__")
        return
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(errors="replace")
    problems = missing()
    if problems:
        raise SystemExit("다음 준비 사항을 먼저 완료한 뒤 방금 명령어를 다시 실행해 주세요:\n  " + "\n  ".join(problems))
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
    with instance_lock(sys.argv[1]):
        worker = Worker(sys.argv[1], folder, sys.argv[3] if len(sys.argv) > 3 else "")
        try:
            worker.run()
        except KeyboardInterrupt:
            worker.shutdown()
        finally:
            worker.stop_python_setup()
            worker.stop_dashboard()


if __name__ == "__main__":
    main()
