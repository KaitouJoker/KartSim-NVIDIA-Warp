"""Train on other computers in the LAN.

This computer runs the hub. Every training computer runs worker.py, which asks the hub for work,
trains with a packed copy of rl/train.py, and sends logs and models back. Training computers only
make outgoing connections; the hub never runs anything a worker sends.

  python farm.py serve                      start the hub (keep it running)
  python farm.py pack [MAP ...]             refresh the training package from the current sources
  python farm.py workers                    who has connected
  python farm.py approve NAME               let that computer take work
  python farm.py forget NAME                drop a computer (it has to be approved again)
  python farm.py retire NAME                disable an idle old entry, keeping its history
  python farm.py profile NAME WORKERS ENVS THREADS
                                            save this computer's training defaults
                                            optionally append INFERENCE_THREADS
  python farm.py slots NAME COUNT           concurrent trainings in one window (1-4)
  python farm.py submit WORKER JOB -- <train.py arguments>
  python farm.py status                     one line per job
  python farm.py log JOB                    the timed races of a job
  python farm.py stop JOB
  python farm.py keep JOB                   put that job's best model into the package as JOB.pt;
                                            a later job continues from it with: --init JOB.pt

On a training computer (PowerShell):  irm http://<this computer>:8865/join | iex
One PowerShell per computer manages its independent trainings; hardware selects default slots.
On a macOS / Linux training computer (terminal):  curl -fsSL http://<this computer>:8865/join.sh | sh
Results arrive in farm/state/runs/<JOB>/ (log.txt, progress.csv, best.pt, last.pt, eval.pt).
"""
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
import urllib.request
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import load_balance

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE.parent / "rl") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "rl"))
import config
import model_store

PACK = config.FARM_PACK
STATE = config.FARM_STATE
RUNS = config.FARM_RUNS
PORT = config.FARM_PORT
MAX_NAME_LEN = 128
NAME = re.compile(rf"^[A-Za-z0-9_.-]{{1,{MAX_NAME_LEN}}}$")
UPLOADS = {
    "log.txt", "progress.csv", "live-progress.json", "config.json", "cohort_spec.json", "metrics.jsonl", "manifest.json",
    "best.pt", "last.pt", "eval.pt", "farthest.pt", "best_lora.pt", "last_lora.pt",
    "best.ksv", "best_fingering.json",
}
RECORD_UPLOAD = re.compile(r"^records/[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:ksv|json)$")
MAX_UPLOAD = 64 << 20
STORED_SUFFIXES = (".pt", ".pth", ".ckpt", ".zip", ".gz", ".png", ".jpg", ".jpeg", ".webp", ".vizbin", ".ksv")
ACTIVE = ("queued", "running", "stopping")
_DEP_FAIL_LABELS = {"failed": "실패", "stopped": "중지", "killed": "강제 종료"}


def _replace_init_arg(args, init_name):
    """Remove any existing --init option(s) and append --init <init_name>."""
    result = []
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--init":
            idx += 2
        elif isinstance(arg, str) and arg.startswith("--init="):
            idx += 1
        else:
            result.append(arg)
            idx += 1
    result.extend(("--init", init_name))
    return result
LOOPBACK = ("127.0.0.1", "::1")
# Temporary single-computer mode. Set KART_FARM_LOCAL_ONLY=0 only when the
# distributed worker path is intentionally being brought back.
LOCAL_ONLY = os.environ.get("KART_FARM_LOCAL_ONLY", "1").lower() not in ("0", "false", "no")


def is_local_worker(name, record):
    """Whether this record belongs to the panel host's own worker."""
    return name == socket.gethostname() and bool(
        record.get("local_worker") or record.get("address") in LOOPBACK)


def listen_host():
    return "127.0.0.1" if LOCAL_ONLY else "0.0.0.0"


def resource_info(record):
    """Normalize reported hardware equally for local and remote workers."""
    info = dict(record.get("info", {}))
    for key in ("cpus", "memory_mb"):
        value = info.get(key)
        value = value if type(value) is int and value > 0 else (4 if key == "cpus" else 0)
        info[key] = value
    return info


_TRAIN_HASH = {}


def train_hash():
    """Hash of the packed trainer, cached by mtime and size."""
    path = PACK / "train.py"
    try:
        stat = path.stat()
    except OSError:
        return ""
    key = [stat.st_mtime_ns, stat.st_size]
    if _TRAIN_HASH.get("key") != key:
        _TRAIN_HASH.update(key=key, value=hashlib.sha256(path.read_bytes()).hexdigest()[:16])
    return _TRAIN_HASH["value"]


def load_fingerprint(record):
    """Calibration stays valid while hardware, runtime, worker and trainer are unchanged."""
    runtime = record.get("python_runtime") or {}
    info = resource_info(record)
    return "|".join(str(value) for value in (
        runtime.get("torch", ""), runtime.get("device", ""), runtime.get("gpu", ""),
        info["cpus"], info["memory_mb"], info.get("worker_version", 0), train_hash()))


def automatic_parallel_settings(info, slots=None):
    """Use the same CPU/RAM budget for every computer, divided between its tasks."""
    cpus = info.get("cpus")
    cpus = cpus if type(cpus) is int and cpus > 0 else 4
    memory_mb = info.get("memory_mb")
    memory_mb = memory_mb if type(memory_mb) is int and memory_mb > 0 else 0
    if slots is None:
        slots = max(1, min(4, cpus // 4, memory_mb // 6000))
    else:
        slots = max(1, slots)
    budget = max(1, min(12, cpus * 3 // 4 // slots))
    workers = max(n for n in (1, 2, 3, 4, 6, 8, 12) if n <= budget)
    return slots, {"workers": workers, "envs": max(1, 192 // workers),
                   "torch_threads": 2, "inference_threads": 2}


def capacity(record):
    """Old workers keep their single-job protocol until they reconnect with v3+."""
    if record.get("info", {}).get("worker_version", 0) < 3:
        return 1
    return record.get("slots", automatic_parallel_settings(resource_info(record))[0])


GPU_PROFILE_FILE = STATE / "gpu-profile.json"


def _extract_job_arch(job_args):
    """Extract `--arch` value from job CLI args (defaults to `mlp_82`)."""
    if not isinstance(job_args, (list, tuple)):
        return "mlp_82"
    for idx, tok in enumerate(job_args):
        if tok == "--arch" and idx + 1 < len(job_args):
            val = str(job_args[idx + 1] or "").strip()
            return val or "mlp_82"
        if isinstance(tok, str) and tok.startswith("--arch="):
            val = tok.split("=", 1)[1].strip()
            return val or "mlp_82"
    return "mlp_82"


def load_gpu_profile(record, precision="fp32", arch=None):
    """Load per-GPU (and optional per-architecture) benchmarked Warp profile from state/gpu-profile.json."""
    runtime = record.get("python_runtime") or {}
    if runtime.get("device") != "cuda":
        return None
    gpu_name = str(runtime.get("gpu") or "").strip()
    if not GPU_PROFILE_FILE.is_file():
        return None
    try:
        raw = json.loads(GPU_PROFILE_FILE.read_text("utf-8"))
        profiles = raw.get("profiles") if isinstance(raw, dict) else None
        if not isinstance(profiles, dict) or not profiles:
            return None
        entry = None
        if gpu_name:
            entry = profiles.get(gpu_name)
            if entry is None:
                norm = " ".join(gpu_name.split()).lower()
                for key, val in profiles.items():
                    if " ".join(str(key).split()).lower() == norm:
                        entry = val
                        break
        if entry is None and len(profiles) == 1 and not gpu_name:
            entry = next(iter(profiles.values()))
        if not isinstance(entry, dict):
            return None
        arch_key = str(arch or "").strip()
        if arch_key and isinstance(entry.get("archs"), dict):
            arch_entry = entry["archs"].get(arch_key)
            if isinstance(arch_entry, dict):
                entry = arch_entry
        if precision == "bf16" and isinstance(entry.get("bf16"), dict):
            sub = entry["bf16"]
            if int(sub.get("envs") or 0) > 0 and int(sub.get("minibatch") or 0) > 0:
                entry = sub
        envs = int(entry.get("envs") or 0)
        rollout = int(entry.get("rollout") or 0)
        minibatch = int(entry.get("minibatch") or 0)
        graph_steps = int(entry.get("graph_steps") if entry.get("graph_steps") is not None else -1)
        if envs <= 0 or rollout <= 0 or minibatch <= 0 or graph_steps < 0:
            return None
        return {
            "env_backend": "warp",
            "workers": int(entry.get("workers") or 1),
            "envs": envs,
            "rollout": rollout,
            "minibatch": minibatch,
            "graph_steps": graph_steps,
            "torch_threads": 2,
            "inference_threads": 2,
        }
    except (OSError, ValueError, TypeError):
        return None


def _extract_profile_meta(entry, parent_total_vram=0):
    if not isinstance(entry, dict):
        return None
    envs = int(entry.get("envs") or 0)
    rollout = int(entry.get("rollout") or 0)
    minibatch = int(entry.get("minibatch") or 0)
    graph_steps = int(entry.get("graph_steps") if entry.get("graph_steps") is not None else -1)
    if envs <= 0 or rollout <= 0 or minibatch <= 0 or graph_steps < 0:
        return None
    total_vram = int(entry.get("totalVramMib") or parent_total_vram or 0)
    peak_vram = int(entry.get("peakVramMib") or 0)
    peak_pct = float(entry.get("peakVramPct") or 0.0)
    if total_vram > 0 and peak_vram > 0 and peak_pct <= 0.0:
        peak_pct = round(100.0 * peak_vram / total_vram, 1)
    return {
        "envs": envs,
        "rollout": rollout,
        "minibatch": minibatch,
        "graph_steps": graph_steps,
        "steadyFps": float(entry.get("steadyFps") or 0.0),
        "totalVramMib": total_vram,
        "peakVramMib": peak_vram,
        "peakVramPct": peak_pct,
    }


def _read_oom_limits():
    """Return {precision: [(envs, minibatch), ...]} of benchmark trials that hit OOM."""
    oom = {"fp32": [], "bf16": []}
    for fname, prec in (("gpu-benchmark-report.json", "fp32"), ("gpu-matrix-report.json", "fp32"), ("bf16-scale-report.json", "bf16")):
        path = STATE / fname
        if not path.is_file():
            continue
        try:
            rep = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        rows = rep.get("failed") if isinstance(rep.get("failed"), list) else rep.get("results")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if row.get("oom") or str(row.get("status", "")).lower() == "oom":
                e = int(row.get("envs") or 0)
                m = int(row.get("minibatch") or 0)
                if e > 0 and m > 0:
                    row_prec = "bf16" if (row.get("bf16") or str(row.get("precision", "")).lower() == "bf16") else prec
                    oom[row_prec].append([e, m])
    return oom


def read_gpu_profiles(record=None):
    """Return both FP32 and BF16 GPU profiles (with VRAM metadata & OOM limits) for UI display."""
    rec = record if isinstance(record, dict) else {}
    fp32 = None
    bf16 = None
    archs_out = {}
    gpu_name = str((rec.get("python_runtime") or {}).get("gpu") or "").strip()
    if GPU_PROFILE_FILE.is_file():
        try:
            raw = json.loads(GPU_PROFILE_FILE.read_text("utf-8"))
            profiles = raw.get("profiles") if isinstance(raw, dict) else None
            if not gpu_name and isinstance(raw, dict):
                gpu_name = str(raw.get("activeGpu") or "").strip()
            if isinstance(profiles, dict):
                entry = profiles.get(gpu_name) if gpu_name else None
                if not isinstance(entry, dict) and isinstance(raw.get("activeGpu"), str):
                    entry = profiles.get(raw["activeGpu"])
                if not isinstance(entry, dict) and len(profiles) == 1:
                    entry = next(iter(profiles.values()))
                if isinstance(entry, dict):
                    parent_total = int(entry.get("totalVramMib") or 0)
                    fp32 = _extract_profile_meta(entry, parent_total)
                    if isinstance(entry.get("bf16"), dict):
                        bf16 = _extract_profile_meta(entry["bf16"], parent_total)
                    archs_raw = entry.get("archs")
                    if isinstance(archs_raw, dict):
                        for arch_id, a_entry in archs_raw.items():
                            if not isinstance(a_entry, dict):
                                continue
                            a_fp32 = _extract_profile_meta(a_entry, parent_total)
                            a_bf16 = _extract_profile_meta(a_entry.get("bf16"), parent_total) if isinstance(a_entry.get("bf16"), dict) else None
                            if a_fp32 or a_bf16:
                                archs_out[str(arch_id)] = {
                                    "fp32": a_fp32,
                                    "bf16": a_bf16,
                                    "maxVramEnvs": int(a_entry.get("maxVramEnvs") or 0),
                                    "maxVramMinibatch": int(a_entry.get("maxVramMinibatch") or 0),
                                    "calibratedMaxEnvs": int(a_entry.get("calibratedMaxEnvs") or 0),
                                }
        except (OSError, ValueError, TypeError):
            pass
    return {"gpu": gpu_name, "fp32": fp32, "bf16": bf16, "archs": archs_out, "oom": _read_oom_limits()}


def recommended_eval_every(record=None, arch="mlp_82", bf16=False, target_seconds=240.0, min_rounds=4, max_rounds=20):
    """Compute eval-every rounds targeting ~4 minutes per eval based on GPU benchmark steadyFps."""
    arch_key = str(arch or "mlp_82").strip() or "mlp_82"
    gp = read_gpu_profiles(record)
    archs_map = gp.get("archs") if isinstance(gp.get("archs"), dict) else {}
    prec_key = "bf16" if bf16 else "fp32"
    alt_key = "fp32" if bf16 else "bf16"
    prof = None
    if arch_key in archs_map and isinstance(archs_map[arch_key], dict):
        prof = archs_map[arch_key].get(prec_key) or archs_map[arch_key].get(alt_key)
    elif arch_key == "mlp_82":
        prof = gp.get(prec_key) or gp.get(alt_key)
    if isinstance(prof, dict):
        envs = int(prof.get("envs") or 0)
        rollout = int(prof.get("rollout") or 0)
        fps = float(prof.get("steadyFps") or 0.0)
        if envs > 0 and rollout > 0 and fps > 0.0:
            round_s = (envs * rollout) / fps
            if round_s > 0.0:
                rounds = int(round(float(target_seconds) / round_s))
                return max(int(min_rounds), min(int(max_rounds), rounds))
    if arch_key == "mlp_82":
        return int(max_rounds)
    if arch_key == "mlp_82_wide":
        return 12
    if arch_key.startswith("resmlp_"):
        return 8
    if arch_key.startswith("pro_137"):
        return 6
    if arch_key.startswith("foundation_"):
        return 5
    return 10


def training_profile(record):
    gpu_prof = load_gpu_profile(record)
    if gpu_prof is not None:
        return gpu_prof
    if record.get("info", {}).get("worker_version", 0) >= 6:
        return automatic_parallel_settings(resource_info(record), record.get("active_tasks", 1))[1]
    if "profile" in record:
        return record["profile"]
    if record.get("info", {}).get("worker_version", 0) >= 3:
        return automatic_parallel_settings(resource_info(record), capacity(record))[1]
    return {}


def learner_threads(record, tasks):
    """GPU learners need few CPU threads. CPU-only PPO updates were measured on
    the 32-thread E5 at 12.4k fps with 16 threads versus about 8-9k with 2."""
    if (record.get("python_runtime") or {}).get("device") != "cpu":
        return 2
    cpus = resource_info(record).get("cpus") or 4
    return max(2, min(16, cpus // 2 // max(1, tasks)))


def replace_profile(args, profile, preserve=()):
    """An explicit machine mode owns queued jobs' resource options at dispatch.

    Flags listed in `preserve` (e.g. `("minibatch",)`) keep an explicit job-supplied
    value instead of being overwritten by the GPU profile default.
    """
    preserve_flags = {"--" + key.replace("_", "-") for key in preserve}
    explicit_values = {}
    idx = 0
    while idx < len(args):
        tok = args[idx]
        name = tok.split("=", 1)[0]
        if name in preserve_flags:
            if "=" in tok:
                explicit_values[name] = tok.split("=", 1)[1]
                idx += 1
            elif idx + 1 < len(args):
                explicit_values[name] = args[idx + 1]
                idx += 2
            else:
                idx += 1
        else:
            idx += 1
    flags = {"--" + key.replace("_", "-") for key in profile}
    result, index = [], 0
    while index < len(args):
        arg = args[index]
        if arg.split("=", 1)[0] in flags:
            index += 1 if "=" in arg else 2
        else:
            result.append(arg)
            index += 1
    max_batch = None
    if "envs" in profile and "rollout" in profile:
        try:
            max_batch = int(profile["envs"]) * int(profile["rollout"])
        except (TypeError, ValueError):
            max_batch = None
    out = list(result)
    for key, value in profile.items():
        flag = "--" + key.replace("_", "-")
        if flag in explicit_values:
            raw_val = explicit_values[flag]
            if key == "minibatch" and max_batch and max_batch > 0:
                try:
                    clamped = max(4096, min(max_batch, int(raw_val)))
                    raw_val = str(clamped)
                except ValueError:
                    raw_val = str(value)
            out.extend((flag, raw_val))
        else:
            out.extend((flag, str(value)))
    return out

# HTTP charset handles UTF-8; a BOM survives `irm` and breaks `iex` on the first line.
JOIN = """$dir = Join-Path $env:USERPROFILE 'kart-farmDASH'
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $dir | Out-Null
function Fail($reason) {
  Write-Host "학습 PC 연결 실패: $reason"
  Write-Host 'Python 3.11과 Node.js 22 이상 LTS 버전을 직접 설치(PATH 추가 권장)한 뒤 PowerShell을 다시 열어 이 명령을 실행해 주세요.'
  Write-Host '문제를 확인하려면 호스트 패널에서 진단 패키지를 내보내거나, 호스트 프로젝트 폴더에서 python webclone/diagnostics.py를 실행해 주세요.'
  return
}
WORKERS_LINE
THREADS_LINE
try {
  $cache = Join-Path $dir '.cache'
  $pythonPathFile = Join-Path $cache 'python-path.txt'
  $nodePathFile = Join-Path $cache 'node-path.txt'
  $node = if (Test-Path $nodePathFile) { (Get-Content $nodePathFile -Raw -Encoding UTF8).Trim() } else { Join-Path $dir '.tools/node/node.exe' }
  $python = if (Test-Path $pythonPathFile) { (Get-Content $pythonPathFile -Raw -Encoding UTF8).Trim() } else { '' }
  $ready = (Test-Path (Join-Path $cache 'setup-ok')) -and (Test-Path $python) -and (Test-Path $node)
  if ($ready) {
    & $python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
    $ready = $LASTEXITCODE -eq 0
    $nodeVersion = & $node --version 2>$null
    $ready = $ready -and $LASTEXITCODE -eq 0 -and "$nodeVersion" -match '^v(\d+)\.' -and [int]$Matches[1] -ge 22
  }
  if (-not $ready) {
    $bootstrapDir = Join-Path $dir 'webclone'
    New-Item -ItemType Directory -Force $bootstrapDir | Out-Null
    Invoke-WebRequest 'http://HUB/bootstrap.ps1' -OutFile (Join-Path $bootstrapDir 'bootstrap.ps1') -UseBasicParsing
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $bootstrapDir 'bootstrap.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'Python 또는 Node.js 자동 설치에 실패했습니다.' }
    $python = if (Test-Path $pythonPathFile) { (Get-Content $pythonPathFile -Raw -Encoding UTF8).Trim() } else { '' }
    $node = if (Test-Path $nodePathFile) { (Get-Content $nodePathFile -Raw -Encoding UTF8).Trim() } else { $node }
    if (-not (Test-Path $python) -or -not (Test-Path $node)) { throw '설치 완료 후 Python 또는 Node.js를 찾을 수 없습니다.' }
    New-Item -ItemType Directory -Force $cache | Out-Null
    New-Item -ItemType File -Force (Join-Path $cache 'setup-ok') | Out-Null
  }
  $env:PATH = (Split-Path -Parent $node) + ";$env:PATH"
  Invoke-WebRequest 'http://HUB/worker.py' -OutFile (Join-Path $dir 'worker.py') -UseBasicParsing
  Invoke-WebRequest 'http://HUB/worker_dashboard.py' -OutFile (Join-Path $dir 'worker_dashboard.py') -UseBasicParsing
  & $python (Join-Path $dir 'worker.py') 'http://HUB' $dir TAG
} catch {
  Fail $_.Exception.Message
  return
}
"""
# The same for a macOS / Linux training computer:  curl -fsSL http://<this computer>:8865/join.sh | sh
JOIN_SH = """dir="$HOME/kart-farmDASH"
mkdir -p "$dir"
if ! command -v python3 >/dev/null 2>&1; then
  echo 'python3 not found. Install Python 3.11 from python.org, open a new terminal and run this line again.'
  exit 1
fi
WORKERS_LINE
THREADS_LINE
curl -fsSL 'http://HUB/worker.py' -o "$dir/worker.py" || exit 1
curl -fsSL 'http://HUB/worker_dashboard.py' -o "$dir/worker_dashboard.py" || exit 1
exec python3 "$dir/worker.py" 'http://HUB' "$dir" TAG
"""


def join_script(path, host, query):
    """Render a platform join script from validated query values."""
    tag = query.get("n", [""])[0]
    tag = tag if re.fullmatch(r"[0-9]", tag) else ""
    workers = query.get("workers", [""])[0]
    threads = query.get("threads", [""])[0]
    template, assign = (JOIN, "$env:{} = '{}'") if path == "/join" else (JOIN_SH, "export {}='{}'")
    workers_line = assign.format("KART_FARM_WORKERS", workers) if re.fullmatch(r"[1-9][0-9]?", workers) else ""
    threads_line = assign.format("KART_FARM_TORCH_THREADS", threads) if re.fullmatch(r"[1-9][0-9]?", threads) else ""
    return (template.replace("DASH", f"-{tag}" if tag else "")
            .replace("TAG", tag).replace("HUB", host)
            .replace("WORKERS_LINE", workers_line).replace("THREADS_LINE", threads_line))


class Hub:
    def __init__(self):
        STATE.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.pack_lock = threading.Lock()
        self.path = STATE / "hub.json"
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {"workers": {}, "jobs": {}}
        self.packed = (None, "", b"")
        self.stopping = False

    def wake_workers(self):
        try:
            STATE.mkdir(parents=True, exist_ok=True)
            (STATE / "WAKE").write_text(f"{time.time():.6f}\n", encoding="utf-8")
        except OSError:
            pass

    def save(self):
        # On Windows a reader (the panel, diagnostics, a backup tool) can hold
        # hub.json open for a few milliseconds. MoveFileEx then fails with
        # PermissionError even though our in-process lock serializes writers,
        # so retry briefly.
        payload = json.dumps(self.data, indent=1, ensure_ascii=False)
        tmp = self.path.with_name(f"hub.{os.getpid()}.{threading.get_ident()}.tmp")
        for attempt in range(50):
            try:
                tmp.write_text(payload, "utf-8")
                os.replace(tmp, self.path)
                return
            except PermissionError:
                if attempt == 49:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
                time.sleep(0.02)

    def _package_entries(self):
        entries = []
        if PACK.exists():
            for p in sorted(p for p in PACK.iterdir() if p.is_file()):
                entries.append((p.name, p))
            warp_dir = PACK / "warp_env"
            if warp_dir.is_dir():
                for p in sorted(p for p in warp_dir.iterdir() if p.is_file() and p.suffix == ".py"):
                    entries.append((f"warp_env/{p.name}", p))
        return entries

    @staticmethod
    def _package_stamp(entries):
        stamp = []
        for arc, p in entries:
            try:
                st = p.stat()
                vw_hash = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if (arc.endswith(".json") and "-vw-" in arc) else ""
            except OSError:
                continue
            stamp.append((arc, st.st_mtime_ns, st.st_size, vw_hash))
        return stamp

    @staticmethod
    def _stamp_version(stamp):
        if not stamp:
            return ""
        digest = hashlib.sha256()
        for arc, mtime_ns, size, vw_hash in stamp:
            digest.update(f"{arc}\0{mtime_ns}\0{size}\0{vw_hash}\n".encode())
        return digest.hexdigest()[:16]

    def _stage_dependency_checkpoint(self, job_name, ckpt, fname):
        """Atomically stage a parent checkpoint into PACK without exposing partial writes."""
        PACK.mkdir(parents=True, exist_ok=True)
        tmp = PACK.parent / f".stage-{job_name}-{uuid.uuid4().hex[:8]}.pt"
        try:
            shutil.copyfile(ckpt, tmp)
            with self.pack_lock:
                os.replace(tmp, PACK / fname)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise

    def package_version(self):
        """Lightweight version string of farm/pack from file stats only (safe under hub.lock)."""
        return self._stamp_version(self._package_stamp(self._package_entries()))

    def package(self):
        """(version, zip bytes) of farm/pack, rebuilt under pack_lock without holding hub.lock."""
        with self.pack_lock:
            entries = self._package_entries()
            stamp = self._package_stamp(entries)
            if stamp != self.packed[0]:
                present = {arc for arc, _, _, _ in stamp}
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w") as archive:
                    for arc, p in entries:
                        if arc not in present:
                            continue
                        try:
                            content = p.read_bytes()
                        except OSError:
                            continue
                        compress = zipfile.ZIP_STORED if arc.lower().endswith(STORED_SUFFIXES) else zipfile.ZIP_DEFLATED
                        archive.writestr(arc, content, compress_type=compress)
                self.packed = (stamp, self._stamp_version(stamp), buffer.getvalue())
            return self.packed[1], self.packed[2]

    def worker(self, name, key):
        """The approved worker record for these credentials, else None."""
        record = self.data["workers"].get(name or "")
        if not record or not record["approved"] or record.get("retired"):
            return None
        return record if hmac.compare_digest(record["key"], hashlib.sha256((key or "").encode()).hexdigest()) else None

    def hello(self, name, key, info, address):
        if not NAME.match(name or "") or not key:
            return 400, {"error": "bad name"}
        if LOCAL_ONLY and (address not in LOOPBACK or name != socket.gethostname()):
            return 403, {"error": "external training computers are disabled"}
        digest = hashlib.sha256(key.encode()).hexdigest()
        record = self.data["workers"].get(name)
        if LOCAL_ONLY and (record is None or not record.get("local_worker")):
            return 403, {"error": "only the local worker may connect"}
        if record is None:
            record = self.data["workers"][name] = {"key": digest, "approved": False, "joined": time.time()}
            print(f"new computer {name} ({address}) is waiting for approval", flush=True)
        elif not hmac.compare_digest(record["key"], digest):
            return 403, {"error": "this name is taken by another computer; ask the hub to forget it"}
        if record.get("retired"):
            return 403, {"error": "this entry is retired; connect using the computer's main entry"}
        record.update(info=info, address=address, seen=time.time())
        self.save()
        return 200, {"approved": record["approved"], "protocol": 4}

    def poll(self, name, body):
        record = self.data["workers"][name]
        record["seen"] = time.time()
        jobs = self.data["jobs"]
        multiple = isinstance(body.get("jobs"), list)
        finished = body.get("finished") or []
        if isinstance(finished, dict):
            finished = [finished]
        for result in finished:
            job = jobs.get(result.get("job"), {})
            if job.get("worker") == name and job["status"] in ("running", "stopping"):
                job.update(status="stopped" if job["status"] == "stopping" else "done" if result.get("exit") == 0 else "failed",
                           exit=result.get("exit"), ended=time.time())
                if result.get("error"):
                    job["error"] = str(result["error"])[:400]
                else:
                    job.pop("error", None)
        mine = {job_name: job for job_name, job in jobs.items() if job["worker"] == name and job["status"] in ACTIVE}
        running = set(body["jobs"]) if multiple else {body["job"]} if body.get("job") else set()
        for job_name, job in mine.items():
            if job["status"] != "queued" and job_name not in running:
                # The worker process changed while the job was active, so its
                # trainer was killed rather than failing on its own.
                job.update(status="killed", exit="worker restarted", ended=time.time(),
                           error="작업 프로세스가 강제 종료되었습니다 (로컬 워커 재시작). 저장된 모델로 학습을 이어갈 수 있습니다.")
        active = {n for n in running if n in mine and mine[n]["status"] in ("running", "stopping")}
        for job_name in active:
            mine[job_name]["report"] = time.time()
        stop = [n for n in active if mine[n]["status"] == "stopping"]
        count = capacity(record) if multiple else 1
        # Clear persisted wait messages from the former local-only reserve policy.
        record.pop("resource_wait", None)
        python_wait = body.get("python_wait")
        if isinstance(python_wait, str) and python_wait:
            record["resource_wait"] = python_wait[:2000]
        if body.get("python_state") in ("unknown", "preparing", "ready", "failed"):
            record["python_setup_state"] = body["python_state"]
        setup_request = record.get("python_setup_request", 0)
        ack = body.get("python_request", 0)
        ack = ack if type(ack) is int else 0
        record["python_setup_ack"] = min(setup_request, max(0, ack))
        python_pending = setup_request > record["python_setup_ack"]
        if python_pending:
            record["resource_wait"] = "환경 설치 요청을 수신했습니다. 현재 학습이 끝나면 준비합니다." if active else "학습 환경 설치 요청을 보냈습니다. 워커 응답을 기다리는 중입니다."
        runtime = body.get("python_runtime")
        if isinstance(runtime, dict) and runtime:
            record["python_runtime"] = {key: str(runtime.get(key, ""))[:500]
                                        for key in ("python", "torch", "device", "gpu")}
        now = time.time()

        def _cascade_failures():
            while True:
                flipped = False
                for dep_job_name, dep_job in jobs.items():
                    dep = dep_job.get("after")
                    if dep_job.get("status") != "queued" or not dep:
                        continue
                    parent = jobs.get(dep)
                    if parent is None:
                        state_text = "없음"
                    elif parent.get("status") in _DEP_FAIL_LABELS:
                        state_text = _DEP_FAIL_LABELS[parent["status"]]
                    else:
                        continue
                    dep_job["status"] = "failed"
                    dep_job["ended"] = now
                    dep_job["error"] = f"선행 작업 {dep} {state_text}"
                    flipped = True
                if not flipped:
                    break

        _cascade_failures()
        start_count = max(0, count - len(active))
        can_start = not (body.get("draining") or python_wait or python_pending or self.stopping)
        max_start = start_count if can_start else 0
        queued = sorted((job["submitted"], job_name) for job_name, job in mine.items() if job["status"] == "queued")
        starting = []
        for submitted, job_name in queued:
            if len(starting) >= max_start:
                break
            job = jobs[job_name]
            if job.get("status") != "queued":
                continue
            dep = job.get("after")
            if not dep:
                starting.append((submitted, job_name))
                continue
            parent = jobs.get(dep)
            if parent is None or parent.get("status") in _DEP_FAIL_LABELS:
                _cascade_failures()
                continue
            if parent.get("status") in ACTIVE:
                continue
            if parent.get("status") != "done":
                job["status"] = "failed"
                job["ended"] = now
                job["error"] = f"선행 작업 {dep} 상태 이상 ({parent.get('status')})"
                _cascade_failures()
                continue
            which = job.get("after_which") or "best"
            ckpt = model_store.weight_path(dep, f"{which}.pt", job=parent, runs_dir=RUNS)
            if ckpt is None or not Path(ckpt).is_file():
                job["status"] = "failed"
                job["ended"] = now
                job["error"] = f"선행 작업 {dep}의 {which}.pt 파일을 찾을 수 없습니다."
                _cascade_failures()
                continue
            fname = f"{dep}{'-last' if which == 'last' else ''}.pt"
            try:
                self._stage_dependency_checkpoint(job_name, ckpt, fname)
            except OSError as exc:
                job["status"] = "failed"
                job["ended"] = now
                job["error"] = f"선행 작업 {dep}의 {which}.pt 스테이징 실패: {exc}"
                _cascade_failures()
                continue
            job["args"] = _replace_init_arg(job.get("args", []), fname)
            job.pop("after_pending", None)
            job["after_resolved"] = True
            starting.append((submitted, job_name))
        gpu_prof = load_gpu_profile(record, precision="fp32")
        gpu_prof_bf16 = load_gpu_profile(record, precision="bf16")
        _arch_prof_cache = {}

        def _select_gpu_profile(job_args):
            prec = "bf16" if "--bf16" in job_args else "fp32"
            job_arch = _extract_job_arch(job_args)
            key = (prec, job_arch)
            if key not in _arch_prof_cache:
                prof = load_gpu_profile(record, precision=prec, arch=job_arch)
                if prof is None and prec == "bf16":
                    prof = load_gpu_profile(record, precision="fp32", arch=job_arch)
                _arch_prof_cache[key] = prof
            prof = _arch_prof_cache[key]
            if prof is not None:
                return prof
            if prec == "bf16" and gpu_prof_bf16 is not None:
                return gpu_prof_bf16
            return gpu_prof

        def _uses_gpu_profile(job_args):
            if _select_gpu_profile(job_args) is None:
                return False
            if "--race" in job_args or "--sim-for" in job_args:
                return False
            for idx, tok in enumerate(job_args):
                if tok == "--env-backend" and idx + 1 < len(job_args) and job_args[idx + 1] == "node":
                    return False
                if tok == "--env-backend=node":
                    return False
            return True

        managed = [n for n in sorted(active) if mine[n]["status"] != "stopping"
                   and "--auto-load" in mine[n]["args"]]
        managed += [n for _, n in starting if not _uses_gpu_profile(mine[n]["args"]) and load_balance.supported(mine[n]["args"])]
        profiles = {}
        if record.get("info", {}).get("worker_version", 0) >= 6:
            record["active_tasks"] = len(managed)
            reports = body.get("load_reports")
            reports = reports if isinstance(reports, dict) else {}
            info = resource_info(record)
            total_tasks = len(active) + len(starting)
            if managed and total_tasks > len(managed):
                # Fixed-topology or pre-upgrade jobs also consume machine CPU.
                info["cpus"] = max(1, info["cpus"] * len(managed) // total_tasks)
            if managed:
                record["load_balance"], request = load_balance.balance(
                    record.get("load_balance"), managed, info, reports,
                    time.time(), body.get("available_memory_mb"), load_fingerprint(record))
                if request:
                    profiles = {n: request for n in managed}
        assigned = []
        for _, job_name in starting:
            if _uses_gpu_profile(jobs[job_name]["args"]):
                cleaned_args = [a for a in jobs[job_name]["args"] if a != "--auto-load"]
                jobs[job_name]["args"] = replace_profile(cleaned_args, _select_gpu_profile(cleaned_args), preserve=("minibatch",))
            elif job_name in profiles:
                jobs[job_name]["args"] = replace_profile(jobs[job_name]["args"], {
                    "workers": profiles[job_name]["workers"], "envs": profiles[job_name]["envs"],
                    "torch_threads": learner_threads(record, len(managed)), "inference_threads": 2})
                if "--auto-load" not in jobs[job_name]["args"]:
                    jobs[job_name]["args"].append("--auto-load")
            elif record.get("info", {}).get("worker_version", 0) < 6 and record.get("mode") in ("full", "parallel"):
                jobs[job_name]["args"] = replace_profile(jobs[job_name]["args"], training_profile(record))
            jobs[job_name].update(status="running", started=time.time(), report=time.time())
            assigned.append({"name": job_name, "args": jobs[job_name]["args"], "reserve_percent": 0})
        extend_hours = {n: mine[n]["extended_hours"] for n in active
                        if mine[n]["status"] == "running" and mine[n].get("extended_hours") is not None}
        pack_version = self.package_version()
        reply = ({"package": pack_version, "jobs": assigned, "stop": stop, "slots": count,
                  "resource_wait": record.get("resource_wait", ""), "load_profiles": profiles,
                  "extend_hours": extend_hours}
                 if multiple else {"package": pack_version, "job": assigned[0] if assigned else None,
                                   "stop": bool(stop), "extend_hours": extend_hours})
        if self.stopping and name == socket.gethostname():
            reply["shutdown"] = True
        if python_pending and multiple:
            reply["prepare_python"] = setup_request
        self.save()
        return reply

    def admin(self, body):
        workers, jobs, command = self.data["workers"], self.data["jobs"], body.get("cmd")
        now = time.time()
        if command == "stop-services":
            local = socket.gethostname()
            remote = [j for j in jobs.values() if j["worker"] != local and j["status"] in ("running", "stopping")]
            if remote:
                return {"error": f"다른 PC에서 아직 {len(remote)}개 작업이 실행 중입니다. 종료된 뒤 백그라운드 서비스를 중지해 주세요."}
            record = workers.get(local, {})
            if now - record.get("seen", 0) < 120 and record.get("info", {}).get("worker_version", 0) < 5:
                return {"error": "로컬 워커를 재시작해 업데이트한 뒤 패널에서 안전하게 중지할 수 있습니다."}
            self.stopping = True
            for job in jobs.values():
                if job["worker"] == local and job["status"] == "running":
                    job["status"] = "stopping"
            self.save()
            return {"lines": ["로컬 워커를 중지하고 학습 결과를 저장·전송하는 중…"]}
        if command == "cancel-stop-services":
            self.stopping = False
            return {"lines": ["작업 허브가 복구되었습니다. 이미 중지된 작업은 자동으로 재실행되지 않습니다."]}
        if command == "shutdown":
            if not self.stopping or any(j["status"] in ("running", "stopping") for j in jobs.values()):
                return {"error": "아직 종료되지 않은 작업이 있어 작업 허브를 유지합니다."}
            self.save()
            return {"lines": ["작업 허브가 중지되었습니다."], "shutdown": True}
        if command == "local-worker":
            # /admin is loopback-only. Only the panel host's own identity may be enrolled automatically.
            name, key = body.get("name"), body.get("key")
            if name != socket.gethostname() or not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key):
                return {"error": "invalid local worker identity"}
            digest = hashlib.sha256(key.encode()).hexdigest()
            record = workers.get(name)
            if record and not hmac.compare_digest(record["key"], digest) and now - record.get("seen", 0) < 120:
                return {"error": "다른 인증 정보를 사용하는 로컬 워커가 이미 실행 중입니다. 기존 워커를 먼저 종료한 뒤 패널을 다시 열어 주세요."}
            if record is None:
                record = workers[name] = {"joined": now}
            record.update(key=digest, approved=True, retired=False, local_worker=True)
            self.save()
            return {"lines": [f"로컬 학습 PC 준비 완료: {name}"]}
        if command == "workers":
            return {"home": str(HERE),
                    "lines": [f"{name}: {'retired' if w.get('retired') else 'approved' if w['approved'] else 'WAITING FOR APPROVAL'}, {w.get('address')}, "
                              f"seen {now - w.get('seen', 0):.0f} s ago, {json.dumps(w.get('info', {}), ensure_ascii=False)}, "
                              f"automatic load balance, slots={capacity(w)} (configured {w.get('slots', 'auto')}), profile={json.dumps(training_profile(w))}"
                              for name, w in workers.items()] or ["no computer has connected yet"]}
        if command == "prepare-python":
            record = workers.get(body.get("name"))
            if not record or not record.get("approved") or record.get("retired"):
                return {"error": "먼저 이 학습 PC를 승인해 주세요."}
            if LOCAL_ONLY and not is_local_worker(body.get("name"), record):
                return {"error": "외부 학습 PC 기능이 비활성화되어 있어 로컬 워커만 준비할 수 있습니다."}
            if now - record.get("seen", 0) >= 120:
                return {"error": "학습 PC가 오프라인 상태여서 설치 요청을 보낼 수 없습니다."}
            if record.get("info", {}).get("worker_version", 0) < 7:
                return {"error": "구버전 워커는 패널 환경 설치를 지원하지 않습니다. 학습 종료 후 워커를 닫고 연결 명령을 다시 실행해 주세요."}
            if self.stopping:
                return {"error": "백그라운드 서비스가 중지 중이어서 학습 환경을 설치할 수 없습니다."}
            pending = record.get("python_setup_request", 0) > record.get("python_setup_ack", 0)
            if pending or record.get("python_setup_state") == "preparing":
                return {"lines": ["이 PC에 이미 환경 준비 요청이 접수되어 있습니다. 완료될 때까지 기다려 주세요."]}
            record["python_setup_request"] = record.get("python_setup_request", 0) + 1
            record["resource_wait"] = "학습 환경 설치 요청을 보냈습니다. 진행 중인 학습이 있으면 종료 후 시작합니다."
            self.save()
            return {"lines": [f"{body['name']}에 환경 설치/점검 요청을 보냈습니다. 현재 학습은 계속 진행되며 종료 후 자동으로 준비됩니다."]}
        if command in ("approve", "forget", "retire", "profile", "slots", "mode"):
            if body.get("name") not in workers:
                return {"error": f"unknown computer {body.get('name')}"}
            record = workers[body["name"]]
            if command == "approve":
                if LOCAL_ONLY and not is_local_worker(body["name"], record):
                    return {"error": "외부 학습 PC 기능이 비활성화되어 있어 로컬 워커만 승인할 수 있습니다."}
                record.update(approved=True, retired=False)
            elif command == "forget":
                del workers[body["name"]]
            elif command == "retire":
                if any(j["worker"] == body["name"] and j["status"] in ACTIVE for j in jobs.values()):
                    return {"error": "this computer still has active jobs; wait for them to finish first"}
                record.update(approved=False, retired=True)
            elif command == "mode":
                if body.get("mode") not in ("full", "parallel"):
                    return {"error": "mode must be full or parallel"}
                # Legacy CLI requests no longer create a single-task mode.
                record["mode"] = "parallel"
            elif command == "slots":
                if type(body.get("slots")) is not int or not 1 <= body["slots"] <= 4:
                    return {"error": "slots must be an integer from 1 to 4"}
                record["slots"] = body["slots"]
            else:
                profile = body.get("profile", {})
                if (not isinstance(profile, dict) or not {"workers", "envs", "torch_threads"} <= set(profile)
                        or set(profile) - {"workers", "envs", "torch_threads", "inference_threads"}
                        or any(type(v) is not int or not 1 <= v <= 256 for v in profile.values())):
                    return {"error": "profile needs workers, envs and torch_threads; optional inference_threads (integers from 1 to 256)"}
                record["profile"] = profile
            self.save()
            return {"lines": [f"{command}: {body['name']}"]}
        if command == "submit":
            if self.stopping:
                return {"error": "백그라운드 서비스가 중지 중이어서 새 작업을 배정할 수 없습니다."}
            worker, job = body.get("worker"), body.get("job")
            if worker not in workers or not workers[worker]["approved"] or workers[worker].get("retired"):
                return {"error": f"{worker} is not an approved computer"}
            if LOCAL_ONLY and not is_local_worker(worker, workers[worker]):
                return {"error": "외부 학습 PC 기능이 비활성화되어 있어 로컬 워커에만 작업을 배정할 수 있습니다."}
            if not NAME.match(job or "") or job in jobs:
                return {"error": f"job name {job} is invalid or already used"}
            raw_after = body.get("after")
            after = ""
            after_which = None
            if raw_after is not None and raw_after != "":
                if not isinstance(raw_after, str):
                    return {"error": "after must be a job name string"}
                after = raw_after.strip()
                if not after:
                    return {"error": "after must be a valid job name"}
                if after == job:
                    return {"error": f"job {job} cannot depend on itself"}
                if after not in jobs:
                    return {"error": f"dependency job {after} not found"}
                seen = {job}
                cursor = after
                while isinstance(cursor, str) and cursor:
                    if cursor in seen:
                        return {"error": f"dependency cycle detected involving {cursor}"}
                    seen.add(cursor)
                    parent_rec = jobs.get(cursor)
                    cursor = parent_rec.get("after") if isinstance(parent_rec, dict) else None
                parent = jobs[after]
                if parent.get("status") in _DEP_FAIL_LABELS:
                    return {"error": f"dependency {after} already {parent['status']}"}
                raw_which = body.get("after_which", "best")
                if raw_which is None:
                    raw_which = "best"
                if not isinstance(raw_which, str) or raw_which not in ("best", "last"):
                    return {"error": "after_which must be best or last"}
                after_which = raw_which
            elif body.get("after_which") not in (None, "", "best", "last"):
                return {"error": "after_which must be best or last"}
            args = [str(a) for a in body.get("args", [])]
            # Explicit job options (including benchmarks) override the machine defaults.
            for key, value in training_profile(workers[worker]).items():
                flag = "--" + key.replace("_", "-")
                if not any(arg == flag or arg.startswith(flag + "=") for arg in args):
                    args += [flag, str(value)]
            job_rec = {"worker": worker, "args": args, "status": "queued", "submitted": now}
            if after:
                job_rec["after"] = after
                job_rec["after_which"] = after_which
            jobs[job] = job_rec
            self.save()
            self.wake_workers()
            return {"lines": [f"queued {job} on {worker}"]}
        if command == "delete-job":
            name = body.get("job")
            if not isinstance(name, str) or not name or name not in jobs:
                return {"error": f"{name} 작업 기록을 찾을 수 없습니다."}
            if jobs[name].get("status") in ACTIVE:
                return {"error": f"{name} 작업이 아직 실행 중이거나 대기 중이어서 삭제할 수 없습니다."}
            removed = jobs.pop(name)
            self.save()
            return {"ok": True, "job": removed, "lines": [f"deleted {name}"]}
        if command == "restore-job":
            name = body.get("job")
            record = body.get("record")
            if not isinstance(name, str) or not name or not NAME.match(name):
                return {"error": f"유효하지 않은 작업명입니다: {name}"}
            if name in jobs:
                return {"error": f"{name} 작업이 이미 목록에 존재합니다."}
            if not isinstance(record, dict):
                return {"error": "복구할 작업 기록 데이터가 올바르지 않습니다."}
            restored = dict(record)
            if restored.get("status") in ACTIVE:
                restored["status"] = "stopped"
            jobs[name] = restored
            self.save()
            return {"ok": True, "job": restored, "lines": [f"restored {name}"]}
        if command == "stop":
            job = jobs.get(body.get("job"))
            if not job or job["status"] not in ACTIVE:
                return {"error": f"{body.get('job')} is not an active job"}
            job["status"] = "stopped" if job["status"] == "queued" else "stopping"
            self.save()
            self.wake_workers()
            return {"lines": [f"{body['job']}: {job['status']}"]}
        if command == "extend":
            job_name = body.get("job")
            job = jobs.get(job_name)
            if not job or job["status"] not in ("queued", "running"):
                return {"error": f"{job_name} is not an extendable active job"}
            try:
                delta = round(float(body.get("hours", 0)), 2)
            except (TypeError, ValueError):
                return {"error": "invalid hours value"}
            if delta <= 0 or delta > 1000:
                return {"error": "hours must be between 0.01 and 1000"}
            args = list(job.get("args", []))
            old_hours = 1.0
            replaced = False
            for idx in range(len(args)):
                if args[idx] == "--hours" and idx + 1 < len(args):
                    try:
                        old_hours = float(args[idx + 1])
                    except ValueError:
                        old_hours = 1.0
                    new_hours = round(old_hours + delta, 2)
                    args[idx + 1] = f"{new_hours:.2f}"
                    replaced = True
                    break
                if args[idx].startswith("--hours="):
                    try:
                        old_hours = float(args[idx].split("=", 1)[1])
                    except ValueError:
                        old_hours = 1.0
                    new_hours = round(old_hours + delta, 2)
                    args[idx] = f"--hours={new_hours:.2f}"
                    replaced = True
                    break
            if not replaced:
                new_hours = round(old_hours + delta, 2)
                args += ["--hours", f"{new_hours:.2f}"]
            job["args"] = args
            job["extended_hours"] = new_hours
            self.save()
            self.wake_workers()
            return {"ok": True, "job": job_name, "hours": new_hours, "added": delta,
                    "lines": [f"{job_name}: +{delta:.2f}시간 연장됨 (총 {new_hours:.2f}시간)"]}
        if command == "status":
            lines = []
            for name, job in jobs.items():
                log = model_store.output_path(name, "log.txt", job=job, runs_dir=RUNS)
                text = log.read_text("utf-8", "replace").splitlines() if log.exists() else []
                races = [line for line in text if line.startswith("RACE")]
                age = f"reported {now - job['report']:.0f} s ago" if job.get("report") and job["status"] in ACTIVE else f"exit={job.get('exit')}"
                lines.append(f"{name} on {job['worker']}: {job['status']}, {age}\n    {races[-1] if races else '(no timed race yet)'}"
                             f"\n    {text[-1][:150] if text else '(no log yet)'}")
            return {"lines": lines or ["no jobs"]}
        return {"error": f"unknown command {command}"}


class Handler(BaseHTTPRequestHandler):
    hub: Hub

    def log_message(self, *args):
        pass

    def reply(self, code, payload, kind="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            raise ValueError("too large")
        return self.rfile.read(length)

    def credentials(self):
        return self.headers.get("X-Worker"), self.headers.get("X-Key")

    def do_GET(self):
        url, hub = urlparse(self.path), self.hub
        if url.path in ("/join", "/join.sh"):
            if LOCAL_ONLY:
                return self.reply(404, {"error": "external training computers are disabled"})
            query = parse_qs(url.query)
            script = join_script(url.path, self.headers.get("Host", ""), query)
            data = script.encode("utf-8")
            return self.reply(200, data, "text/plain; charset=utf-8")
        if url.path == "/bootstrap.ps1":
            if LOCAL_ONLY:
                return self.reply(404, {"error": "external training computers are disabled"})
            return self.reply(200, (HERE.parent / "bootstrap.ps1").read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/worker.py":
            return self.reply(200, (HERE / "worker.py").read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/worker_dashboard.py":
            return self.reply(200, (HERE / "worker_dashboard.py").read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/diagnostics.py":
            return self.reply(200, (HERE.parent / "diagnostics.py").read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/package":
            with hub.lock:
                allowed = hub.worker(*self.credentials())
            if not allowed:
                return self.reply(403, {"error": "not approved"})
            data = hub.package()[1]
            return self.reply(200, data, "application/zip")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        url, hub = urlparse(self.path), self.hub
        try:
            raw = self.body()
        except ValueError:
            return self.reply(413, {"error": "too large"})
        name, key = self.credentials()
        if url.path == "/admin":
            if (self.client_address[0] not in ("127.0.0.1", "::1") or self.headers.get("Origin")
                    or "application/json" not in self.headers.get("Content-Type", "")):
                return self.reply(403, {"error": "only from the hub computer"})
            with hub.lock:
                result = hub.admin(json.loads(raw or b"{}"))
            self.reply(200, result)
            if result.get("shutdown"):
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if url.path == "/hello":
            with hub.lock:
                code, payload = hub.hello(name, key, json.loads(raw or b"{}"), self.client_address[0])
            return self.reply(code, payload)
        with hub.lock:
            if not hub.worker(name, key):
                return self.reply(403, {"error": "not approved"})
            if url.path == "/poll":
                return self.reply(200, hub.poll(name, json.loads(raw or b"{}")))
            if url.path == "/upload":
                query = parse_qs(url.query)
                job, file = query.get("job", [""])[0], query.get("file", [""])[0]
                if hub.data["jobs"].get(job, {}).get("worker") != name \
                        or (file not in UPLOADS and not RECORD_UPLOAD.fullmatch(file)):
                    return self.reply(403, {"error": "not your job or not an expected file"})
                model_store.store_upload(job, hub.data["jobs"].get(job), file, raw, runs_dir=RUNS)
                return self.reply(200, {"ok": True})
        self.reply(404, {"error": "not found"})


# Python modules the packed trainer imports next to train.py.
PACK_PYTHON = (
    "action_space.py",
    "race_options.py",
    "kart_build.py",
    "flying_pet.py",
    "frequency.py",
    "fingering.py",
    "fingering_sim.py",
    "critic_viz.py",
    "pro_model.py",
    "resmlp_model.py",
    "pro_gru_model.py",
    "foundation_model.py",
    "lora.py",
    "model_registry.py",
    "cohort_builder.py",
    "model_store.py",
    "train_unified.py",
    "farm_benchmark.py",
    "virtual_walls.py",
    "shortcut_start.py",
    "warp_backend.py",
)


def pack(maps):
    """Copy what a training computer needs into farm/pack (the env server is bundled by rl/train.py)."""
    sys.path.insert(0, str(HERE.parent / "rl"))
    import flying_pet
    import train
    PACK.mkdir(exist_ok=True)
    try:
        flying_pet.ensure_catalog(train.CLIENT, train.BENCH)
    except (OSError, RuntimeError):
        pass
    # Maps packed earlier stay in the package, and their files are refreshed with the rest.
    maps = sorted({*maps, *(p.name[:-len("-track.1s")] for p in PACK.glob("*-track.1s"))})
    names = ["env-server.mjs", "practiceV1-param.xml", "kart-profiles.json"]
    if (train.CLIENT / "flying-pets.json").is_file():
        names.append("flying-pets.json")
    if (train.CLIENT / "export-warp-assets.mjs").is_file():
        names.append("export-warp-assets.mjs")
    if (train.CLIENT / "result_r01.ksv").is_file():
        names.append("result_r01.ksv")
    for map_id in maps:
        base_id = train.virtual_walls.base_track(map_id)
        names += [train.prepare(map_id)[0], f"{base_id}-track.json"]
    for name in names:
        shutil.copyfile(train.CLIENT / name, PACK / name)
    for name in PACK_PYTHON:
        shutil.copyfile(HERE.parent / "rl" / name, PACK / name)
    warp_src = HERE.parent / "warp_env"
    warp_dst = PACK / "warp_env"
    if warp_src.is_dir():
        if warp_dst.is_dir():
            shutil.rmtree(warp_dst)
        warp_dst.mkdir()
        for path in sorted(warp_src.glob("*.py")):
            shutil.copyfile(path, warp_dst / path.name)
    # Virtual maps are data, not code: one small JSON per wall set.  The pack
    # is flat because workers reject archives that contain directories, so the
    # wall files sit next to train.py under their map ID.
    walls = HERE.parent / "rl" / "virtual-walls"
    stale = PACK / "virtual-walls"
    if stale.is_dir():
        shutil.rmtree(stale)
    wall_files = [p for p in (walls.glob("*.json") if walls.is_dir() else ()) if p.is_file()]
    keep_vw = {p.name for p in wall_files}
    for old in PACK.glob("*-vw-*.json"):
        if old.is_file() and old.name not in keep_vw:
            old.unlink()
    for path in wall_files:
        shutil.copyfile(path, PACK / path.name)
    # Targeted shortcut-start configs are also flattened next to train.py.
    sc_starts = HERE.parent / "rl" / "shortcut-starts"
    stale_sc = PACK / "shortcut-starts"
    if stale_sc.is_dir():
        shutil.rmtree(stale_sc)
    for path in (sc_starts.glob("*.json") if sc_starts.is_dir() else ()):
        shutil.copyfile(path, PACK / path.name)
    shutil.copyfile(HERE.parent / "rl" / "sim-relay.mjs", PACK / "sim-relay.mjs")
    # Publish the importing trainer after its helper; an already-running hub may serve the package meanwhile.
    shutil.copyfile(HERE.parent / "rl" / "train.py", PACK / "train.py")
    print(f"RESULT packed {', '.join(sorted(p.name for p in PACK.iterdir()))}")


def ask(body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/admin", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            answer = json.loads(response.read())
    except TimeoutError as error:
        raise SystemExit(f"the hub is busy or request timed out (port {PORT}): {error}")
    except OSError as error:
        if isinstance(getattr(error, "reason", None), TimeoutError):
            raise SystemExit(f"the hub is busy or request timed out (port {PORT}): {error}")
        raise SystemExit(f"the hub is not running on this computer (python farm.py serve): {error}")
    if "error" in answer:
        raise SystemExit("ERROR " + answer["error"])
    print("\n".join(answer["lines"]))
    return answer


def main():
    args = sys.argv[1:]
    command = args[0] if args else ""
    if command == "serve":
        Handler.hub = Hub()
        server = ThreadingHTTPServer((listen_host(), PORT), Handler)
        print(f"hub listening on port {PORT}; state in {STATE}", flush=True)
        server.serve_forever()
        server.server_close()
    elif command == "pack":
        pack(args[1:] or ["village_R01"])
    elif command in ("workers", "status"):
        ask({"cmd": command})
    elif command in ("approve", "forget", "retire") and len(args) == 2:
        ask({"cmd": command, "name": args[1]})
    elif command == "mode" and len(args) == 3:
        ask({"cmd": command, "name": args[1], "mode": args[2]})
    elif command == "profile" and len(args) in (5, 6):
        try:
            profile = dict(zip(("workers", "envs", "torch_threads", "inference_threads"), map(int, args[2:])))
        except ValueError:
            raise SystemExit("workers, envs and threads must be integers")
        ask({"cmd": command, "name": args[1], "profile": profile})
    elif command == "slots" and len(args) == 3:
        try:
            count = int(args[2])
        except ValueError:
            raise SystemExit("slots must be an integer")
        ask({"cmd": command, "name": args[1], "slots": count})
    elif command == "stop" and len(args) == 2:
        ask({"cmd": "stop", "job": args[1]})
    elif command == "submit" and len(args) >= 3:
        ask({"cmd": "submit", "worker": args[1], "job": args[2], "args": [a for a in args[3:] if a != "--"]})
    elif command == "keep" and len(args) == 2:
        shutil.copyfile(model_store.weight_path(args[1], "best.pt", runs_dir=RUNS), PACK / f"{args[1]}.pt")
        print(f"RESULT {args[1]}.pt is in the training package; continue from it with: --init {args[1]}.pt")
    elif command == "log" and len(args) == 2:
        log = model_store.output_path(args[1], "log.txt", runs_dir=RUNS)
        lines = log.read_text("utf-8", "replace").splitlines() if log.exists() else []
        print("\n".join([line for line in lines if line.startswith(("RACE", "RESULT", "map="))] + lines[-1:]) or "no log yet")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
