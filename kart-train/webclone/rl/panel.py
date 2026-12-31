"""训练面板：一个只在这台电脑上打得开的网页，点按钮完成 newmap.py 的全部步骤。

  python panel.py            打开面板（桌面上的“卡丁车AI训练面板”做的就是这件事）；关掉这个窗口面板就停，训练不受影响
  python panel.py --port 8791 --no-browser   在另一个端口再开一个面板（改面板时试用，不碰正在用的那个）

Every button runs newmap.py, so the page and the command line do the same thing. The page adds what a command
line cannot show: the progress curves, and a replay drawn over the player's own drive.
"""
import hashlib
import gzip
import importlib.util
import ipaddress
import json
import math
import os
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import shutil
import stat as stat_mod
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import time
import zipfile
import webbrowser
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import config
import appearance
import autopilot as autopilot_plans
import coach as coach_ai
import cohort_builder
import newmap  # noqa: E402  (puts webclone/farm on the path)
import flying_pet
import frequency
import kart_build
import model_registry
import model_store
import race_options
import farm  # noqa: E402
import finish_stats
import fingering
import fingering_sim
import model_import
import diagnostics
import environment_check
import setup_env
import panel_updates
import process_lifetime
import spectate
import ksv_library
import ksv_reference
from replay_library import ReplayLibrary
from viewer_build import build as build_viewers
sys.path.append(str(HERE.parent / "live"))
import live as live_tools

DEFAULT_PORT = config.PANEL_PORT
PORT = DEFAULT_PORT
STARTED = time.time()
TRACK_IMG = HERE / "track-img"  # unpacked xt_trackCard previews, served at /img/<track id>
KART_IMG = HERE / "kart-img"  # native garage card renders, served at /kart-img/<kart id>.webp
VEHICLE_PREVIEWS = HERE.parents[2] / "server-go" / "admin-ui" / "src" / "assets" / "vehicle-previews"
KART_RARITY = config.API / "kart-rarity.json"  # itemTable uniqueLevel for kart name colors
LIVE_PORT = config.LIVE_PORT  # unified offline driving page: manual / AI / trajectory playback
WORKER_DASHBOARD_PORT = config.WORKER_DASHBOARD_PORT
WEB_PORT = LIVE_PORT  # old panel actions use the same page and account
COUNTDOWN = 7.0  # seconds every recording spends on the grid before START
SILENT = 120  # seconds without a word after which a training computer counts as gone
PAGE = HERE / "panel.html"
PAGE_CSS = HERE / "panel.css"
PAGE_CORE = HERE / "panel-core.js"
PAGE_API = HERE / "panel-api.js"
PAGE_APPEARANCE = HERE / "panel-appearance.js"
PAGE_UPDATES = HERE / "panel-updates.js"
PAGE_NOTES = HERE / "panel-notes.js"
PAGE_CATALOG = HERE / "panel-catalog.js"
PAGE_TASK_SETUP = HERE / "panel-task-setup.js"
PAGE_MODES = HERE / "panel-modes.js"
PAGE_NOVICE = HERE / "panel-novice.js"
PAGE_COACH = HERE / "panel-coach.js"
PAGE_REPLAYS = HERE / "panel-replays.js"
PAGE_SPECTATE = HERE / "panel-spectate.js"
PAGE_SPEC_INSPECTOR = HERE / "panel-spec-inspector.js"
PAGE_JS = HERE / "panel.js"
RACE_INDEX = config.RACE_VIEWER / "index.html"
RACE_STYLE = config.RACE_VIEWER / "style.css"
RACE_BUNDLE = config.CACHE / "workspace" / "race" / "viewer.js"
MAP_BUNDLE = config.CACHE / "workspace" / "maps" / "viewer.js"
HEATMAP_VIEWER = config.WEBCLONE / "heatmap-viewer"
HEATMAP_INDEX = HEATMAP_VIEWER / "index.html"
HEATMAP_STYLE = HEATMAP_VIEWER / "style.css"
HEATMAP_BUNDLE = config.CACHE / "workspace" / "heatmap" / "viewer.js"
HEATMAP_BUILD_LOCK = threading.Lock()
CRITIC_TRACE_LOCK = threading.Lock()
VIZBIN_SUPPORTED_ARCHS = ("resmlp_82_silu", "resmlp_82_twin", "resmlp_obs_twin", "resmlp_96_link")
OWN_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}


def is_lan_or_local_host(hostname):
    if not hostname:
        return False
    host = hostname.strip().lower().strip("[]")
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def is_allowed_host(host_header, port=None):
    if not host_header:
        return False
    target = host_header.strip().lower()
    if target in {origin.split("//", 1)[1].lower() for origin in OWN_ORIGINS}:
        return True
    parsed = urlparse(f"http://{target}")
    expected_port = PORT if port is None else port
    return parsed.port == expected_port and is_lan_or_local_host(parsed.hostname)


def is_allowed_origin(origin, host_header, port=None):
    if not origin:
        return True
    if origin in OWN_ORIGINS:
        return True
    parsed = urlparse(origin)
    if parsed.scheme != "http" or not is_lan_or_local_host(parsed.hostname):
        return False
    expected_port = PORT if port is None else port
    if parsed.port != expected_port:
        return False
    if host_header:
        return parsed.netloc.lower() == host_header.strip().lower()
    return True
KNOB_NAMES = {flag: label for flag, label, *_ in newmap.KNOBS}
HIDDEN_SETTINGS = {"--shortcut-reward", "--shortcut-penalty", "--shortcut-practice", "--shortcut-walls",
                   "--equal-branch-progress"}


def visible_setting(flag):
    if flag in ("--shortcut-start", "--shortcut-start-prob"):
        return True
    return flag not in HIDDEN_SETTINGS and not flag.startswith("--shortcut-")


def job_repeat(job):
    try:
        repeat = int(newmap.option(job, "--repeat", str(frequency.DEFAULT_REPEAT)))
    except (TypeError, ValueError):
        return frequency.DEFAULT_REPEAT
    return repeat if frequency.valid(repeat) else frequency.DEFAULT_REPEAT


def job_race(job):
    return newmap.race_of(job)


def request_race(body):
    """Read the page's race fields, defaulting to 个人 · 国服 · 标准 with the stock kart and no flying pet."""
    try:
        build = body.get("build")
        if build:
            build = newmap.checked_build(int(body.get("kart") or 0), build)
        pet = body.get("pet") if "pet" in body else body.get("flyingPet")
        pet = newmap.checked_pet(pet) if pet else 0
        return race_options.normalize(body.get("mode"), body.get("speedVersion"), body.get("speedTier"), build, pet)
    except (TypeError, ValueError) as error:
        raise ValueError(str(error)) from None


def query_race(query):
    """Read the same race fields from a GET query, falling back to the default race."""
    try:
        return race_options.from_row(query)
    except ValueError:
        return race_options.DEFAULT


def row_race(row):
    """The race a job, driver or task row was made for; a row from before a field existed has its default."""
    return race_options.from_row(row, race_options.DEFAULT)


RECENT = 10  # timed races the job table's median looks back over
TASKS, CACHE, LOCK = {}, {}, threading.Lock()
STAMP_CACHE, STAMP_LOCK = {}, threading.Lock()
STAMP_FUTURES = {}
STAMP_TTL = 5.0
KSV_RESULTS, KSV_LOCK = {}, threading.Lock()
KEYS_LOCK = threading.Lock()
SPECTATE_LOCK = threading.Lock()
SECTION_LOCK = threading.Lock()
SERVICE_STARTUP = {"state": "idle", "text": ""}
SERVICE_LOCK = threading.Lock()
LIVE_LOCK = threading.Lock()
ENVIRONMENT_LOCK = threading.Lock()
ENVIRONMENT_STATUS = {"state": "idle", "items": [], "setup": ""}
ENVIRONMENT_STARTED = 0.0
REPLAY_LOCK = threading.Lock()
REPLAY_LIBRARY = None
MAP_VIEWER_LOCK = threading.Lock()
MAP_VIEWER_HANDLER = None
AUTOPILOT = None
AUTOPILOT_LOCK = threading.Lock()
AUTOPILOT_WATCHING = False  # only the panel that owns the background services follows plans
COACH = None
COACH_LOCK = threading.Lock()
# What the AI coach may change between two trainings. Everything that needs a place on the track picked by hand
# (start section, local wall penalty), a reference file (KSV rewards) or is hidden from the page stays out.
COACH_KNOBS = ("--gauge-reward", "--mini-boost-reward", "--low-speed-exceed-reward", "--wall-penalty",
               "--wall-speed-penalty", "--entropy", "--lr", "--vf-coef", "--critic-vmin", "--critic-vmax", "--official")
COACH_SWITCHES = ("--explore", "--finish-drift-guard", "--flying-start", "--split-grad-clip")
COACH_HISTORY = 10  # earlier trainings of the same map and kart the coach is told about


def replay_node():
    bundled = config.TOOLS / "node" / ("node.exe" if os.name == "nt" else "bin/node")
    return str(bundled) if bundled.is_file() else shutil.which("node")


def replay_library():
    global REPLAY_LIBRARY
    with REPLAY_LOCK:
        if REPLAY_LIBRARY is None:
            node = replay_node()
            if not node:
                raise ValueError("Node.js를 찾을 수 없습니다. 먼저 초기 설치를 완료해 주세요")
            REPLAY_LIBRARY = ReplayLibrary(config.LOCAL / "replays", node)
        return REPLAY_LIBRARY




def _heatmap_source_hash():
    """Content SHA-256 of heatmap-viewer JS sources (immune to ZIP/timezone mtime skew)."""
    h = hashlib.sha256()
    for p in (HEATMAP_VIEWER / "heatmap-entry.js", HEATMAP_VIEWER / "heatmap-viewer.js", HEATMAP_VIEWER / "build.mjs"):
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def ensure_heatmap_bundle():
    """Build heatmap-viewer/viewer.js lazily when missing or source content hash changed."""
    with HEATMAP_BUILD_LOCK:
        sig = _heatmap_source_hash()
        sig_file = HEATMAP_BUNDLE.with_suffix(".sha256")
        if HEATMAP_BUNDLE.is_file() and sig_file.is_file():
            try:
                if sig_file.read_text("utf-8").strip() == sig:
                    return HEATMAP_BUNDLE
            except OSError:
                pass
        client = config.CLIENT
        if not (client / "node_modules" / "esbuild").is_dir():
            client = config.RESOURCES / "webclone" / "KartSim-src" / "client"
        node = shutil.which("node")
        if not node or not (client / "node_modules" / "esbuild").is_dir():
            return None
        subprocess.run(
            [node, str(HEATMAP_VIEWER / "build.mjs"), str(client), str(HEATMAP_BUNDLE)],
            check=True, cwd=config.ROOT, capture_output=True, text=True,
        )
        if HEATMAP_BUNDLE.is_file():
            try:
                sig_file.write_text(sig, "utf-8")
            except OSError:
                pass
            return HEATMAP_BUNDLE
        return None


def _critic_trace_roots():
    roots = []
    candidates = (
        getattr(config, "MODELS", None),
        getattr(model_store, "DEFAULT_MODELS", None),
        getattr(farm, "RUNS", None),
        getattr(config, "FARM_RUNS", None),
        getattr(model_store, "DEFAULT_FARM_RUNS", None),
        getattr(newmap, "RUNS", None),
        config.LOCAL / "runs",
        HERE / "runs",
    )
    for candidate in candidates:
        if candidate is not None:
            p = Path(candidate).resolve()
            if p.is_dir() and p not in roots:
                roots.append(p)
    return roots


_CRITIC_TRACE_META_CACHE = {}
_CRITIC_TRACE_META_RE = re.compile(rb'^\s*\{\s*(?:"format"\s*:\s*"[^"]*"\s*,\s*)?"meta"\s*:\s*')
_JSON_DECODER = json.JSONDecoder()
_LATEST_TRACE_DIR_CACHE = {}
_CRITIC_TRACE_GZ_CACHE = OrderedDict()
_CRITIC_TRACE_GZ_MAX = 16


def _read_critic_trace_meta(path):
    """Extract top-level `meta` dict via a 16 KB head read; fall back to full json.loads if needed."""
    try:
        with path.open("rb") as f:
            head = f.read(16384)
        match = _CRITIC_TRACE_META_RE.match(head)
        if match:
            raw_tail = head[match.end():]
            try:
                tail = raw_tail.decode("utf-8")
            except UnicodeDecodeError as exc:
                if exc.reason == "unexpected end of data" and exc.start > 0:
                    tail = raw_tail[:exc.start].decode("utf-8")
                else:
                    raise
            meta, _ = _JSON_DECODER.raw_decode(tail)
            if isinstance(meta, dict):
                return meta
    except Exception:
        pass
    doc = json.loads(path.read_text("utf-8"))
    return doc.get("meta") if isinstance(doc, dict) else {}


def list_critic_traces(limit=60):
    candidates = []
    for root in _critic_trace_roots():
        for path in root.rglob("*-critic-trace.json"):
            try:
                st = path.stat()
            except OSError:
                continue
            if not stat_mod.S_ISREG(st.st_mode):
                continue
            candidates.append((st.st_mtime, st.st_mtime_ns, st.st_size, root, path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    items = []
    for mtime, mtime_ns, size, root, path in candidates:
        if len(items) >= limit:
            break
        try:
            cache_key = str(path)
            stamp_key = (mtime_ns, size)
            with LOCK:
                cached_entry = _CRITIC_TRACE_META_CACHE.get(cache_key)
            if cached_entry is not None and cached_entry[0] == stamp_key:
                meta = cached_entry[1]
            else:
                meta = _read_critic_trace_meta(path)
                if not isinstance(meta, dict):
                    continue
                with LOCK:
                    _CRITIC_TRACE_META_CACHE[cache_key] = (stamp_key, meta)
            rel = path.relative_to(root).as_posix()
            track = str(meta.get("track") or meta.get("track_id") or "")
            arch = str(meta.get("arch") or "")
            loss = str(meta.get("critic_loss") or "mse").upper()
            sec = meta.get("seconds")
            sec_str = f"{float(sec):.2f}s" if isinstance(sec, (int, float)) else "-"
            run_name = path.parent.parent.name if path.parent.name == "records" else path.parent.name
            items.append({
                "id": rel,
                "label": f"{run_name} / {path.name} ({track or '?'} · {arch} · {loss} · {sec_str})",
                "track": track,
                "arch": arch,
                "criticLoss": loss,
                "seconds": sec,
                "mtime": mtime,
                "url": f"/api/critic-trace?file={quote(rel, safe='/')}",
            })
        except Exception:
            continue
    return items




def list_critic_trace_jobs():
    """Return existing training jobs that have a best.pt or last.pt checkpoint."""
    result = []
    try:
        rows = jobs(hub_data())
    except Exception:
        return result
    for row in rows:
        name = row.get("name")
        if not name:
            continue
        has_best = bool(row.get("model"))
        has_last = bool(row.get("last"))
        if not (has_best or has_last):
            continue
        which = "best" if has_best else "last"
        track = str(row.get("map") or "")
        arch = str(row.get("arch") or "mlp_82")
        best_s = job_best_seconds(row)
        best_str = f"{best_s:.2f}s" if isinstance(best_s, (int, float)) else "-"
        result.append({
            "name": name,
            "which": which,
            "hasBest": has_best,
            "hasLast": has_last,
            "track": track,
            "arch": arch,
            "label": f"{name} ({track or '?'} · {arch} · {which} · {best_str})",
        })
    return result


def _safe_export_stem(name, fallback="export"):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "")).strip("_") or fallback


def _resolve_checkpoint_path(name, which):
    if which not in ("best", "last"):
        raise ValueError("최고 기록 모델(best) 또는 마지막 모델(last)을 선택해 주세요.")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("작업 이름이 필요합니다.")
    name = name.strip()
    all_jobs = hub_data()["jobs"]
    if not farm.NAME.fullmatch(name) or name in (".", "..") or name not in all_jobs:
        raise FileNotFoundError("해당 학습 작업을 찾을 수 없습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    job = all_jobs[name]
    path = model_store.weight_path(name, f"{which}.pt", job=job, runs_dir=farm.RUNS).resolve()
    allowed_roots = [farm.RUNS.resolve(), model_store.current_models_root().resolve()]
    if not any(path.is_relative_to(root) for root in allowed_roots) or not path.is_file():
        raise FileNotFoundError("이 모델은 아직 저장되지 않았거나 제어 노드로 동기화되지 않았습니다. 잠시 후 다시 시도해 주세요.")
    return name, job, path


def vizbin_export(name, which="best", dtype="f16"):
    """Export a ResMlpPolicy checkpoint (.pt) to a `.vizbin` binary bundle for live browser visualization."""
    if dtype not in ("f16", "f32"):
        raise ValueError("dtype은 f16 또는 f32만 지원합니다.")
    name, _job, ckpt_path = _resolve_checkpoint_path(name, which)
    # Lazy import so panel.py does not import torch at module load time.
    import export_viz_policy

    config.LOCAL.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vizbin-export-", dir=config.LOCAL) as scratch:
        out_path = Path(scratch) / "model.vizbin"
        try:
            export_viz_policy.export_resmlp_vizbin(ckpt_path, out_path, dtype=dtype)
        except ValueError as exc:
            msg = str(exc)
            if "unmerged LoRA" in msg:
                raise ValueError("병합되지 않은 LoRA 어댑터는 .vizbin으로 내보낼 수 없습니다. 병합된 체크포인트를 선택해 주세요.") from None
            if "Unsupported architecture" in msg:
                raise ValueError(f"지원하지 않는 아키텍처입니다. (지원: {', '.join(VIZBIN_SUPPORTED_ARCHS)})") from None
            raise ValueError(msg) from None
        data = out_path.read_bytes()
    ts = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    filename = f"{_safe_export_stem(name, 'model')}-{which}-{ts}.vizbin"
    return data, filename


def _build_critic_trace_command(name, checkpoint, row, raw_job, trace_path, *, include_obs=False, traj_path=None):
    track = str(row["map"])
    kart = int(row.get("kart") or 0)
    repeat = str(row.get("repeat") or newmap.option(raw_job, "--repeat", "2"))
    command = [
        sys.executable, "-X", "utf8", "-u", str(HERE / "train.py"),
        "--race", "--races", "1",
        "--map", track, "--kart", str(kart),
        "--init", str(checkpoint),
        "--name", re.sub(r"[^A-Za-z0-9._-]", "_", name)[:64] or "critic-eval",
        "--critic-trace", str(trace_path),
        "--device", "cpu", "--torch-threads", "1", "--inference-threads", "1",
        "--repeat", repeat,
        *race_options.cli_args(*row_race(row)),
    ]
    if traj_path is not None:
        command.extend(["--trajectory", str(traj_path)])
    if include_obs:
        command.append("--critic-include-obs")
    for flag in ("--equal-branch-progress", "--no-finish-drift-guard"):
        if flag in (raw_job.get("args") or []):
            command.append(flag)
    return command


def _run_critic_eval_subprocess(name, which, model_bytes, row, raw_job, trace_path, *, include_obs=False, traj_path=None):
    config.LOCAL.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="critic-eval-", dir=config.LOCAL) as scratch:
        checkpoint = Path(scratch) / f"{which}.pt"
        checkpoint.write_bytes(model_bytes)
        command = _build_critic_trace_command(
            name, checkpoint, row, raw_job, trace_path, include_obs=include_obs, traj_path=traj_path
        )
        node = ksv_node()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "KART_EVAL_SECONDS": "300"}
        if traj_path is not None:
            env["KART_TRAJECTORY"] = str(Path(traj_path).resolve())
            env["KART_TRAJECTORY_PARTIAL"] = "1"
        if node:
            env["PATH"] = str(Path(node).parent) + os.pathsep + env.get("PATH", "")
        done = subprocess.run(command, cwd=HERE, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=600, env=env)
        if done.returncode != 0 or not trace_path.is_file():
            detail = (done.stdout + "\n" + done.stderr).strip()[-1200:]
            raise RuntimeError("크리틱 트레이스 생성에 실패했습니다." + (f"\n{detail}" if detail else ""))


def _trace_has_obs(trace_path):
    try:
        doc = json.loads(trace_path.read_text("utf-8"))
    except Exception:
        return False
    steps = doc.get("steps") if isinstance(doc, dict) else None
    return bool(steps and isinstance(steps[0], dict) and isinstance(steps[0].get("obs"), list) and steps[0]["obs"])


def critic_obs_export(name, which="best"):
    """Return a plain JSON critic trace with per-step `obs` (reuses latest matching trace if present, else runs temp eval)."""
    if which not in ("best", "last"):
        raise ValueError("최고 기록 모델(best) 또는 마지막 모델(last)을 선택해 주세요.")
    name, raw_job, _ckpt_path = _resolve_checkpoint_path(name, which)
    ts = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    filename = f"{_safe_export_stem(name, 'critic')}-critic-obs-{ts}.json"

    existing = _find_latest_job_critic_trace(name, job=raw_job)
    if existing is not None and _trace_has_obs(existing):
        name_lower = existing.name.lower()
        matches_which = (which == "best" and "manual-last-" not in name_lower) or (which == "last" and "manual-last-" in name_lower)
        if matches_which:
            return existing.read_bytes(), filename

    model, _ = model_export(name, which)
    hub = hub_data()
    row = next((candidate for candidate in jobs(hub) if candidate["name"] == name), None)
    if row is None:
        raise FileNotFoundError("해당 학습 작업을 찾을 수 없습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    raw_job = hub["jobs"].get(name) or raw_job
    if not CRITIC_TRACE_LOCK.acquire(blocking=False):
        raise RuntimeError("다른 크리틱 트레이스 평가가 진행 중입니다. 완료된 후 다시 시도해 주세요.")
    try:
        config.LOCAL.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="critic-obs-", dir=config.LOCAL) as scratch:
            trace_path = Path(scratch) / "trace-critic-obs.json"
            _run_critic_eval_subprocess(name, which, model, row, raw_job, trace_path, include_obs=True)
            data = trace_path.read_bytes()
        return data, filename
    except subprocess.TimeoutExpired:
        raise RuntimeError("크리틱 트레이스 평가 시간이 초과되었습니다(600초). 잠시 후 다시 시도해 주세요.") from None
    finally:
        CRITIC_TRACE_LOCK.release()


def ai_bundle_export(name, which="best", dtype="f16"):
    """Export a single tick-synchronized `.zip` bundle: manifest.json, keys.json, critic-obs.json, and optional model.vizbin."""
    if dtype not in ("f16", "f32"):
        raise ValueError("dtype은 f16 또는 f32만 지원합니다.")
    name, raw_job, ckpt_path = _resolve_checkpoint_path(name, which)
    hub = hub_data()
    row = next((candidate for candidate in jobs(hub) if candidate["name"] == name), None)
    if row is None:
        raise FileNotFoundError("해당 학습 작업을 찾을 수 없습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    raw_job = hub["jobs"].get(name) or raw_job
    arch = str(row.get("arch") or "mlp_82").strip() or "mlp_82"
    if not CRITIC_TRACE_LOCK.acquire(blocking=False):
        raise RuntimeError("다른 크리틱 트레이스 평가가 진행 중입니다. 완료된 후 다시 시도해 주세요.")
    try:
        model_bytes = ckpt_path.read_bytes()
        config.LOCAL.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ai-bundle-", dir=config.LOCAL) as scratch:
            scratch_dir = Path(scratch)
            keys_path = scratch_dir / "keys.json"
            trace_path = scratch_dir / "critic-obs.json"
            _run_critic_eval_subprocess(
                name, which, model_bytes, row, raw_job, trace_path,
                include_obs=True, traj_path=keys_path,
            )
            if not keys_path.is_file() or keys_path.stat().st_size == 0:
                cached_fg = model_store.output_path(name, "best_fingering.json", job=raw_job, runs_dir=farm.RUNS)
                if which == "best" and cached_fg.is_file():
                    keys_path = cached_fg
                else:
                    raise RuntimeError("동기화된 키 입력(keys.json) 생성에 실패했습니다.")

            vizbin_path = scratch_dir / "model.vizbin"
            has_vizbin = False
            if arch in VIZBIN_SUPPORTED_ARCHS:
                # Lazy import so panel.py does not import torch at module load time.
                import export_viz_policy
                snap_ckpt = scratch_dir / f"{which}.pt"
                snap_ckpt.write_bytes(model_bytes)
                try:
                    export_viz_policy.export_resmlp_vizbin(snap_ckpt, vizbin_path, dtype=dtype)
                    has_vizbin = vizbin_path.is_file() and vizbin_path.stat().st_size > 0
                except ValueError as exc:
                    msg = str(exc)
                    if "unmerged LoRA" in msg:
                        raise ValueError("병합되지 않은 LoRA 어댑터는 .vizbin으로 내보낼 수 없습니다. 병합된 체크포인트를 선택해 주세요.") from None
                    if "Unsupported architecture" in msg:
                        has_vizbin = False
                    else:
                        raise ValueError(msg) from None

            files = {
                "keys": "keys.json",
                "criticObs": "critic-obs.json",
            }
            if has_vizbin:
                files["vizbin"] = "model.vizbin"
            manifest = {
                "format": "kart-ai-bundle-v1",
                "job": name,
                "which": which,
                "arch": arch,
                "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "hasCriticObs": True,
                "hasVizbin": has_vizbin,
                "files": files,
            }
            manifest_path = scratch_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

            zip_path = scratch_dir / "bundle.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                zf.write(manifest_path, arcname="manifest.json")
                zf.write(keys_path, arcname="keys.json")
                zf.write(trace_path, arcname="critic-obs.json")
                if has_vizbin:
                    zf.write(vizbin_path, arcname="model.vizbin")
            data = zip_path.read_bytes()
        ts = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        filename = f"{_safe_export_stem(name, 'bundle')}-ai-bundle-{which}-{ts}.zip"
        return data, filename
    except subprocess.TimeoutExpired:
        raise RuntimeError("AI 패키지 평가 시간이 초과되었습니다(600초). 잠시 후 다시 시도해 주세요.") from None
    finally:
        CRITIC_TRACE_LOCK.release()


def evaluate_critic_trace(name, which="best"):
    """Run one deterministic official eval (--race) on a job's checkpoint and save *-critic-trace.json."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("평가할 학습 작업을 선택해 주세요.")
    name = name.strip()
    which = "last" if str(which) == "last" else "best"
    model, _ = model_export(name, which)
    hub = hub_data()
    row = next((candidate for candidate in jobs(hub) if candidate["name"] == name), None)
    if row is None:
        raise FileNotFoundError("해당 학습 작업을 찾을 수 없습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    raw_job = hub["jobs"].get(name) or {}
    if not CRITIC_TRACE_LOCK.acquire(blocking=False):
        raise RuntimeError("다른 크리틱 트레이스 평가가 진행 중입니다. 완료된 후 다시 시도해 주세요.")
    try:
        out_dir = model_store.output_dir(name, job=raw_job, runs_dir=farm.RUNS, create=True)
        records_dir = out_dir / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        trace_path = records_dir / f"manual-{which}-{stamp}-critic-trace.json"
        _run_critic_eval_subprocess(name, which, model, row, raw_job, trace_path, include_obs=False)

        # Build API URL relative to the first matching root in _critic_trace_roots()
        rel = None
        trace_resolved = trace_path.resolve()
        for root in _critic_trace_roots():
            try:
                rel = trace_resolved.relative_to(root).as_posix()
                break
            except ValueError:
                continue
        if rel is None:
            raise RuntimeError("생성된 트레이스 파일 경로가 검색 루트 밖에 있습니다.")
        doc = json.loads(trace_path.read_text("utf-8"))
        meta = doc.get("meta") if isinstance(doc, dict) else {}
        track = str(meta.get("track") or meta.get("track_id") or row.get("map") or "")
        sec = meta.get("seconds")
        loss = str(meta.get("critic_loss") or "mse").upper()
        arch = str(meta.get("arch") or row.get("arch") or "")
        sec_str = f"{float(sec):.2f}s" if isinstance(sec, (int, float)) else "-"
        return {
            "id": rel,
            "label": f"{name} / {trace_path.name} ({track or '?'} · {arch} · {loss} · {sec_str})",
            "track": track,
            "arch": arch,
            "criticLoss": loss,
            "seconds": sec,
            "outcome": meta.get("outcome"),
            "url": f"/api/critic-trace?file={quote(rel, safe='/')}",
        }
    except subprocess.TimeoutExpired:
        raise RuntimeError("크리틱 트레이스 평가 시간이 초과되었습니다(600초). 잠시 후 다시 시도해 주세요.") from None
    finally:
        CRITIC_TRACE_LOCK.release()


def _job_started_epoch(job):
    if not isinstance(job, dict):
        return None
    raw = job.get("started")
    if isinstance(raw, (int, float)) and math.isfinite(raw) and raw > 0:
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            from datetime import datetime
            s = raw.strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


def _is_queued_fresh_job(job):
    """True when a job is queued for a fresh start (not --resume)."""
    if not isinstance(job, dict):
        return False
    args = job.get("args")
    return newmap.status_of(job) == "queued" and "--resume" not in (args if isinstance(args, (list, tuple)) else ())


def _dir_mtime_sig(folder):
    try:
        st = folder.stat()
        return (st.st_mtime_ns, st.st_size) if stat_mod.S_ISDIR(st.st_mode) else None
    except OSError:
        return None


def _find_latest_job_critic_trace(name, job=None):
    if _is_queued_fresh_job(job):
        return None
    out_dir = model_store.output_dir(name, job=job, runs_dir=farm.RUNS)
    min_mtime = None
    if isinstance(job, dict) and job.get("status") in farm.ACTIVE:
        started_ts = _job_started_epoch(job)
        if started_ts is not None:
            min_mtime = started_ts - 2.0
    records_dir = out_dir / "records"
    sig = (_dir_mtime_sig(records_dir), _dir_mtime_sig(out_dir))
    cache_key = str(out_dir)
    with LOCK:
        hit = _LATEST_TRACE_DIR_CACHE.get(cache_key)
    if hit is not None and hit[0] == sig:
        candidates = hit[1]
    else:
        candidates = []
        for folder, folder_sig in ((records_dir, sig[0]), (out_dir, sig[1])):
            if folder_sig is not None:
                for p in folder.glob("*-critic-trace.json"):
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if stat_mod.S_ISREG(st.st_mode):
                        candidates.append((st.st_mtime, p))
        candidates.sort(key=lambda item: item[0], reverse=True)
        with LOCK:
            _LATEST_TRACE_DIR_CACHE[cache_key] = (sig, candidates)
    for mt, p in candidates:
        if min_mtime is None or mt >= min_mtime:
            return p
    return None


def _heatmap_metric_ranges(sections):
    """Compute per-metric min, max, and quantile color-stop percentages (0..100) across all track sections."""
    out = {}
    for key in ("predV", "std", "returnG", "absError", "speedKmh"):
        vals = sorted(float(r[key]) for r in sections if r.get(key) is not None and math.isfinite(float(r[key])))
        if not vals:
            continue
        vmin, vmax = vals[0], vals[-1]
        span = vmax - vmin
        n = len(vals)
        if span <= 1e-6 or n <= 1:
            stops = [0.0, 25.0, 50.0, 75.0, 100.0]
        else:
            def _q(p):
                pos = p * (n - 1)
                lo = int(math.floor(pos))
                hi = min(n - 1, lo + 1)
                frac = pos - lo
                qv = vals[lo] * (1.0 - frac) + vals[hi] * frac
                return round(max(0.0, min(100.0, ((qv - vmin) / span) * 100.0)), 1)
            stops = [0.0, _q(0.25), _q(0.50), _q(0.75), 100.0]
        out[key] = {"min": round(vmin, 3), "max": round(vmax, 3), "stops": stops}
    return out


def job_heatmap_range(name, job=None):
    """Fast mtime-cached corner/section heatmap min/max + dynamic color stops for active job cards."""
    path = _find_latest_job_critic_trace(name, job=job)
    if path is None:
        return None

    def read():
        summary = job_heatmap_summary(name, job=job, include_probs=False)
        if summary is None:
            return None
        return {
            "traceFile": summary.get("traceFile"),
            "mtime": summary.get("mtime"),
            "round": summary.get("round"),
            "sectionCount": summary.get("sectionCount", 0),
            "criticLoss": summary.get("criticLoss", "mse"),
            "metrics": summary.get("metrics") or {},
        }

    return cached(("job_heatmap_range", name, str(path)), stamp(path), read)


def _finite_float(val):
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _summarize_critic_trace(path, doc, include_probs=False):
    if not isinstance(doc, dict):
        return None
    meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
    steps = doc.get("steps") if isinstance(doc.get("steps"), list) else []
    if not steps:
        return None

    z_vmin = _finite_float(meta.get("critic_z_vmin"))
    z_vmax = _finite_float(meta.get("critic_z_vmax"))
    popart_updates_raw = meta.get("critic_popart_updates")
    try:
        popart_updates = int(popart_updates_raw) if popart_updates_raw is not None else None
    except (TypeError, ValueError):
        popart_updates = None
    popart_mean = meta.get("critic_popart_mean") if isinstance(meta.get("critic_popart_mean"), list) else []
    popart_std = meta.get("critic_popart_std") if isinstance(meta.get("critic_popart_std"), list) else []
    pm_short = ps_short = pm_long = ps_long = None
    if len(popart_mean) >= 2 and len(popart_std) >= 2:
        pm_short = _finite_float(popart_mean[0])
        ps_short = _finite_float(popart_std[0])
        pm_long = _finite_float(popart_mean[1])
        ps_long = _finite_float(popart_std[1])
    elif len(popart_mean) == 1 and len(popart_std) == 1:
        pm_long = _finite_float(popart_mean[0])
        ps_long = _finite_float(popart_std[0])
    s_vmin = (pm_short + z_vmin * ps_short) if (pm_short is not None and ps_short is not None and z_vmin is not None) else None
    s_vmax = (pm_short + z_vmax * ps_short) if (pm_short is not None and ps_short is not None and z_vmax is not None) else None

    # Single-pass aggregation preserving exact floating-point addition order per bucket and globally.
    buckets = {}
    order = []
    tot_v = tot_g = tot_std = tot_err = tot_spd = 0.0
    max_err = 0.0
    tot_walls = 0
    s_tot_err = s_tot_bias = 0.0
    s_min_pred = s_max_pred = s_min_ret = s_max_ret = None
    s_clip_low = s_clip_high = 0
    short_rows = []
    for s in steps:
        if not isinstance(s, dict):
            continue
        sec = s.get("section")
        key = str(int(sec)) if isinstance(sec, (int, float)) and int(sec) >= 0 else "unknown"
        acc = buckets.get(key)
        if acc is None:
            # [n, sv, sg, ss, ms, se, ssp, sw, s_se, s_sb, s_n, prob_sum]
            acc = [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0, None]
            buckets[key] = acc
            order.append(key)
        v = float(s.get("pred_value") or 0.0)
        g = float(s.get("normalized_return") or 0.0)
        sd = float(s.get("pred_std") or 0.0)
        err = abs(v - g)
        spd = float(s.get("speed_kmh") or 0.0)
        is_wall = bool(s.get("wall"))
        tot_v += v
        tot_g += g
        tot_std += sd
        tot_err += err
        if err > max_err:
            max_err = err
        tot_spd += spd
        if is_wall:
            tot_walls += 1
        acc[0] += 1
        acc[1] += v
        acc[2] += g
        acc[3] += sd
        if sd > acc[4]:
            acc[4] = sd
        acc[5] += err
        acc[6] += spd
        if is_wall:
            acc[7] += 1
        vs = _finite_float(s.get("pred_value_short"))
        gs = _finite_float(s.get("normalized_return_short"))
        if vs is not None and gs is not None:
            diff = vs - gs
            adiff = abs(diff)
            s_tot_err += adiff
            s_tot_bias += diff
            if s_min_pred is None or vs < s_min_pred:
                s_min_pred = vs
            if s_max_pred is None or vs > s_max_pred:
                s_max_pred = vs
            if s_min_ret is None or gs < s_min_ret:
                s_min_ret = gs
            if s_max_ret is None or gs > s_max_ret:
                s_max_ret = gs
            if s_vmin is not None and gs <= s_vmin:
                s_clip_low += 1
            if s_vmax is not None and gs >= s_vmax:
                s_clip_high += 1
            prog = _finite_float(s.get("progress_m"))
            short_rows.append((prog if prog is not None else 0.0, diff))
            acc[8] += adiff
            acc[9] += diff
            acc[10] += 1
        if include_probs:
            probs = s.get("probs")
            if isinstance(probs, list) and probs:
                prob_sum = acc[11]
                if prob_sum is None:
                    prob_sum = [0.0] * len(probs)
                    acc[11] = prob_sum
                plen = len(prob_sum)
                for idx, pv in enumerate(probs):
                    if idx < plen:
                        prob_sum[idx] += float(pv or 0.0)

    total_n = max(1, len(steps))
    sections = []
    for key in order:
        n, sv, sg, ss, ms, se, ssp, sw, s_se, s_sb, s_n, prob_sum = buckets[key]
        entry = {
            "section": f"S{key}" if key.isdigit() else key,
            "sectionIndex": int(key) if key.isdigit() else -1,
            "ticks": n,
            "predV": round(sv / n, 3),
            "returnG": round(sg / n, 3),
            "std": round(ss / n, 3),
            "maxStd": round(ms, 3),
            "absError": round(se / n, 3),
            "speedKmh": round(ssp / n, 1),
            "walls": sw,
        }
        if s_n > 0:
            entry["shortAbsError"] = round(s_se / s_n, 3)
            entry["shortBias"] = round(s_sb / s_n, 3)
        if include_probs and prob_sum is not None:
            entry["probs"] = [round(p / n, 5) for p in prob_sum]
        sections.append(entry)

    sections.sort(key=lambda r: (r["sectionIndex"] < 0, r["sectionIndex"]))
    compact_row = lambda r: {k: v for k, v in r.items() if k != "probs"}
    top_err = [compact_row(r) for r in sorted(sections, key=lambda r: r["absError"], reverse=True)[:5]]
    top_std = [compact_row(r) for r in sorted(sections, key=lambda r: r["std"], reverse=True)[:5]]
    wall_secs = [compact_row(r) for r in sections if r["walls"] > 0][:10]

    metrics_ranges = _heatmap_metric_ranges(sections)
    round_val = meta.get("round")
    try:
        round_num = int(round_val) if round_val is not None else None
    except (TypeError, ValueError):
        round_num = None
    out = {
        "traceFile": path.name,
        "mtime": round(path.stat().st_mtime, 3),
        "round": round_num,
        "track": str(meta.get("track") or meta.get("track_id") or ""),
        "arch": str(meta.get("arch") or ""),
        "criticLoss": str(meta.get("critic_loss") or "mse"),
        "metrics": metrics_ranges,
        "criticBins": meta.get("critic_bins"),
        "criticVmin": meta.get("critic_vmin"),
        "criticVmax": meta.get("critic_vmax"),
        "outcome": meta.get("outcome"),
        "seconds": meta.get("seconds"),
        "totalTicks": len(steps),
        "sectionCount": len(sections),
        "overall": {
            "meanV": round(tot_v / total_n, 3),
            "meanG": round(tot_g / total_n, 3),
            "meanStd": round(tot_std / total_n, 3),
            "meanAbsError": round(tot_err / total_n, 3),
            "maxAbsError": round(max_err, 3),
            "meanSpeedKmh": round(tot_spd / total_n, 1),
            "totalWallTicks": tot_walls,
        },
        "topErrorSections": top_err,
        "topUncertaintySections": top_std,
        "wallSections": wall_secs,
        "sections": sections if include_probs else [compact_row(r) for r in sections],
    }
    if z_vmin is not None:
        out["criticZVmin"] = z_vmin
    if z_vmax is not None:
        out["criticZVmax"] = z_vmax
    if popart_updates is not None:
        out["popartUpdates"] = popart_updates
    if pm_long is not None:
        out["popartMeanLong"] = round(pm_long, 4)
    if ps_long is not None:
        out["popartStdLong"] = round(ps_long, 4)
    if short_rows:
        sn = len(short_rows)
        if pm_short is not None:
            out["popartMeanShort"] = round(pm_short, 4)
        if ps_short is not None:
            out["popartStdShort"] = round(ps_short, 4)
        if s_vmin is not None:
            out["criticVminShort"] = round(s_vmin, 4)
        if s_vmax is not None:
            out["criticVmaxShort"] = round(s_vmax, 4)
        out["shortAbsError"] = round(s_tot_err / sn, 4)
        out["shortBias"] = round(s_tot_bias / sn, 4)
        out["shortMinPred"] = round(s_min_pred, 4)
        out["shortMaxPred"] = round(s_max_pred, 4)
        out["shortMinReturn"] = round(s_min_ret, 4)
        out["shortMaxReturn"] = round(s_max_ret, 4)
        if s_vmin is not None:
            out["shortClipLowPct"] = round(100.0 * s_clip_low / sn, 2)
        if s_vmax is not None:
            out["shortClipHighPct"] = round(100.0 * s_clip_high / sn, 2)
        outcome_str = str(meta.get("outcome") or "").lower()
        if outcome_str == "finished":
            max_prog = max(p for p, _ in short_rows)
            tail = [diff for p, diff in short_rows if p >= max_prog - 100.0]
            if not tail:
                tail = [diff for _, diff in short_rows[-min(200, sn):]]
        else:
            tail = [diff for _, diff in short_rows[-min(200, sn):]]
        out["shortFinishBias"] = round(sum(tail) / len(tail), 4)
    return out


def job_heatmap_summary(name, job=None, include_probs=False):
    """Aggregate the latest *-critic-trace.json of a training job by track section."""
    path = _find_latest_job_critic_trace(name, job=job)
    if path is None:
        return None
    flag = bool(include_probs)

    def read():
        try:
            doc = json.loads(path.read_text("utf-8"))
        except Exception:
            return None
        return _summarize_critic_trace(path, doc, include_probs=flag)

    return cached(("job_heatmap_summary", name, str(path), flag), stamp(path), read)


def resolve_critic_trace(rel_path):
    if not rel_path or ".." in rel_path.split("/") or not rel_path.endswith("-critic-trace.json"):
        return None
    for root in _critic_trace_roots():
        candidate = (root / rel_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None


def map_viewer_handler():
    global MAP_VIEWER_HANDLER
    with MAP_VIEWER_LOCK:
        if MAP_VIEWER_HANDLER is None:
            spec = importlib.util.spec_from_file_location("panel_map_viewer", config.MAP_VIEWER / "serve.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            MAP_VIEWER_HANDLER = module.make_handler(
                config.ROOT.resolve(), MAP_BUNDLE, {}, "village_R01",
                shortcut_dir=config.RL / "shortcut-starts",
            )
        return MAP_VIEWER_HANDLER


def live_export():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{LIVE_PORT}/ai/race-export", timeout=2) as response:
            if response.status != 200:
                return None
            payload = json.loads(response.read(32 * 1024 * 1024 + 1))
            return payload if isinstance(payload, dict) and payload.get("format") == "kart-ai-live-trajectory-v1" \
                and isinstance(payload.get("ticks"), list) and len(payload["ticks"]) > 0 else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def live_status():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{LIVE_PORT}/ai/status", timeout=1) as response:
            data = json.loads(response.read(1024 * 1024))
            race = data.get("race") if isinstance(data, dict) else None
            available = bool(data.get("available") and isinstance(race, dict) and isinstance(race.get("ticks"), int)
                             and race["ticks"] > 0)
            return {**data, "available": available} if isinstance(data, dict) else {"available": False}
    except (OSError, ValueError, urllib.error.URLError):
        return {"available": False}


def live_export_filename(data):
    race = data.get("race") if isinstance(data, dict) else None
    race = race if isinstance(race, dict) else {}
    kart = race.get("kart") if isinstance(race.get("kart"), dict) else {}
    pet = race.get("flyingPet") if isinstance(race.get("flyingPet"), dict) else {}

    def safe_part(value, fallback):
        part = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "")).strip("_-")
        return part or fallback

    track = safe_part(race.get("trackId"), "unknown-map")
    try:
        race_tag = race_options.tag(race.get("mode"), race.get("speedVersion"), race.get("speedTier"), race.get("build"))
    except ValueError:
        race_tag = ""
    kart_id = safe_part(kart.get("itemId", 0), "0")
    timing = data.get("timing") if isinstance(data, dict) else None
    timing = timing if isinstance(timing, dict) else {}
    try:
        race_ms = float(race.get("raceMs"))
        if isinstance(data, dict) and data.get("source") == "training-model":
            tick_ms = float(timing.get("tickMs", race.get("tickMs", 0)) or 0)
            if math.isfinite(tick_ms) and tick_ms > 0:
                race_ms += tick_ms
        seconds = race_ms / 1000
    except (TypeError, ValueError):
        seconds = 0
    time_part = f"{seconds:.3f}" if math.isfinite(seconds) and seconds >= 0 else "unknown-time"
    pet_id = pet.get("itemId")
    pet_part = f"Pet{safe_part(pet_id, 'unknown')}" if pet.get("equipped") and pet_id is not None else \
        "Fly" if pet.get("equipped") else "NoFly"
    try:
        repeat = int(timing.get("repeat", race.get("repeat", frequency.DEFAULT_REPEAT)))
    except (TypeError, ValueError):
        repeat = frequency.DEFAULT_REPEAT
    return f"{track}_k{kart_id}_{pet_part}_{time_part}{race_tag.replace('-', '_')}{frequency.tag(repeat, '_')}.json"


def model_export(name, which):
    """Download a checkpoint already synced to the hub, without changing the training job."""
    if which not in ("best", "last", "best_lora", "last_lora"):
        raise ValueError("최고 기록 모델, 마지막 모델 또는 LoRA 어댑터 가중치를 선택해 주세요.")
    jobs = hub_data()["jobs"]
    if not farm.NAME.fullmatch(name) or name in (".", "..") or name not in jobs:
        raise FileNotFoundError("해당 학습 작업을 찾을 수 없습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    job = jobs[name]
    path = model_store.weight_path(name, f"{which}.pt", job=job, runs_dir=farm.RUNS)
    resolved_path = path.resolve()
    allowed_roots = [farm.RUNS.resolve(), model_store.current_models_root().resolve()]
    if not any(resolved_path.is_relative_to(root) for root in allowed_roots):
        raise FileNotFoundError("이 작업의 모델이 없습니다.")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError("이 모델은 아직 저장되지 않았거나 제어 노드로 동기화되지 않았습니다. 잠시 후 다시 시도해 주세요.") from None
    meta = model_store.parse_job_meta(job)
    imported = job.get("imported", {})
    track = re.sub(r"[^A-Za-z0-9_-]", "_", newmap.option(job, "--map", "village_R01"))
    races = newmap.races(name)
    base_which = "best" if which.startswith("best") else "last"
    seconds = None
    if base_which == "best":
        # The displayed RACE time is rounded; best= retains the full recorded precision.
        log = model_store.output_path(name, "log.txt", job=job, runs_dir=farm.RUNS)
        exact = re.findall(r"\|\s*best=([\d.]+)(?=\s|$)", log.read_text("utf-8", "replace")) if log.exists() else []
        times = [float(value) for value in exact]
        times += [value for _, outcome, value in races if outcome == "finished"] if not times else []
        seconds = min((value for value in times if math.isfinite(value) and value > 0), default=None)
    elif races and races[-1][1] == "finished":
        seconds = races[-1][2]
    if imported.get("which") == which:
        seconds = imported.get("seconds")
    score = f"{seconds:.3f}" if seconds is not None and math.isfinite(seconds) and seconds > 0 else \
        "unfinished" if base_which == "last" and races else "unknown"
    repeat = job_repeat(job)
    race = job_race(job)
    if which in ("best_lora", "last_lora"):
        rank = meta.get("lora_rank") or 16
        return data, f"{name}-{meta['arch']}-r{rank}-{which}-{score}.pt"
    if meta["train_mode"] == "base":
        return data, f"{name}-{meta['arch']}-base-{which}-{score}.pt"
    return data, f"{track}-k{newmap.kart_of(job)}{race_options.tag(*race)}{frequency.tag(repeat)}-{which}-{score}.pt"


class KeysExportBusy(Exception):
    """Another fingering export is still driving its race."""


def keys_export(name):
    """Drive one task's best model once and return that race as the per-tick key file ("指法 JSON").

    It is the same faithful single-kart race as the best-score replay, written in the format the offline
    driving page exports and replays; the training job and its checkpoints are only read.
    """
    if not isinstance(name, str):
        raise ValueError("학습 작업을 선택해 주세요.")
    model, _ = model_export(name, "best")
    row = next((candidate for candidate in jobs(hub_data()) if candidate["name"] == name), None)
    if row is None:
        raise FileNotFoundError("해당 학습 작업을 찾을 수 없습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    if not KEYS_LOCK.acquire(blocking=False):
        raise KeysExportBusy("다른 키 입력 파일이 생성 중입니다. 완료된 후 다시 시도해 주세요.")
    try:
        seconds = job_best_seconds(row)
        raw_job = hub_data()["jobs"].get(name)
        cached_fg = model_store.output_path(name, "best_fingering.json", job=raw_job, runs_dir=farm.RUNS)
        if cached_fg.is_file() and not _arch_supports_live_driver(row.get("arch", "mlp_82")):
            data = json.loads(cached_fg.read_text("utf-8"))
        else:
            try:
                laps = int(newmap.find_map(row["map"], trainable=False).get("laps") or 2)
            except SystemExit as error:  # newmap reports an unknown map the command-line way
                raise ValueError(str(error)) from None
            track_name = next((item.get("name", row["map"]) for item in newmap.maps()
                               if item["track"].lower() == row["map"].lower()), row["map"])
            config.LOCAL.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="job-keys-", dir=config.LOCAL) as scratch:
                scratch = Path(scratch)
                snapshot, driver, output = scratch / "best.pt", scratch / "driver.json", scratch / "keys.json"
                snapshot.write_bytes(model)  # a copy: training may replace the file meanwhile
                if not _arch_supports_live_driver(row.get("arch", "mlp_82")):
                    race_cmd = [
                        sys.executable, "-X", "utf8", "-u", str(HERE / "train.py"),
                        "--map", row["map"], "--kart", str(row["kart"]), "--race", "--init", str(snapshot),
                        "--repeat", str(row.get("repeat") or frequency.DEFAULT_REPEAT),
                        "--trajectory", str(output), *race_options.cli_args(*row_race(row)),
                    ]
                    arch = str(row.get("arch") or "").strip()
                    if arch:
                        race_cmd.extend(["--arch", arch])
                    if isinstance(raw_job, dict) and isinstance(raw_job.get("args"), list):
                        mrt = newmap.option(raw_job, "--min-repress-ticks", "")
                        if mrt != "":
                            race_cmd.extend(["--min-repress-ticks", str(mrt)])
                    done = subprocess.run(race_cmd, cwd=HERE, capture_output=True, text=True,
                                          encoding="utf-8", errors="replace", timeout=600)
                else:
                    export_task_driver(snapshot, driver, row["map"], track_name, laps, row["kart"], name,
                                       seconds if seconds is not None else 0.0, row_race(row), job=raw_job)
                    done = subprocess.run([
                        sys.executable, "-X", "utf8", "-u", str(config.BENCH / "race_probe.py"),
                        "--driver", str(driver), "--out", str(scratch / "race.json"), "--seconds", f"{JOB_REPLAY_SECONDS:g}",
                        "--racers", "1", "--no-collisions", "--no-slipstream", "--no-catchup", "--faithful",
                        "--trajectory", str(output),
                    ], cwd=config.BENCH, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
                if done.returncode != 0 or not output.is_file():
                    detail = (done.stdout + done.stderr).strip()[-1200:]
                    raise RuntimeError("키 입력 파일 생성에 실패했습니다." + (f"\n{detail}" if detail else ""))
                data = json.loads(output.read_text("utf-8"))
    finally:
        KEYS_LOCK.release()
    race = data.get("race") if isinstance(data, dict) else None
    # The file names the game's track: a virtual training map (air walls) is exported as the track it is built on.
    if not isinstance(race, dict) or not fingering.is_fingering(data) \
            or str(race.get("trackId", "")).lower() != newmap.virtual_walls.base_track(row["map"]).lower():
        raise RuntimeError("생성된 키 입력 파일 형식이 올바르지 않아 내보내지 않았습니다.")
    problems = fingering.standard_problems(data)
    if problems:  # never hand out a file the game's AI 榜 or another tool of this repository would refuse
        raise RuntimeError("생성된 키 입력이 표준 규격에 맞지 않아 내보내지 않았습니다: " + "; ".join(problems))
    if race.get("state") != "finished":
        raise ValueError("최고 기록 모델이 이번 주행을 완주하지 못해 키 입력을 내보내지 않았습니다. 먼저 '성적 분석'에서 리플레이를 생성해 원인을 확인해 보세요.")
    data["model"] = {**(data.get("model") if isinstance(data.get("model"), dict) else {}),
                     "job": name, "checkpoint": "best.pt", "checkpointSha256": hashlib.sha256(model).hexdigest(),
                     "trainingSeconds": seconds}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), live_export_filename(data)


def fingering_file(payload, mode):
    """指法标准 for one uploaded file: a report (mode check), or the standard / slimmed file to download.

    A file recorded with the automatic dual booster (自动双喷) gets the booster-key taps written into it before it is
    handed out: the game's AI 榜 turns 自动双喷 off, and without the taps the kart leaves the line there.

    Returns (JSON-able report, None, None) for check, else (file bytes, download name, what was done to the file)."""
    if not payload or len(payload) > 32 * 1024 * 1024:
        raise ValueError("키 입력 파일이 비어 있거나 32MB를 초과합니다.")
    try:
        source = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, ValueError):
        raise ValueError("유효한 UTF-8 JSON 파일이 아닙니다.") from None
    if mode == "check":
        report = fingering.describe(source, len(payload))
        if report.get("standard"):
            # The size of the slimmed file; the few taps a file recorded with 自动双喷 still gets do not change it.
            sized = {**source, "race": {**source["race"], "dualBoostAuto": False}}
            report["coreBytes"] = len(fingering.encode(fingering.core(sized)))
        return report, None, None
    if not fingering.is_fingering(source):
        raise ValueError("키 입력 JSON(kart-ai-live-trajectory-v1) 파일을 선택해 주세요.")
    standard, note = fingering.upgrade(source), ""
    if fingering.dual_boost_auto(standard):
        try:
            standard, summary = fingering_sim.dual_boost_taps(standard)
        except RuntimeError as error:
            raise ValueError(str(error)) from None
        note = fingering_sim.taps_text(summary)
    stem = Path(live_export_filename(standard)).stem  # named like the export it came from (track, kart, time)
    result = standard if mode == "standard" else fingering.core(standard)
    return fingering.encode(result), f"{stem}-{'표준' if mode == 'standard' else '경량'}.json", note


def ksv_node():
    bundled = config.TOOLS / "node" / ("node.exe" if os.name == "nt" else "node")
    return str(bundled) if bundled.is_file() else shutil.which("node")


def ksv_host(track, folder, kart=None):
    if not isinstance(track, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", track):
        raise ValueError("키 입력 파일의 트랙 번호가 올바르지 않습니다.")
    hosts = sorted(path for path in Path(folder).glob(f"{track}_*.ksv")
                   if re.fullmatch(re.escape(track) + r"_\d+\.ksv", path.name))
    if not hosts:
        raise FileNotFoundError(f"게임 내에 '{track}' 트랙의 타임어택 기록이 아직 없습니다. 먼저 게임에서 이 트랙을 한 번 완주한 뒤 다시 변환해 주세요.")
    if kart is not None:
        node = ksv_node()
        if not node:
            raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행해 주세요.")
        for host in hosts:
            info = subprocess.run([node, "ksv-info.mjs", str(host), track], cwd=newmap.CLIENT, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=30)
            if not info.returncode and ksv_equipment_kart(info.stdout) == kart:
                return host
        raise ValueError("이 트랙에 같은 카트의 공식 리플레이가 없습니다. 먼저 게임에서 이 카트로 해당 트랙 타임어택을 한 번 완주해 주세요.")
    return hosts[0]


def install_ksv(data, target):
    target = Path(target)
    backup = target.with_name(target.name + ".backup")
    if backup.exists() and newmap.digest(backup) != newmap.digest(target):
        backup = target.with_name(f"{target.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}")
    if not backup.exists():
        shutil.copyfile(target, backup)
    if newmap.digest(backup) != newmap.digest(target):
        raise RuntimeError("원본 리플레이 백업 검증에 실패해 플레이어 데이터를 변경하지 않았습니다.")
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_bytes(data)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
            raise RuntimeError("새 리플레이 쓰기 검증에 실패해 플레이어 데이터를 변경하지 않았습니다.")
        temporary.replace(target)
        if newmap.digest(target) != hashlib.sha256(data).hexdigest():
            raise RuntimeError("설치 후 검증에 실패했습니다. 같은 폴더의 .backup 파일로 원본 리플레이를 복원해 주세요.")
    finally:
        temporary.unlink(missing_ok=True)
    return backup


def ksv_equipment_kart(output):
    match = re.search(r"^equipment\s+(\{.*\})\s*$", output, re.MULTILINE)
    if not match:
        return None
    try:
        equipment = json.loads(match.group(1))
    except ValueError:
        return None
    kart = equipment.get("kart") if isinstance(equipment, dict) else None
    return kart if isinstance(kart, int) and not isinstance(kart, bool) else None


def ksv_graft(drive, host, output, track, kart):
    node = ksv_node()
    if not node:
        raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행해 주세요.")
    info = subprocess.run([node, "ksv-info.mjs", str(host), track], cwd=newmap.CLIENT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=30)
    if info.returncode or ksv_equipment_kart(info.stdout) != kart:
        raise ValueError("이 트랙의 공식 리플레이가 같은 카트가 아닙니다. 먼저 게임에서 이 카트로 해당 트랙 타임어택을 한 번 완주해 주세요.")
    graft = subprocess.run([node, "ksv-graft.mjs", str(drive), str(host), str(output), track], cwd=newmap.CLIENT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if graft.returncode or not output.is_file() or "drive kept: true" not in graft.stdout:
        raise RuntimeError("리플레이 무결성 검증을 통과하지 못해 KSV를 생성하지 않았습니다.")
    info = subprocess.run([node, "ksv-info.mjs", str(output), track], cwd=newmap.CLIENT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=30)
    seconds = re.search(r"\btime=([\d.]+) s", info.stdout)
    if info.returncode or not seconds or ksv_equipment_kart(info.stdout) != kart:
        raise RuntimeError("생성된 KSV를 다시 읽을 수 없어 파일을 설치하지 않았습니다.")
    return output.read_bytes(), host.name, f"트랙 {track}, 카트 {kart}, 리플레이 기록 {seconds[1]}초."


def best_ksv_source(name):
    if not isinstance(name, str):
        raise ValueError("학습 작업을 선택해 주세요.")
    model, filename = model_export(name, "best")
    job = hub_data()["jobs"][name]
    track, kart = newmap.option(job, "--map", "village_R01"), newmap.kart_of(job)
    host = ksv_host(track, newmap.player_folder(), kart)
    return model, filename, job, track, kart, host


def best_ksv_export(task, name, source):
    if not KSV_LOCK.acquire(blocking=False):
        return {"ok": False, "text": "다른 KSV가 제작 중입니다. 완료된 후 다시 시도해 주세요."}
    try:
        model, _, job, track, kart, host = source
        with tempfile.TemporaryDirectory(prefix="kart-best-ksv-") as scratch_name:
            scratch = Path(scratch_name)
            checkpoint, drive = scratch / "best.pt", None
            checkpoint.write_bytes(model)
            repeat = newmap.repeat_of(job)
            race = job_race(job)
            for path, _, ms in sorted(newmap.replays(kart, track, repeat=repeat, race=race), key=lambda row: row[2]):
                saved_model = newmap.GHOSTS / f"{name}-{ms / 1000:.3f}s.pt"
                rules = path.with_suffix(".rules.json")
                if not saved_model.is_file() or hashlib.sha256(saved_model.read_bytes()).digest() != hashlib.sha256(model).digest():
                    continue
                try:
                    metadata = json.loads(rules.read_text("utf-8")) if rules.is_file() else {}
                except (OSError, ValueError):
                    continue
                if metadata.get("source") == name and metadata.get("rules") == newmap.RULES and not metadata.get("diagnostic") \
                        and metadata.get("repeat", repeat) == repeat:
                    drive = path
                    break
            if drive is None:
                drive = scratch / "drive.ksv"
                command = [sys.executable, "-X", "utf8", str(HERE / "train.py"), "--race", "--races", "1",
                           "--map", track, "--kart", str(kart), "--init", str(checkpoint), "--name", str(scratch / "race"),
                           "--ksv", str(drive), "--ksv-look", str(host), "--device", "cpu", "--torch-threads", "1",
                           "--inference-threads", "1", "--repeat", newmap.option(job, "--repeat", "2"),
                           *race_options.cli_args(*race)]
                for flag in ("--equal-branch-progress", "--no-finish-drift-guard"):
                    if flag in job.get("args", []):
                        command.append(flag)
                if isinstance(job.get("args"), list):
                    for opt in ("--arch", "--min-repress-ticks"):
                        val = newmap.option(job, opt, "")
                        if val != "":
                            command.extend([opt, str(val)])
                node = ksv_node()
                if not node:
                    raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행해 주세요.")
                env = {**os.environ, "PATH": str(Path(node).parent) + os.pathsep + os.environ.get("PATH", ""),
                       "PYTHONIOENCODING": "utf-8", "KART_EVAL_SECONDS": "300", "KART_KSV_PARTIAL": "0"}
                result = subprocess.run(command, cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                                        errors="replace", timeout=600, env=env)
                if result.returncode or "deterministic: outcome=finished" not in result.stdout or not drive.is_file():
                    raise RuntimeError("최고 기록 모델이 이번에 리플레이를 끝까지 생성하지 못해 플레이어 데이터를 변경하지 않았습니다. 먼저 작업 행의 '리플레이 · 최고 모델'에서 원인을 확인해 보세요.")
            data, filename, details = ksv_graft(drive, host, scratch / "game.ksv", track, kart)
        with LOCK:
            KSV_RESULTS[task["id"]] = (data, filename)
            for old in list(KSV_RESULTS)[:-6]:
                del KSV_RESULTS[old]
            task["download"] = "/api/ksv-best-download?id=" + task["id"]
        return {"ok": True, "text": f"{name}: 최고 기록 모델 KSV가 준비되었습니다. {details}파일 기록은 리플레이 기준이며 학습 중 표시된 기록과 약간 다를 수 있습니다."}
    except subprocess.TimeoutExpired:
        return {"ok": False, "text": "최고 기록 모델 리플레이 제작 시간이 초과되어 플레이어 데이터를 변경하지 않았습니다. 잠시 후 다시 시도해 주세요."}
    finally:
        KSV_LOCK.release()


def ksv_convert(payload, install=False):
    """Convert one public trajectory JSON and optionally install it beside the game's recording."""
    if not payload or len(payload) > 32 * 1024 * 1024:
        raise ValueError("키 입력 파일이 비어 있거나 32MB를 초과합니다.")
    try:
        source = json.loads(payload.decode("utf-8-sig"))
    except (UnicodeError, ValueError):
        raise ValueError("유효한 UTF-8 JSON 파일이 아닙니다.") from None
    if not isinstance(source, dict) or source.get("format") != "kart-ai-live-trajectory-v1":
        raise ValueError("AI 키 입력 또는 직접 주행한 로컬 리플레이 JSON 파일을 선택해 주세요.")
    race = source.get("race") if isinstance(source.get("race"), dict) else {}
    track = race.get("trackId", "")
    kart = race.get("kart", {}).get("itemId") if isinstance(race.get("kart"), dict) else None
    if isinstance(kart, bool) or not isinstance(kart, int) or kart < 0:
        raise ValueError("키 입력 파일의 카트 번호가 올바르지 않습니다.")
    folder = newmap.player_folder()
    host = ksv_host(track, folder, kart)
    node = ksv_node()
    if not node:
        raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행한 뒤 시도해 주세요.")
    client, bench = newmap.CLIENT, config.BENCH
    with tempfile.TemporaryDirectory(prefix="kart-ksv-") as scratch_name:
            scratch = Path(scratch_name)
            source_path, drive_path, output_path = scratch / "trajectory.json", scratch / "drive.ksv", scratch / "result.ksv"
            source_path.write_bytes(payload)
            sources = ["trajectory-to-ksv.ts", "kartenv.ts", "ksv.ts", "kart-profile.ts", "kart-build.ts", "route-shortcuts.ts",
                       "stationary-roads.ts", "rail-config.ts", "action-space.ts", "finish-context.ts",
                       "obstacle-scene.ts", "virtual-walls.mjs"]
            for name in sources:
                source_file, target_file = bench / name, client / name
                if not source_file.is_file():
                    raise FileNotFoundError(f"변환 프로그램에 필요한 파일이 누락되었습니다: {source_file.name}")
                if not target_file.exists() or target_file.read_bytes() != source_file.read_bytes():
                    shutil.copyfile(source_file, target_file)
            trajectory_source, trajectory_target = config.LIVE / "live-trajectory.ts", client / "live-trajectory.ts"
            if not trajectory_target.exists() or trajectory_target.read_bytes() != trajectory_source.read_bytes():
                shutil.copyfile(trajectory_source, trajectory_target)
            build = subprocess.run([node, "esbuild-bench.mjs", "trajectory-to-ksv.ts", "trajectory-to-ksv.mjs"], cwd=client,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if build.returncode:
                raise RuntimeError("KSV 변환 프로그램 준비에 실패했습니다. 설치 프로그램을 다시 실행한 뒤 시도해 주세요.")
            convert = subprocess.run([node, "trajectory-to-ksv.mjs", str(source_path), str(host), f"{track}-track.1s", str(drive_path)],
                                     cwd=client, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if convert.returncode or not drive_path.is_file():
                raise ValueError((convert.stderr or convert.stdout).strip()[-600:] or "키 입력으로 이 트랙을 완주하지 못해 KSV를 생성하지 않았습니다.")
            data, filename, details = ksv_graft(drive_path, host, output_path, track, kart)
            if install:
                install_ksv(data, folder / filename)
            return data, filename, details


def listening(port):
    with socket.socket() as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def running_panel_state(port):
    """Return ready, stale, legacy, foreign or unknown for a panel port."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/panel-health", timeout=2) as response:
            health = json.load(response)
    except urllib.error.HTTPError as error:
        return "legacy" if error.code == 404 else "unknown"
    except (OSError, ValueError, urllib.error.URLError):
        return "unknown"
    if health.get("application") != config.PANEL_APPLICATION:
        return "foreign"
    if health.get("contract") != config.PANEL_CONTRACT:
        return "stale"
    return "ready"


def _command_matches_panel(command, port):
    text = str(command or "").replace("\\", "/").lower()
    script = str(HERE / "panel.py").replace("\\", "/").lower()
    relative = str((HERE / "panel.py").relative_to(config.ROOT)).replace("\\", "/").lower()
    if script not in text and relative not in text:
        return False
    # The launchers start the panel without --port: that one listens on the default port.
    named = re.search(r"--port\s+(\d+)(?:\s|$)", text)
    return int(named[1]) == int(port) if named else int(port) == DEFAULT_PORT


def _command_matches_live(command, port):
    text = str(command or "").replace("\\", "/").lower()
    scripts = [str(config.LIVE / name).replace("\\", "/").lower() for name in ("serve-live.py", "live.py")]
    return any(script in text for script in scripts) \
        and re.search(rf"--port\s+{int(port)}(?:\s|$)", text) is not None


def _listener_processes(port):
    """Return the listener and its parent, when their command lines are readable."""
    if os.name == "nt":
        script = (
            f"$c = Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1; "
            "if ($c) { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $c.OwningProcess); "
            "$q = if ($p) { Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p.ParentProcessId) }; "
            "@($p, $q) | Where-Object { $_ } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress }"
        )
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8)
        except (OSError, subprocess.SubprocessError):
            return []
        if result.returncode != 0 or not result.stdout.strip():
            return []
        try:
            items = json.loads(result.stdout)
        except ValueError:
            return []
        items = [items] if isinstance(items, dict) else items
        return [{"pid": int(item["ProcessId"]), "parent": int(item.get("ParentProcessId") or 0),
                 "command": item.get("CommandLine") or ""} for item in items if item.get("ProcessId")]

    lsof = shutil.which("lsof")
    if not lsof:
        return []
    try:
        result = subprocess.run([lsof, "-nP", f"-iTCP:{int(port)}", "-sTCP:LISTEN", "-t"],
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    processes = []
    for pid in (line.strip() for line in result.stdout.splitlines() if line.strip().isdigit()):
        try:
            ps = subprocess.run(["ps", "-p", pid, "-o", "ppid=,command="],
                                capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            continue
        parts = ps.stdout.strip().split(None, 1)
        if len(parts) == 2:
            processes.append({"pid": int(pid), "parent": int(parts[0]), "command": parts[1]})
    return processes


def stop_stale_panel(port):
    """Stop only a panel whose command line points at this checkout and port."""
    targets = []
    for process in _listener_processes(port):
        if process["pid"] not in targets and _command_matches_panel(process["command"], port):
            targets.append(process["pid"])
    targets = [pid for pid in targets if pid > 4 and pid != os.getpid()]
    if not targets:
        return False
    for pid in targets:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=5)
            else:
                os.kill(pid, 15)
        except (OSError, subprocess.SubprocessError):
            pass
    for _ in range(40):
        if not listening(port):
            return True
        time.sleep(0.25)
    return False


def stop_live():
    """Stop only this checkout's offline-driving listener, never a foreign program on the same port."""
    targets = []
    for process in _listener_processes(LIVE_PORT):
        if process["pid"] not in targets and _command_matches_live(process["command"], LIVE_PORT):
            targets.append(process["pid"])
    targets = [pid for pid in targets if pid > 4 and pid != os.getpid()]
    if not targets:
        if not listening(LIVE_PORT):
            return {"ok": True, "text": "오프라인 주행이 실행 중이 아닙니다."}
        return {"ok": False, "text": "오프라인 주행 포트가 다른 프로그램에서 사용 중이며 본 프로젝트 서비스인지 확인할 수 없어 종료하지 않았습니다."}
    for pid in targets:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=5)
            else:
                os.kill(pid, signal.SIGTERM)
        except (OSError, subprocess.SubprocessError):
            pass
    for _ in range(40):
        if not listening(LIVE_PORT):
            return {"ok": True, "text": "오프라인 주행이 종료되었습니다."}
        time.sleep(0.25)
    return {"ok": False, "text": "오프라인 주행이 10초 내에 종료되지 않았습니다. 잠시 후 다시 시도해 주세요."}


def live_control(action):
    if action == "live-stop":
        return stop_live()
    stopped = stop_live()
    if not stopped["ok"]:
        return stopped
    result = launch("live")
    if result.get("ok"):
        result["text"] = "오프라인 주행을 다시 시작했습니다. 최신 AI 드라이버를 새로 불러옵니다. " + result["text"]
    return result


def panel_assets_ready(port):
    """A running panel from before the asset split lacks these routes."""
    for path in ("/panel.css", "/panel.js"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as response:
                if response.status != 200 or not response.read(1):
                    return False
        except (OSError, ValueError, urllib.error.URLError):
            return False
    return True


def _environment_hub_home():
    try:
        import panel_services
        return panel_services.admin({"cmd": "workers"}).get("home", "")
    except Exception:
        return ""


def _environment_worker_online():
    try:
        record = hub_data().get("workers", {}).get(socket.gethostname(), {})
        return time.time() - record.get("seen", 0) < SILENT and bool(record.get("approved"))
    except Exception:
        return False


def _environment_service_probe(port):
    worker_port = WORKER_DASHBOARD_PORT
    paths = {worker_port: "/health", LIVE_PORT: "/ai/ping"}
    path = paths.get(port)
    if not path:
        return ""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1) as response:
            body = response.read(4096).decode("utf-8", "replace")
            if port == worker_port and response.status == 200 and body.strip() == "ok":
                return "로컬 워커 상태 페이지가 사용 중"
            if port == LIVE_PORT and response.status == 200 and '"server"' in body and "kart-ai-live" in body:
                return "본 프로젝트 오프라인 주행이 사용 중"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    return ""


def _environment_setup_output():
    try:
        result = subprocess.run([sys.executable, str(config.WEBCLONE / "setup_env.py"), "--check"], cwd=config.ROOT,
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"읽을 수 없음: {error}"


def _run_environment_check():
    global ENVIRONMENT_STARTED
    try:
        result = environment_check.collect(config.ROOT, setup_env, listening, _environment_hub_home,
                                           _environment_worker_online, setup_output=_environment_setup_output(),
                                           service_probe=_environment_service_probe,
                                           ports=(farm.PORT, WORKER_DASHBOARD_PORT, LIVE_PORT))
        with ENVIRONMENT_LOCK:
            ENVIRONMENT_STATUS.update(state="ready", items=result["items"], setup=result["setup"], updated=result["updated"])
    except Exception as error:
        with ENVIRONMENT_LOCK:
            ENVIRONMENT_STATUS.update(state="ready", items=[{"name": "환경 점검", "status": "warn",
                "detail": f"읽을 수 없음: {error}", "fix": False}], setup="", updated=time.time())
    finally:
        ENVIRONMENT_STARTED = time.time()


def environment_status():
    global ENVIRONMENT_STARTED
    with ENVIRONMENT_LOCK:
        status = dict(ENVIRONMENT_STATUS)
        age = time.time() - float(status.get("updated", 0) or 0)
        running = status.get("state") == "checking"
    if running:
        return status
    if status.get("state") == "ready" and age < 60:
        return status
    with ENVIRONMENT_LOCK:
        if ENVIRONMENT_STATUS.get("state") != "checking":
            ENVIRONMENT_STATUS["state"] = "checking"
            threading.Thread(target=_run_environment_check, daemon=True, name="panel-environment-check").start()
        return dict(ENVIRONMENT_STATUS)


# Port probes wait for a refused connection on Windows. Keep the last result
# for a few seconds and refresh it in the background so overview never waits.
PROBES = ThreadPoolExecutor(max_workers=4, thread_name_prefix="panel-probe")
PORT_PROBE_TTL = 3.0
PORT_STATUS, PORT_STATUS_LOCK = {}, threading.Lock()
LIVE_STATUS = {"value": {"available": False}, "checked": 0.0, "future": None}
LIVE_STATUS_LOCK = threading.Lock()
DRIVER_INVENTORY = {"version": None, "value": [], "future": None}
DRIVER_INVENTORY_LOCK = threading.Lock()


def _port_probe_done(port, future):
    try:
        value = bool(future.result())
    except Exception:
        value = False
    with PORT_STATUS_LOCK:
        entry = PORT_STATUS.setdefault(port, {"value": False, "checked": 0.0, "future": None})
        entry.update(value=value, checked=time.monotonic(), future=None)


def port_status(port):
    """Return the latest port result and schedule a refresh when it expires."""
    now = time.monotonic()
    future = None
    with PORT_STATUS_LOCK:
        entry = PORT_STATUS.setdefault(port, {"value": False, "checked": 0.0, "future": None})
        if now - entry["checked"] >= PORT_PROBE_TTL and entry["future"] is None:
            future = PROBES.submit(listening, port)
            entry["future"] = future
        value = entry["value"]
    if future is not None:
        future.add_done_callback(lambda done, checked_port=port: _port_probe_done(checked_port, done))
    return value


def cached_live_status(live):
    """Read the live page status in the background; its endpoint can be slow while loading."""
    if not live:
        return {"available": False}
    now = time.monotonic()
    future = None
    with LIVE_STATUS_LOCK:
        if now - LIVE_STATUS["checked"] >= PORT_PROBE_TTL and LIVE_STATUS["future"] is None:
            future = PROBES.submit(live_status)
            LIVE_STATUS["future"] = future
        value = LIVE_STATUS["value"]
    if future is not None:
        def done(result):
            try:
                status = result.result()
            except Exception:
                status = {"available": False}
            with LIVE_STATUS_LOCK:
                LIVE_STATUS.update(value=status, checked=time.monotonic(), future=None)
        future.add_done_callback(done)
    return value


def lan_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))  # sends nothing: it only picks the network card that faces the LAN
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def stamp(path):
    key = str(path)
    now = time.monotonic()
    future = None
    with STAMP_LOCK:
        hit = STAMP_CACHE.get(key)
        if hit and now - hit[0] < STAMP_TTL:
            return hit[1]
        if hit and key not in STAMP_FUTURES:
            future = PROBES.submit(_read_stamp, path)
            STAMP_FUTURES[key] = future
    if future is not None:
        def done(result, expected=future, cache_key=key):
            try:
                value = result.result()
            except OSError:
                value = None
            with STAMP_LOCK:
                if STAMP_FUTURES.get(cache_key) is expected:
                    STAMP_CACHE[cache_key] = (time.monotonic(), value)
                    STAMP_FUTURES.pop(cache_key, None)

        future.add_done_callback(done)
        return hit[1]
    try:
        value = _read_stamp(path)
    except OSError:
        value = None
    with STAMP_LOCK:
        STAMP_CACHE[key] = (now, value)
    return value


def _read_stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def cached(key, version, make):
    """make() once per version of a file: logs and recordings are read again only after they changed."""
    with LOCK:
        hit = CACHE.get(key)
    if hit and hit[0] == version:
        return hit[1]
    value = make()
    with LOCK:
        CACHE[key] = (version, value)
    return value


def hub_data():
    path = farm.STATE / "hub.json"
    for _ in range(3):  # the hub may be in the middle of writing it
        try:
            data = json.loads(path.read_text("utf-8"))
            CACHE["hub"] = data
            return {**data, "jobs": {**data["jobs"], **model_import.imported_jobs(farm.STATE, farm.RUNS)}}
        except FileNotFoundError:
            break
        except (OSError, ValueError):
            time.sleep(0.05)
    data = CACHE.get("hub", {"workers": {}, "jobs": {}})
    return {**data, "jobs": {**data["jobs"], **model_import.imported_jobs(farm.STATE, farm.RUNS)}}


def tracks():
    return cached("maps", (stamp(newmap.MAPS), newmap.virtual_walls.stamp()),
                  lambda: [row for row in newmap.maps() if row["trainable"]])


def section_read_error(result):
    lines = (result.stderr or result.stdout).strip().splitlines()
    reason = next((line.strip() for line in lines if line.lstrip().startswith("Error:")), "알 수 없는 오류")
    return RuntimeError(f"트랙 위치 정보를 불러오지 못했습니다. 다시 시도해 주세요({reason})")


def track_sections(track):
    """Read-only course map, with ids and safe starts from the actual training environment."""
    row = next(row for row in tracks() if row["track"] == track)
    client, bench = newmap.CLIENT, HERE.parent / "bench"
    sources = ["action-space.ts", "finish-context.ts", "kart-profile.ts", "kart-build.ts", "flying-pet.ts", "kartenv.ts", "kartrl.ts", "foundation-sensors.ts",
               "route-shortcuts.ts",
               "stationary-roads.ts", "rail-config.ts", "track-sections.ts", "rho-extract.ts", "obstacle-scene.ts",
               "virtual-walls.mjs"]
    track_file = client / f"{newmap.virtual_walls.base_track(row['track'])}-track.1s"
    dependencies = [client / "src/resources/track-course-graph.ts", client / "src/resources/track-model-admission.ts",
                    client / "kart-profiles.json", config.SITE / "__p3553" / "resources"]
    version = (tuple(stamp(bench / name) for name in sources), stamp(track_file), tuple(stamp(p) for p in dependencies))

    def read():
        # Different browser tabs may ask at the same time; never bundle over a file another call is running.
        with SECTION_LOCK:
            import train
            train.ensure_kart_profiles()
            for name in sources:
                source, target = bench / name, client / name
                if not target.exists() or target.read_bytes() != source.read_bytes():
                    target.write_bytes(source.read_bytes())
            for entry in ("track-sections", "rho-extract"):
                bundle = client / f"{entry}.mjs"
                if bundle.exists() and bundle.stat().st_mtime_ns >= max(
                        p.stat().st_mtime_ns for p in [*(client / name for name in sources), *dependencies]):
                    continue
                result = subprocess.run(["node", "esbuild-bench.mjs", f"{entry}.ts", f"{entry}.mjs"], cwd=client,
                                        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
                if result.returncode:
                    raise RuntimeError("트랙 위치 지도 준비에 실패했습니다. 다시 시도해 주세요.")
            base_track = newmap.virtual_walls.base_track(track)
            if not track_file.exists():
                result = subprocess.run(["node", "rho-extract.mjs", base_track, "track.1s", track_file.name], cwd=client,
                                        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
                if result.returncode:
                    raise RuntimeError("트랙 파일을 읽지 못했습니다. 다시 시도해 주세요.")
            result = subprocess.run(["node", "track-sections.mjs", base_track, track_file.name, "practiceV1-param.xml"], cwd=client,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            if result.returncode:
                raise section_read_error(result)
            return json.loads(result.stdout)
    return cached(("sections", track), version, read)


def section_problem(track, settings):
    """Reject silent random-start fallback and numeric ranges that would do nothing."""
    start = settings.get("--start-section", -1)
    penalty = settings.get("--local-wall-penalty", 0)
    low, high = (settings.get(name, -1) for name in ("--local-section-start", "--local-section-end"))
    if start == low == high == -1 and penalty == 0:
        return None
    course = track_sections(track)
    by_id = {row["id"]: row for row in course["sections"]}
    for value in (start, low, high):
        if value != -1 and value not in by_id:
            return "선택한 트랙 위치가 존재하지 않습니다. 트랙 지도에서 다시 선택해 주세요."
    if start != -1 and by_id[start]["start"] is None:
        return "이 위치에서는 안전하게 중간 출발할 수 없습니다. 트랙 지도에서 다른 위치를 선택해 주세요."
    if low != -1 and high != -1 and low > high:
        return "페널티 구간의 시작 번호가 종료 번호보다 큽니다. 강조 표시된 구간을 확인한 뒤 다시 선택해 주세요."
    if penalty > 0 and (low == -1 or high == -1):
        return "트랙 지도에서 페널티 구간의 시작점과 종료점을 모두 선택해 주세요."
    return None


def kart_rarity():
    """Rarity level (0-7) per kart from the client itemTable's uniqueLevel; missing entries stay unknown."""
    if not KART_RARITY.is_file():
        return {}

    def read():
        try:
            rows = json.loads(KART_RARITY.read_text("utf-8")).get("rarity", {})
            return {str(key): value for key, value in rows.items()
                    if isinstance(value, int) and not isinstance(value, bool)}
        except (OSError, ValueError, AttributeError):
            return {}
    return cached("kart-rarity", stamp(KART_RARITY), read)


KART_BUILDS_RETRY = {"after": 0.0}
FLYING_PETS_RETRY = {"after": 0.0}


def flying_pets_file():
    """flying-pets.json next to the game client, exported on first use; None when unavailable."""
    path = newmap.CLIENT / "flying-pets.json"
    if time.monotonic() >= FLYING_PETS_RETRY["after"]:
        try:
            return flying_pet.ensure_catalog(newmap.CLIENT, config.BENCH)
        except (OSError, RuntimeError) as error:
            FLYING_PETS_RETRY["after"] = time.monotonic() + 600
            print(f"WARNING {error}", flush=True)
    return path if path.is_file() else None


def flying_pets():
    """Default no-pet entry (0) followed by all 126 real-physics flying pets."""
    fp_file = flying_pets_file()
    catalog_path = config.API / "api_shop_catalog.json"

    def read():
        rows = [{"id": 0, "name": "플라잉 펫 없음(기본)", "summary": "플라잉 펫 미착용, 카트 및 튜닝 기본 물리 유지", "stats": {}}]
        rows.extend(flying_pet.entries(newmap.CLIENT))
        return rows
    return cached("flying-pets", (stamp(fp_file) if fp_file else None, stamp(catalog_path), flying_pet.translation_stamp(newmap.CLIENT)), read)


def kart_builds_file():
    """kart-builds.json next to the game client, exported on first use; None when it cannot be made here."""
    path = newmap.CLIENT / "kart-builds.json"
    if time.monotonic() >= KART_BUILDS_RETRY["after"]:
        try:
            return kart_build.ensure_catalog(newmap.CLIENT, config.BENCH)
        except (OSError, RuntimeError) as error:
            # Every overview poll comes through here: say it once and try again in ten minutes.
            KART_BUILDS_RETRY["after"] = time.monotonic() + 600
            print(f"WARNING {error}", flush=True)
    return path if path.is_file() else None


def karts():
    """Karts that can actually be trained: those with bundled physics, plus the practice kart (itemId 0).

    Read from the same sources the offline garage uses. Cached by file stamp; the default entry is always first.
    ``grade`` is the catalog's engineGrade, the game's own generation marker. ``build`` says what the kart's
    garage lets it change (parts, strengthening, cube); a kart without it can only be trained stock.
    """
    catalog = config.API / "api_shop_catalog.json"
    data_dir = config.CLIENT / "src" / "physics" / "data"
    builds = kart_builds_file()

    def read():
        profiles = newmap.CLIENT / "kart-profiles.json"
        profile_data = json.loads(profiles.read_text("utf-8"))["profiles"] if profiles.is_file() else {}
        ready = set(profile_data) if profiles.is_file() else None
        # BodyParam imports (e.g. TW karts 51501) live in kart-profiles.json, not vehicle-physics-*.csv.
        physics = None
        if ready is None:
            physics = set()
            for path in data_dir.glob("vehicle-physics-*.csv"):
                with path.open(encoding="utf-8-sig") as handle:
                    next(handle, None)
                    for line in handle:
                        cols = line.strip().split(",")
                        if len(cols) >= 2 and cols[1] in ("4", "7"):
                            physics.add(cols[0])
        rarity = kart_rarity()
        rows = [{"id": 0, "name": "연습 카트 V1", "grade": profile_data.get("0", {}).get("engineGrade"),
                 "rarity": rarity.get("0")}]
        try:
            shop = json.loads(catalog.read_text("utf-8"))
            for item in shop.get("items", []):
                item_id = str(item.get("itemId"))
                if item.get("kind") == "kart" and (item_id in ready if ready is not None else item_id in physics):
                    row = {"id": item["itemId"], "name": item.get("name", f"카트 {item['itemId']}"),
                           "grade": item.get("engineGrade"), "type": item.get("kartType"),
                           "rarity": rarity.get(str(item["itemId"]))}
                    able = kart_build.kart_capability(newmap.CLIENT, row["id"], row["grade"], row["name"])
                    if able:
                        # Only what differs from "nothing special" goes to the page: 1500 rows travel together.
                        row["build"] = {key: value for key, value in able.items()
                                        if value and value != [False, False, False, False]}
                    rows.append(row)
        except (OSError, ValueError):
            pass
        return rows
    return cached("karts", (stamp(catalog), stamp(newmap.CLIENT / "kart-profiles.json"), stamp(builds) if builds else None,
                            stamp(KART_RARITY) if KART_RARITY.is_file() else None,
                            tuple(stamp(p) for p in data_dir.glob("vehicle-physics-*.csv"))), read)


def _vehicle_preview_index():
    index_path = VEHICLE_PREVIEWS / "index.json"
    if not index_path.is_file():
        return {}

    def read():
        try:
            data = json.loads(index_path.read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}
    return cached(("vehicle_preview_index", str(VEHICLE_PREVIEWS)), stamp(index_path), read)


def kart_image_path(name):
    """Resolve /kart-img/<id>.webp from KART_IMG first, else admin-ui vehicle-previews."""
    if not re.fullmatch(r"\d{1,6}\.webp", name):
        return None
    image = KART_IMG / name
    if image.is_file():
        return image
    filename = _vehicle_preview_index().get(f"catalog:3:{name[:-5]}")
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9._-]+\.webp", filename):
        return None
    root = VEHICLE_PREVIEWS.resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root or not candidate.is_file():
        return None
    return candidate


def race_tracks():
    """Every map the game races on, trainable or not: a track the game's track table gives no lap count is no race map."""
    return cached("races", (stamp(newmap.MAPS), newmap.virtual_walls.stamp()),
                  lambda: [row for row in newmap.maps()
                           if not any(blocker.startswith("no-lap-count") for blocker in row["blockers"])])


def static_version():
    catalog = config.API / "api_shop_catalog.json"
    profiles = newmap.CLIENT / "kart-profiles.json"
    physics = newmap.CLIENT / "src" / "physics" / "data"
    builds = kart_builds_file()
    pets_file = flying_pets_file()
    return hashlib.sha256(repr((stamp(newmap.MAPS), newmap.virtual_walls.stamp(), stamp(catalog), stamp(profiles),
                                stamp(builds) if builds else None,
                                stamp(pets_file) if pets_file else None,
                                flying_pet.translation_stamp(newmap.CLIENT),
                                stamp(KART_RARITY) if KART_RARITY.is_file() else None,
                                tuple((path.name, stamp(path)) for path in physics.glob("vehicle-physics-*.csv")))).encode()).hexdigest()[:16]


def static_catalog():
    version = static_version()
    rows = race_tracks()

    def notes(row):
        if not row.get("trainable"):
            return []
        # road-descriptor was a parser limitation this admission fixed, not a
        # track feature worth warning about on the tile.
        return [newmap.blocker_label(blocker) for blocker in row.get("relaxedBlockers", [])
                if blocker.split(":")[0] != "road-descriptor"]

    vw = newmap.virtual_walls
    vw_hash = getattr(vw, "content_hash", None)

    def virtual_meta(row):
        if not (row.get("virtual") or vw.is_virtual(row["track"])):
            return {}
        meta = {}
        wall_path = vw.path_for(row["track"])
        if wall_path is not None and wall_path.is_file():
            try:
                meta["virtualVersion"] = vw_hash(wall_path, 8) if callable(vw_hash) else hashlib.sha256(wall_path.read_bytes()).hexdigest()[:8]
            except OSError:
                pass
        if isinstance(row.get("wallCount"), int):
            meta["wallCount"] = row["wallCount"]
        return meta

    maps = [{"track": row["track"], "name": row.get("name", ""), "laps": row.get("laps"),
             "kind": newmap.KINDS.get(row.get("gameType"), row.get("gameType", "")),
             "trainable": bool(row.get("trainable")),
             "why": "" if row.get("trainable") else newmap.why_not(row),
             "notes": notes(row),
             **virtual_meta(row)} for row in rows]
    # The option tables of the 改装 editor (parts, cube functions, 迅 skills) come from the game's own library.
    raw_tables = kart_build.catalog(newmap.CLIENT).get("tables") or {}
    localized_tables = dict(raw_tables)
    if isinstance(raw_tables.get("skills"), list):
        localized_tables["skills"] = [
            {**item, "label": kart_build.SKILL_NAMES.get(int(item["id"]), item.get("label", ""))}
            if isinstance(item, dict) and item.get("id") is not None else item
            for item in raw_tables["skills"]
        ]
    if isinstance(raw_tables.get("cube"), list):
        localized_tables["cube"] = [
            {**item, "label": kart_build.CUBE_NAMES.get(int(item["function"]), item.get("label", ""))}
            if isinstance(item, dict) and item.get("function") is not None else item
            for item in raw_tables["cube"]
        ]
    return {"version": version, "maps": maps, "karts": karts(),
            "builds": localized_tables,
            "flyingPets": flying_pets(),
            "backbones": model_registry.list_backbones(),
            "buildPresets": cohort_builder.list_build_presets(),
            "modelsRoot": "models"}



PANEL_SETTINGS_PATH = config.LOCAL / "panel-settings.json"
DEFAULT_PROGRESS_INTERVAL_MS = 1000
MIN_PROGRESS_INTERVAL_MS = 100
MAX_PROGRESS_INTERVAL_MS = 60000


def _validate_progress_interval_ms(raw, *, strict: bool = False) -> int:
    try:
        if isinstance(raw, bool):
            raise ValueError("bool")
        value = int(round(float(raw)))
    except (TypeError, ValueError):
        if strict:
            raise ValueError(f"갱신 간격은 {MIN_PROGRESS_INTERVAL_MS}~{MAX_PROGRESS_INTERVAL_MS}ms 사이의 숫자여야 합니다.")
        return DEFAULT_PROGRESS_INTERVAL_MS
    if strict and not (MIN_PROGRESS_INTERVAL_MS <= value <= MAX_PROGRESS_INTERVAL_MS):
        raise ValueError(f"갱신 간격은 {MIN_PROGRESS_INTERVAL_MS}~{MAX_PROGRESS_INTERVAL_MS}ms 범위여야 합니다.")
    return max(MIN_PROGRESS_INTERVAL_MS, min(MAX_PROGRESS_INTERVAL_MS, value))


def load_panel_settings() -> dict:
    try:
        data = json.loads(PANEL_SETTINGS_PATH.read_text("utf-8"))
        if isinstance(data, dict):
            return {"progressIntervalMs": _validate_progress_interval_ms(data.get("progressIntervalMs"))}
    except (OSError, ValueError, TypeError):
        pass
    return {"progressIntervalMs": DEFAULT_PROGRESS_INTERVAL_MS}


def save_panel_settings(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("설정 형식이 올바르지 않습니다.")
    current = load_panel_settings()
    if "progressIntervalMs" in payload:
        current["progressIntervalMs"] = _validate_progress_interval_ms(payload["progressIntervalMs"], strict=True)
    config.LOCAL.mkdir(parents=True, exist_ok=True)
    tmp = PANEL_SETTINGS_PATH.with_name(f"{PANEL_SETTINGS_PATH.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PANEL_SETTINGS_PATH)
    return current


CUSTOM_PRESETS_DIR = config.ROOT / "presets"
LEGACY_CUSTOM_PRESETS_PATH = config.LOCAL / "custom-presets.json"
LEGACY_CUSTOM_PRESETS_MIGRATED_PATH = config.LOCAL / "custom-presets.migrated"
CUSTOM_PRESETS_LOCK = threading.Lock()
CUSTOM_PRESET_MAX_NAME = 64
CUSTOM_PRESET_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CUSTOM_PRESET_EXCLUDED_SWITCHES = frozenset({"--equal-branch-progress", "--fast-lidar"})
CUSTOM_PRESET_EXCLUDED_KEYS = frozenset({
    "track", "kart", "build", "pet", "singleArch", "start", "machine",
    "ksvRef", "mode", "speedVersion", "speedTier", "freq", "repeat",
    "shortcutStart", "shortcutStartProb", "--shortcut-start", "--shortcut-start-prob",
    "--start-section", "--local-section-start", "--local-section-end",
    "--local-wall-penalty", "--ksv-time-reward", "--ksv-route-reward",
    "--seed",
}) | CUSTOM_PRESET_EXCLUDED_SWITCHES
CUSTOM_PRESET_PRESENCE_FIELDS = frozenset({
    "hours", "tag", "phase", "ratioDivisor",
    "popartSigma", "popartReset", "hlGaussStep", "criticLoss", "minRepress",
})
CUSTOM_PRESET_PHASES = ("stage1", "stage2", "stage3", "stage4", "manual")
CUSTOM_PRESET_RATIO_DIVISORS = (4, 8, 16, 32, 64)
CUSTOM_PRESET_CRITIC_LOSSES = ("mse", "hl_gauss", "hl_gauss_popart")
CUSTOM_PRESET_MIN_REPRESS = ("auto", "0", "5", "10")
BUILTIN_CUSTOM_PRESETS = (
    {
        "id": "adv-guide-1",
        "name": "가이드 1 · 1단계 기초 완주 (2h · 게이지100 · LR 4e-4)",
        "builtin": True,
        "hours": 2,
        "tag": "advS1",
        "phase": "stage1",
        "ratioDivisor": 8,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 100,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0004,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": True,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "adv-guide-2",
        "name": "가이드 2 · 1단계 탐색 유지 (3h · 게이지0 · LR 4e-4)",
        "builtin": True,
        "hours": 3,
        "tag": "advS2",
        "phase": "stage1",
        "ratioDivisor": 8,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0004,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": True,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "adv-guide-3",
        "name": "가이드 3 · 2단계 중후반 정밀화 (4h · LR 2e-4)",
        "builtin": True,
        "hours": 4,
        "tag": "advS3",
        "phase": "stage2",
        "ratioDivisor": 16,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0002,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "adv-guide-4",
        "name": "가이드 4 · 3단계 후반 정밀화 (4h · LR 1e-4)",
        "builtin": True,
        "hours": 4,
        "tag": "advS4",
        "phase": "stage3",
        "ratioDivisor": 32,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0001,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "adv-guide-5",
        "name": "가이드 5 · 3단계 미세 조정 (4h · LR 5e-5 · 공식50%)",
        "builtin": True,
        "hours": 4,
        "tag": "advS5",
        "phase": "stage3",
        "ratioDivisor": 32,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.005,
            "--lr": 0.00005,
            "--critic-bins": 248,
            "--official": 0.5,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "adv-guide-6",
        "name": "가이드 6 · 3단계 초미세 조정 (4h · LR 2.5e-5 · 공식50%)",
        "builtin": True,
        "hours": 4,
        "tag": "advS6",
        "phase": "stage3",
        "ratioDivisor": 32,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.0025,
            "--lr": 0.000025,
            "--critic-bins": 248,
            "--official": 0.5,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "dyn-guide-1",
        "name": "동적 1 · 1단계 기초 완주 (2.5h · 게이지100 · LR 4e-4)",
        "builtin": True,
        "hours": 2.5,
        "tag": "dynS1",
        "phase": "stage1",
        "ratioDivisor": 8,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 100,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0004,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": True,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "dyn-guide-2",
        "name": "동적 2 · 1단계 탐색 유지 (5.1h · 게이지0 · LR 4e-4)",
        "builtin": True,
        "hours": 5.1,
        "tag": "dynS2",
        "phase": "stage1",
        "ratioDivisor": 8,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0004,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": True,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "dyn-guide-3",
        "name": "동적 3 · 2단계 중후반 정밀화 (5.1h · LR 2e-4)",
        "builtin": True,
        "hours": 5.1,
        "tag": "dynS3",
        "phase": "stage2",
        "ratioDivisor": 16,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0002,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "dyn-guide-4",
        "name": "동적 4 · 3단계 후반 정밀화 (5.1h · LR 1e-4)",
        "builtin": True,
        "hours": 5.1,
        "tag": "dynS4",
        "phase": "stage3",
        "ratioDivisor": 32,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.01,
            "--lr": 0.0001,
            "--critic-bins": 248,
            "--official": 0.25,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "dyn-guide-5",
        "name": "동적 5 · 3단계 미세 조정 (5.1h · LR 5e-5 · 공식50%)",
        "builtin": True,
        "hours": 5.1,
        "tag": "dynS5",
        "phase": "stage3",
        "ratioDivisor": 32,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.005,
            "--lr": 5e-05,
            "--critic-bins": 248,
            "--official": 0.5,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
    {
        "id": "dyn-guide-6",
        "name": "동적 6 · 3단계 초미세 조정 (5.1h · LR 2.5e-5 · 공식50%)",
        "builtin": True,
        "hours": 5.1,
        "tag": "dynS6",
        "phase": "stage3",
        "ratioDivisor": 32,
        "values": {
            "--wall-penalty": 0.2,
            "--wall-speed-penalty": 0.2,
            "--gauge-reward": 0,
            "--low-speed-exceed-reward": 0.1,
            "--entropy": 0.0025,
            "--lr": 2.5e-05,
            "--critic-bins": 248,
            "--official": 0.5,
        },
        "switches": {
            "--explore": False,
            "--flying-start": True,
            "--split-grad-clip": True,
            "--bf16": True,
        },
        "popartSigma": 6,
        "popartReset": "full",
        "hlGaussStep": None,
        "criticLoss": "hl_gauss_popart",
        "minRepress": "0",
    },
)
BUILTIN_CUSTOM_PRESET_IDS = frozenset(preset["id"] for preset in BUILTIN_CUSTOM_PRESETS)
BUILTIN_CUSTOM_PRESET_ORDER = {preset["id"]: idx for idx, preset in enumerate(BUILTIN_CUSTOM_PRESETS)}
SWITCH_NAMES = {flag: label for flag, label, *_ in newmap.SWITCHES}


def _clone_custom_preset(preset: dict) -> dict:
    return {
        **preset,
        "values": dict(preset.get("values") or {}),
        "switches": dict(preset.get("switches") or {}),
    }


def _builtin_custom_presets() -> list:
    return [_clone_custom_preset(preset) for preset in BUILTIN_CUSTOM_PRESETS]


def _strip_jsonc(text: str) -> str:
    """Strip // line comments, /* */ block comments, and trailing commas outside JSON strings."""
    if text.startswith("\ufeff"):
        text = text[1:]
    n = len(text)
    out = []
    i = 0
    in_string = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                i += 2
                while i < n and text[i] != "\n":
                    i += 1
                continue
            if nxt == "*":
                i += 2
                closed = False
                while i < n:
                    if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
                if not closed:
                    raise ValueError("닫히지 않은 블록 주석(/* ... */)이 있습니다.")
                continue
        out.append(ch)
        i += 1

    no_comments = "".join(out)
    m = len(no_comments)
    cleaned = []
    j = 0
    in_string = False
    escaped = False
    while j < m:
        ch = no_comments[j]
        if in_string:
            cleaned.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            j += 1
            continue
        if ch == '"':
            in_string = True
            cleaned.append(ch)
            j += 1
            continue
        if ch == ",":
            k = j + 1
            while k < m and no_comments[k] in " \t\r\n":
                k += 1
            if k < m and no_comments[k] in "}]":
                j += 1
                continue
        cleaned.append(ch)
        j += 1
    return "".join(cleaned)


def _parse_jsonc(text: str):
    stripped = _strip_jsonc(text)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as err:
        raise ValueError(f"JSONC 문법 오류 (줄 {err.lineno}, 열 {err.colno}): {err.msg}") from None


def _json_scalar(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _format_preset_map_block(key: str, comment: str, mapping: dict, labels: dict) -> list:
    if not mapping:
        return [f"  // {comment}", f'  "{key}": {{}},']
    lines = [f"  // {comment}", f'  "{key}": {{']
    items = list(mapping.items())
    for idx, (flag, val) in enumerate(items):
        comma = "," if idx < len(items) - 1 else ""
        label = labels.get(flag, "")
        note = f" // {label}" if label else ""
        lines.append(f'    {_json_scalar(flag)}: {_json_scalar(val)}{comma}{note}')
    lines.append("  },")
    return lines


def _format_preset_jsonc(preset: dict) -> str:
    lines = [
        "// 훈련 프리셋 설정 파일 (.jsonc) — 직접 편집하고 저장하면 패널에 즉시 반영됩니다.",
        "// 제외 항목(프리셋에 저장되지 않음): 맵·차량·튜닝·펫·백본·조작 빈도·시작 모델·구간·KSV·시드",
        "{",
        "  // 프리셋 고유 ID (영문·숫자·._-, 파일명과 맞추는 것을 권장)",
        f'  "id": {_json_scalar(preset.get("id", ""))},',
        "  // 패널 목록에 표시되는 프리셋 이름 (1~64자)",
        f'  "name": {_json_scalar(preset.get("name", ""))},',
        "  // 기본 제공 가이드 프리셋 여부 (true: 복원 시 기본값으로 재작성됨)",
        f'  "builtin": {_json_scalar(bool(preset.get("builtin", False)))},',
        "  // 학습 시간 (0.05~24, 단위: 시간)",
        f'  "hours": {_json_scalar(preset.get("hours", 1))},',
        "  // 작업 이름 메모 (영문 시작 영문·숫자 최대 16자, 빈 문자열 허용)",
        f'  "tag": {_json_scalar(preset.get("tag", ""))},',
        "  // 훈련 단계 (stage1 | stage2 | stage3 | stage4 | manual)",
        f'  "phase": {_json_scalar(preset.get("phase", "manual"))},',
        "  // 미니배치 비율 분모 (4 | 8 | 16 | 32 | 64 | null=자동)",
        f'  "ratioDivisor": {_json_scalar(preset.get("ratioDivisor"))},',
        "  // PopArt 정규화 sigma (3~7)",
        f'  "popartSigma": {_json_scalar(preset.get("popartSigma", 6))},',
        "  // PopArt 초기화 방식 (auto | stats | full | keep)",
        f'  "popartReset": {_json_scalar(preset.get("popartReset", "auto"))},',
        "  // HL-Gauss 분포 간격 (0.01~100 | null=자동)",
        f'  "hlGaussStep": {_json_scalar(preset.get("hlGaussStep"))},',
        "  // 크리틱 손실 방식 (mse | hl_gauss | hl_gauss_popart | null=기본)",
        f'  "criticLoss": {_json_scalar(preset.get("criticLoss"))},',
        "  // 키 입력 쿨다운 (auto | 0 | 5 | 10 | null=기본)",
        f'  "minRepress": {_json_scalar(preset.get("minRepress"))},',
    ]
    raw_values = preset.get("values") or {}
    raw_switches = preset.get("switches") or {}
    values = {k: v for k, v in raw_values.items() if k not in CUSTOM_PRESET_EXCLUDED_KEYS}
    switches = {k: v for k, v in raw_switches.items() if k not in CUSTOM_PRESET_EXCLUDED_KEYS}
    lines.extend(_format_preset_map_block("values", "세부 수치 설정", values, KNOB_NAMES))
    switch_lines = _format_preset_map_block("switches", "스위치 on/off 설정", switches, SWITCH_NAMES)
    switch_lines[-1] = switch_lines[-1].rstrip(",")
    lines.extend(switch_lines)
    lines.append("}")
    return "\n".join(lines) + "\n"


def _safe_preset_path(filename: str) -> Path:
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename)
    ):
        raise ValueError("프리셋 파일 이름이 올바르지 않습니다.")
    if not filename.endswith(".jsonc") or Path(filename).name != filename:
        raise ValueError("프리셋 파일 이름은 .jsonc 확장자여야 합니다.")
    stem = filename[:-6]
    if not stem or stem in (".", ".."):
        raise ValueError("프리셋 파일 이름이 올바르지 않습니다.")
    base = CUSTOM_PRESETS_DIR.resolve()
    candidate = (CUSTOM_PRESETS_DIR / filename).resolve()
    if not candidate.is_relative_to(base) or candidate.parent != base:
        raise ValueError("프리셋 파일 경로가 허용된 디렉터리를 벗어났습니다.")
    return candidate


def _write_preset_file_unlocked(path: Path, preset: dict) -> None:
    CUSTOM_PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    target = _safe_preset_path(path.name)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(_format_preset_jsonc(preset), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _collect_existing_preset_ids_unlocked() -> set:
    used_ids = set()
    if not CUSTOM_PRESETS_DIR.is_dir():
        return used_ids
    for path in sorted(CUSTOM_PRESETS_DIR.glob("*.jsonc")):
        used_ids.add(path.stem)
        try:
            doc = _parse_jsonc(path.read_text("utf-8-sig"))
            if isinstance(doc, dict) and isinstance(doc.get("id"), str) and doc["id"].strip():
                used_ids.add(doc["id"].strip())
        except (OSError, UnicodeError, ValueError, TypeError):
            continue
    return used_ids


def _migrate_legacy_presets_unlocked(used_ids: set) -> None:
    if not LEGACY_CUSTOM_PRESETS_PATH.is_file() or LEGACY_CUSTOM_PRESETS_MIGRATED_PATH.exists():
        return
    try:
        data = json.loads(LEGACY_CUSTOM_PRESETS_PATH.read_text("utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return
    items = data.get("presets") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    if not isinstance(items, list):
        return
    migrated = 0
    for item in items:
        if not isinstance(item, dict) or item.get("builtin"):
            continue
        try:
            preset = _validate_custom_preset(item, preserve_builtin=False)
        except ValueError:
            continue
        preset_id = preset["id"]
        if (
            not preset_id
            or not CUSTOM_PRESET_SAFE_ID.fullmatch(preset_id)
            or ".." in preset_id
            or preset_id in used_ids
        ):
            preset_id = _new_custom_preset_id(preset["name"], used_ids)
        preset["id"] = preset_id
        preset["builtin"] = False
        used_ids.add(preset_id)
        _write_preset_file_unlocked(CUSTOM_PRESETS_DIR / f"{preset_id}.jsonc", preset)
        migrated += 1
    LEGACY_CUSTOM_PRESETS_MIGRATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEGACY_CUSTOM_PRESETS_MIGRATED_PATH.with_name(
        f".{LEGACY_CUSTOM_PRESETS_MIGRATED_PATH.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        tmp.write_text(f"migrated={migrated}\n", encoding="utf-8")
        tmp.replace(LEGACY_CUSTOM_PRESETS_MIGRATED_PATH)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _ensure_custom_presets_dir_unlocked() -> None:
    needs_seed = False
    if not CUSTOM_PRESETS_DIR.exists():
        needs_seed = True
    elif CUSTOM_PRESETS_DIR.is_dir():
        try:
            needs_seed = not any(CUSTOM_PRESETS_DIR.iterdir())
        except OSError:
            needs_seed = False
    if needs_seed:
        CUSTOM_PRESETS_DIR.mkdir(parents=True, exist_ok=True)
        for preset in _builtin_custom_presets():
            _write_preset_file_unlocked(CUSTOM_PRESETS_DIR / f"{preset['id']}.jsonc", preset)
    if LEGACY_CUSTOM_PRESETS_PATH.is_file() and not LEGACY_CUSTOM_PRESETS_MIGRATED_PATH.exists():
        _migrate_legacy_presets_unlocked(_collect_existing_preset_ids_unlocked())


def _preset_sort_key(preset: dict):
    if preset.get("builtin"):
        order = BUILTIN_CUSTOM_PRESET_ORDER.get(preset.get("id"), len(BUILTIN_CUSTOM_PRESET_ORDER))
        return (0, order, str(preset.get("id") or ""), str(preset.get("name") or "").lower(), str(preset.get("file") or "").lower())
    return (1, 0, str(preset.get("name") or "").lower(), str(preset.get("file") or "").lower(), str(preset.get("id") or ""))


def _scan_custom_presets_unlocked() -> dict:
    _ensure_custom_presets_dir_unlocked()
    base = CUSTOM_PRESETS_DIR.resolve()
    presets = []
    errors = []
    seen_ids = set()
    for path in sorted(CUSTOM_PRESETS_DIR.glob("*.jsonc")):
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(base) or resolved.parent != base:
                errors.append({"file": path.name, "error": "허용된 프리셋 디렉터리 외부의 파일입니다."})
                continue
            if not resolved.is_file():
                continue
            raw_text = resolved.read_text("utf-8-sig")
            doc = _parse_jsonc(raw_text)
            preset = _validate_custom_preset(doc, default_id=path.stem, preserve_builtin=True)
            if preset["id"] in seen_ids:
                errors.append({"file": path.name, "error": f"중복된 프리셋 ID입니다: {preset['id']}"})
                continue
            seen_ids.add(preset["id"])
            preset["file"] = path.name
            presets.append(preset)
        except (OSError, UnicodeError, ValueError, TypeError) as err:
            errors.append({"file": path.name, "error": str(err)})
    presets.sort(key=_preset_sort_key)
    return {
        "presets": presets,
        "errors": errors,
        "dir": str(CUSTOM_PRESETS_DIR),
    }


def _parse_preset_number(raw, label: str, low: float, high: float, *, as_int: bool = False):
    if isinstance(raw, bool):
        raise ValueError(f"{label}은(는) 숫자여야 합니다.")
    try:
        num = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{label}은(는) 숫자여야 합니다.") from None
    if not math.isfinite(num):
        raise ValueError(f"{label}은(는) 유한한 숫자여야 합니다.")
    if as_int:
        if num != int(num):
            raise ValueError(f"{label}은(는) 정수여야 합니다.")
        num = int(num)
    if not (low <= num <= high):
        raise ValueError(f"{label}은(는) {low:g}~{high:g} 범위여야 합니다.")
    if not as_int and isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return num


def _validate_custom_preset(raw: dict, *, default_id: str | None = None, preserve_builtin: bool = False, strict_id: bool = False) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("프리셋 형식이 올바르지 않습니다.")
    raw_name = raw.get("name")
    if not isinstance(raw_name, str):
        raise ValueError("프리셋 이름을 입력해 주세요.")
    name = raw_name.strip()
    if not name or len(name) > CUSTOM_PRESET_MAX_NAME:
        raise ValueError(f"프리셋 이름은 1~{CUSTOM_PRESET_MAX_NAME}자여야 합니다.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError("프리셋 이름에 제어 문자를 사용할 수 없습니다.")

    raw_id = raw.get("id")
    preset_id = ""
    if raw_id is not None and raw_id != "":
        if not isinstance(raw_id, str):
            raise ValueError("프리셋 ID 형식이 올바르지 않습니다.")
        preset_id = raw_id.strip()
    elif default_id is not None:
        preset_id = str(default_id).strip()
    if preset_id:
        if (
            len(preset_id) > 64
            or "/" in preset_id
            or "\\" in preset_id
            or ".." in preset_id
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in preset_id)
        ):
            raise ValueError("프리셋 ID 형식이 올바르지 않습니다.")
        if strict_id and not CUSTOM_PRESET_SAFE_ID.fullmatch(preset_id):
            raise ValueError("프리셋 ID는 영문·숫자로 시작하는 영문·숫자·._-만 사용할 수 있습니다.")

    builtin = False
    if preserve_builtin and "builtin" in raw and raw["builtin"] is not None:
        if not isinstance(raw["builtin"], bool):
            raise ValueError("builtin 값은 불리언이어야 합니다.")
        builtin = raw["builtin"]

    raw_hours = raw.get("hours")
    hours = 1 if raw_hours is None else _parse_preset_number(raw_hours, "학습 시간", 0.05, 24)

    raw_tag = raw.get("tag")
    tag = "" if raw_tag is None else raw_tag
    if not isinstance(tag, str):
        raise ValueError("메모 형식이 올바르지 않습니다.")
    tag = tag.strip()
    if tag and not newmap.TAG.fullmatch(tag):
        raise ValueError("메모는 영문자로 시작하는 영문·숫자만 사용할 수 있으며 최대 16자입니다.")

    raw_phase = raw.get("phase")
    phase = "manual" if raw_phase is None or raw_phase == "" else str(raw_phase).strip()
    if phase not in CUSTOM_PRESET_PHASES:
        raise ValueError("훈련 단계 값이 올바르지 않습니다.")

    raw_ratio = raw.get("ratioDivisor")
    ratio_divisor = None
    if raw_ratio is not None and raw_ratio != "":
        ratio_divisor = _parse_preset_number(raw_ratio, "배치 비율", 4, 64, as_int=True)
        if ratio_divisor not in CUSTOM_PRESET_RATIO_DIVISORS:
            raise ValueError("배치 비율은 4, 8, 16, 32, 64 중 하나여야 합니다.")

    knob_specs = {flag: (kind, low, high) for flag, _, kind, _, low, high, _ in newmap.KNOBS}
    raw_values = raw.get("values")
    if raw_values is None:
        raw_values = {}
    if not isinstance(raw_values, dict):
        raise ValueError("프리셋 설정값(values) 형식이 올바르지 않습니다.")
    values = {}
    for flag, val in raw_values.items():
        if flag in CUSTOM_PRESET_EXCLUDED_KEYS:
            continue
        if flag not in knob_specs or not visible_setting(flag):
            raise ValueError(f"허용되지 않는 설정 항목입니다: {flag}")
        if val is None or val == "":
            continue
        kind, low, high = knob_specs[flag]
        values[flag] = _parse_preset_number(val, flag, low, high, as_int=(kind is int))
    if "--critic-vmin" in values and "--critic-vmax" in values and values["--critic-vmin"] >= values["--critic-vmax"]:
        raise ValueError("HL-Gauss 가치 하한(vmin)은 상한(vmax)보다 작아야 합니다.")

    switch_flags = {flag for flag, *_ in newmap.SWITCHES}
    raw_switches = raw.get("switches")
    if raw_switches is None:
        raw_switches = {}
    if not isinstance(raw_switches, dict):
        raise ValueError("프리셋 스위치(switches) 형식이 올바르지 않습니다.")
    switches = {}
    for flag, val in raw_switches.items():
        if flag in CUSTOM_PRESET_EXCLUDED_KEYS:
            continue
        if flag not in switch_flags or not visible_setting(flag):
            raise ValueError(f"허용되지 않는 스위치 항목입니다: {flag}")
        if not isinstance(val, bool):
            raise ValueError(f"스위치 값은 불리언이어야 합니다: {flag}")
        switches[flag] = val

    raw_sigma = raw.get("popartSigma")
    popart_sigma = 6 if raw_sigma is None or raw_sigma == "" else _parse_preset_number(raw_sigma, "PopArt sigma", 3, 7)

    raw_reset = raw.get("popartReset")
    popart_reset = "auto" if raw_reset is None or raw_reset == "" else str(raw_reset).strip()
    if popart_reset not in newmap.POPART_RESET_MODES:
        raise ValueError("PopArt 초기화 방식 값이 올바르지 않습니다.")

    raw_step = raw.get("hlGaussStep")
    hl_gauss_step = None
    if raw_step is not None and raw_step != "":
        hl_gauss_step = _parse_preset_number(raw_step, "HL-Gauss step", 0.01, 100)

    raw_loss = raw.get("criticLoss")
    critic_loss = None
    if raw_loss is not None and raw_loss != "":
        critic_loss = str(raw_loss).strip()
        if critic_loss not in CUSTOM_PRESET_CRITIC_LOSSES:
            raise ValueError("크리틱 손실 방식 값이 올바르지 않습니다.")

    raw_repress = raw.get("minRepress")
    min_repress = None
    if raw_repress is not None and raw_repress != "":
        min_repress = str(raw_repress).strip()
        if min_repress not in CUSTOM_PRESET_MIN_REPRESS:
            raise ValueError("키 입력 쿨다운 값이 올바르지 않습니다.")

    present = sorted(key for key in raw if key in CUSTOM_PRESET_PRESENCE_FIELDS)

    return {
        "id": preset_id,
        "name": name,
        "builtin": builtin,
        "hours": hours,
        "tag": tag,
        "phase": phase,
        "ratioDivisor": ratio_divisor,
        "values": values,
        "switches": switches,
        "popartSigma": popart_sigma,
        "popartReset": popart_reset,
        "hlGaussStep": hl_gauss_step,
        "criticLoss": critic_loss,
        "minRepress": min_repress,
        "present": present,
    }


def _new_custom_preset_id(name: str, existing_ids: set) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24]
    prefix = f"user-{slug}-" if slug else "user-"
    while True:
        candidate = f"{prefix}{secrets.token_hex(4)}"
        if candidate not in existing_ids:
            return candidate


def load_custom_presets_with_errors() -> dict:
    with CUSTOM_PRESETS_LOCK:
        return _scan_custom_presets_unlocked()


def load_custom_presets() -> list:
    return load_custom_presets_with_errors()["presets"]


def handle_custom_presets(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("프리셋 요청 형식이 올바르지 않습니다.")
    action = str(payload.get("action") or "").strip()
    if action == "save":
        preset = _validate_custom_preset(payload.get("preset"), preserve_builtin=False, strict_id=True)
        with CUSTOM_PRESETS_LOCK:
            scanned = _scan_custom_presets_unlocked()
            presets = scanned["presets"]
            existing = None
            if preset["id"]:
                existing = next((item for item in presets if item.get("id") == preset["id"]), None)
            if existing is None:
                existing = next((item for item in presets if item.get("name") == preset["name"]), None)
            if existing is not None:
                preset["id"] = existing["id"]
                target_path = _safe_preset_path(existing["file"])
            else:
                existing_ids = {item.get("id") for item in presets}
                for path in CUSTOM_PRESETS_DIR.glob("*.jsonc"):
                    existing_ids.add(path.stem)
                preset["id"] = _new_custom_preset_id(preset["name"], existing_ids)
                target_path = _safe_preset_path(f"{preset['id']}.jsonc")
            preset["builtin"] = False
            _write_preset_file_unlocked(target_path, preset)
            refreshed = _scan_custom_presets_unlocked()
            return {
                "ok": True,
                "presets": refreshed["presets"],
                "errors": refreshed["errors"],
                "dir": refreshed["dir"],
                "savedId": preset["id"],
                "text": f"프리셋 '{preset['name']}'을(를) 저장했습니다.",
            }
    if action == "delete":
        preset_id = payload.get("id")
        if not isinstance(preset_id, str) or not preset_id.strip():
            raise ValueError("삭제할 프리셋 ID를 지정해 주세요.")
        preset_id = preset_id.strip()
        if (
            "/" in preset_id
            or "\\" in preset_id
            or ".." in preset_id
            or "\x00" in preset_id
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in preset_id)
        ):
            raise ValueError("프리셋 ID 형식이 올바르지 않습니다.")
        with CUSTOM_PRESETS_LOCK:
            scanned = _scan_custom_presets_unlocked()
            target = next((item for item in scanned["presets"] if item.get("id") == preset_id), None)
            if target is not None:
                target_path = _safe_preset_path(target["file"])
                removed_name = target.get("name") or preset_id
            else:
                if not CUSTOM_PRESET_SAFE_ID.fullmatch(preset_id):
                    raise ValueError("프리셋 ID 형식이 올바르지 않습니다.")
                candidate = _safe_preset_path(f"{preset_id}.jsonc")
                if not candidate.is_file():
                    raise ValueError("삭제할 프리셋을 찾을 수 없습니다.")
                target_path = candidate
                removed_name = preset_id
            target_path.unlink(missing_ok=True)
            refreshed = _scan_custom_presets_unlocked()
            return {
                "ok": True,
                "presets": refreshed["presets"],
                "errors": refreshed["errors"],
                "dir": refreshed["dir"],
                "text": f"프리셋 '{removed_name}'을(를) 삭제했습니다.",
            }
    if action == "restore-builtins":
        with CUSTOM_PRESETS_LOCK:
            CUSTOM_PRESETS_DIR.mkdir(parents=True, exist_ok=True)
            for preset in _builtin_custom_presets():
                _write_preset_file_unlocked(CUSTOM_PRESETS_DIR / f"{preset['id']}.jsonc", preset)
            refreshed = _scan_custom_presets_unlocked()
            return {
                "ok": True,
                "presets": refreshed["presets"],
                "errors": refreshed["errors"],
                "dir": refreshed["dir"],
                "text": f"기본 가이드 프리셋 {len(BUILTIN_CUSTOM_PRESETS)}개를 복원했습니다.",
            }
    raise ValueError("알 수 없는 프리셋 작업입니다.")


def live_progress(name, job):
    """Read lightweight live computation telemetry published by active trainers."""
    if _is_queued_fresh_job(job):
        return None
    path = model_store.output_path(name, "live-progress.json", job=job, runs_dir=farm.RUNS)

    def read():
        try:
            data = json.loads(path.read_text("utf-8"))
            if not isinstance(data, dict):
                return None
            return {
                "phase": str(data.get("phase") or ""),
                "phaseLabel": str(data.get("phaseLabel") or ""),
                "batchSize": int(data["batchSize"]) if data.get("batchSize") is not None else None,
                "minibatch": int(data["minibatch"]) if data.get("minibatch") is not None else None,
                "envs": int(data["envs"]) if data.get("envs") is not None else None,
                "rolloutSteps": int(data["rolloutSteps"]) if data.get("rolloutSteps") is not None else None,
                "epochs": int(data["epochs"]) if data.get("epochs") is not None else None,
                "round": int(data["round"]) if data.get("round") is not None else None,
                "progressPct": float(data["progressPct"]) if data.get("progressPct") is not None else None,
                "doneOps": int(data["doneOps"]) if data.get("doneOps") is not None else None,
                "totalOps": int(data["totalOps"]) if data.get("totalOps") is not None else None,
                "unit": str(data.get("unit") or ""),
                "updatedAt": float(data["updatedAt"]) if data.get("updatedAt") is not None else None,
            }
        except (OSError, ValueError, TypeError, KeyError):
            return None

    return cached(("live_progress", name), stamp(path), read)


def live_progress_snapshot() -> dict:
    """Fast polling payload for active jobs' live computation telemetry."""
    data = hub_data()
    out = {}
    hm_ranges = {}
    for name, job in data.get("jobs", {}).items():
        if newmap.status_of(job) not in farm.ACTIVE:
            continue
        out[name] = live_progress(name, job)
        hm_ranges[name] = job_heatmap_range(name, job)
    settings = load_panel_settings()
    return {
        "jobs": out,
        "heatmapRanges": hm_ranges,
        "progressIntervalMs": settings["progressIntervalMs"],
        "now": round(time.time(), 3),
    }


def pace(name, job):
    """How fast a run simulates, from the last line of its progress.csv; None before its first round.

    speedup: game seconds driven per real second, all its karts together; driven: hours of driving so far;
    nextRace: seconds until its next timed race, at the pace of its rounds so far.
    """
    if _is_queued_fresh_job(job):
        return None
    path = model_store.output_path(name, "progress.csv", job=job, runs_dir=farm.RUNS)

    def read():
        try:
            lines = path.read_text("utf-8").splitlines()
            last = dict(zip(lines[0].split(","), lines[-1].split(",")))
            return float(last["fps"]), float(last["decisions"]), int(last["round"]), float(last["hours"])
        except (OSError, ValueError, KeyError, IndexError):  # not written yet, or caught mid-line
            return None
    found = cached(("pace", name), stamp(path), read)
    if not found or not found[2]:
        return None
    fps, decisions, rounds, hours = found
    tick = int(newmap.option(job, "--repeat", "2")) * 0.016  # game seconds one decision covers
    every = int(newmap.option(job, "--eval-every", "20"))
    return {"speedup": round(fps * tick), "driven": round(decisions * tick / 3600, 1), "hours": hours,
            "nextRace": round((every - rounds % every) * hours * 3600 / rounds),
            "updated": path.stat().st_mtime if path.exists() else None}


_OBSDIM_RE = re.compile(r"\bobsDim=(76|78)\b")
_COLLISIONS_RE = re.compile(r"\bcollisions=(\d+)(?=\s|\||$)")
_LINKS_RE = re.compile(r"\blinks=(\d+)(?=\s|\||$)")
_BEST_EXACT_RE = re.compile(r"\|\s*best=([\d.]+)(?=\s|$)")
_RESOURCE_RES = {key: re.compile(rf"\b{key}=(\S+)") for key in finish_stats.FIELDS}


def _parse_run_log(log_path, recent=RECENT):
    """Single-pass parser for log.txt returning races, collisions, links, resource stats, and last obsDim."""
    races = []
    best_col = latest_col = best_col_time = None
    best_links = latest_links = best_links_time = None
    best_res = latest_res = best_res_time = None
    evaluations = []
    last_obs_dim = None
    if log_path.exists():
        for line in log_path.read_text("utf-8", "replace").splitlines():
            for dm in _OBSDIM_RE.finditer(line):
                last_obs_dim = dm[1]
            match = newmap.RACE.match(line)
            if not match:
                continue
            outcome = match[2]
            seconds = float(match[3])
            races.append((float(match[1]), outcome, seconds))
            count = _COLLISIONS_RE.search(line)
            latest_col = int(count[1]) if count else None
            link_match = _LINKS_RE.search(line)
            latest_links = int(link_match[1]) if link_match else None
            latest_res = {"outcome": outcome, **dict.fromkeys(finish_stats.FIELDS)}
            for key, pat in _RESOURCE_RES.items():
                found = pat.search(line)
                try:
                    value = float(found[1]) if found else None
                except ValueError:
                    value = None
                if value is not None and math.isfinite(value) and value >= 0:
                    if key != "end_nitro" or value.is_integer():
                        latest_res[key] = int(value) if key == "end_nitro" else value
            evaluations.append(latest_res)
            if outcome != "finished":
                continue
            exact = _BEST_EXACT_RE.search(line)
            if exact:
                seconds_best = float(exact[1])
                if best_col_time is None or seconds_best < best_col_time:
                    best_col = latest_col if abs(seconds - seconds_best) <= 0.00501 else None
                    best_col_time = seconds_best
                if best_links_time is None or seconds_best < best_links_time:
                    best_links = latest_links if abs(seconds - seconds_best) <= 0.00501 else None
                    best_links_time = seconds_best
                if best_res_time is None or seconds_best < best_res_time:
                    best_res = latest_res if abs(seconds - seconds_best) <= 0.00501 else None
                    best_res_time = seconds_best
            else:
                if best_col_time is None or seconds < best_col_time:
                    best_col_time, best_col = seconds, latest_col
                if best_links_time is None or seconds < best_links_time:
                    best_links_time, best_links = seconds, latest_links
                if best_res_time is None or seconds < best_res_time:
                    best_res_time, best_res = seconds, latest_res
    finished = [row for row in evaluations[-recent:] if row["outcome"] == "finished"]
    stocks = [row["end_nitro"] for row in finished if row["end_nitro"] is not None]
    times = [row["final_500_s"] for row in finished if row["final_500_s"] is not None]
    return {
        "races": races,
        "collisions": {"best": best_col, "last": latest_col},
        "links": {"best": best_links, "last": latest_links},
        "resources": {
            "best": best_res,
            "last": latest_res,
            "recent": {
                "recorded": len(stocks),
                "zero": stocks.count(0),
                "finished": len(finished),
                "final_500_median": statistics.median(times) if times else None,
            },
        },
        "obs_dim": last_obs_dim,
    }


def _finish_mode_from_parsed(run_cfg, parsed_log, job):
    try:
        config_data = json.loads(run_cfg.read_text("utf-8"))
        enabled = config_data.get("finish_aware", False)
        if isinstance(enabled, bool):
            return {"enabled": enabled, "source": "config"}
    except (OSError, ValueError, AttributeError):
        pass
    obs_dim = parsed_log.get("obs_dim") if parsed_log else None
    if obs_dim is not None:
        return {"enabled": obs_dim == "78", "source": "log"}
    flags = [arg for arg in job["args"] if arg in ("--finish-aware", "--no-finish-aware")]
    return {"enabled": flags[-1] == "--finish-aware" if flags else None,
            "source": "planned" if flags else "unknown"}


def jobs(data):
    rows = []
    evolution_chains = {}
    for name, job in data["jobs"].items():
        run_log = model_store.output_path(name, "log.txt", job=job, runs_dir=farm.RUNS)
        run_cfg = model_store.output_path(name, "config.json", job=job, runs_dir=farm.RUNS)
        run_out_dir = model_store.output_dir(name, job=job, runs_dir=farm.RUNS)
        run_model_dir = model_store.resolve_model_dir(name, job=job, runs_dir=farm.RUNS)
        best_pt = model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS)
        last_pt = model_store.weight_path(name, "last.pt", job=job, runs_dir=farm.RUNS)
        best_lora_pt = model_store.weight_path(name, "best_lora.pt", job=job, runs_dir=farm.RUNS)
        last_lora_pt = model_store.weight_path(name, "last_lora.pt", job=job, runs_dir=farm.RUNS)
        meta = model_store.parse_job_meta(job)
        manifest = model_store.read_manifest(run_model_dir)
        status = newmap.status_of(job)
        queued_fresh = _is_queued_fresh_job(job)
        if queued_fresh:
            parsed_log = None
            log_stamp = None
            races = []
            collisions = {"best": None, "last": None}
            links = {"best": None, "last": None}
        else:
            log_stamp = stamp(run_log)
            parsed_log = cached(("parsed_log", name), log_stamp, lambda p=run_log: _parse_run_log(p, RECENT))
            races = parsed_log["races"]
            collisions = parsed_log["collisions"]
            links = parsed_log.get("links") or {"best": None, "last": None}
        finished = [seconds for _, outcome, seconds in races if outcome == "finished"]
        seed = newmap.option(job, "--seed")
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            seed = None
        # What the job runs with that the standard step of its kind would not have given it.
        settings = {flag: value for flag, value in newmap.settings_of(job).items() if visible_setting(flag)}
        switches = [flag for flag, *_ in newmap.SWITCHES if flag in job["args"] and visible_setting(flag)]
        repeat = job_repeat(job)
        race = job_race(job)
        pet_id = race_options.pet_of(race)
        pet_label = flying_pet.short(pet_id, newmap.CLIENT) if pet_id else ""
        extras = ([f"{KNOB_NAMES[flag]} {value:g}" for flag, value in settings.items() if flag != "--seed"]
                  + [label for flag, label, *_ in newmap.SWITCHES if flag in switches])
        if repeat != frequency.DEFAULT_REPEAT:
            extras.append(f"조작 빈도 {frequency.label(repeat)}")
        if race[:3] != race_options.DEFAULT:
            extras.append(f"경기 설정 {race_options.label(*race[:3])}")
        if race_options.build_of(race):
            extras.append(f"튜닝 {kart_build.label(race_options.build_of(race))}")
        if pet_id:
            extras.append(f"플라잉 펫 {pet_label}")
        _job_cl = newmap.option(job, "--critic-loss", "mse")
        if _job_cl == "hl_gauss_popart":
            extras.append("크리틱 적응형 HL-Gauss")
        elif _job_cl == "hl_gauss":
            extras.append("크리틱 HL-Gauss")
        if meta["arch"] and meta["arch"] != "mlp_82":
            extras.append(f"아키텍처 {meta['arch']}")
        if meta["train_mode"] == "lora" and meta["base_model"]:
            extras.append(f"LoRA r={meta.get('lora_rank') or 16} · 베이스 모델 {meta['base_model']}")
        job_sc_raw = str(newmap.option(job, "--shortcut-start", "") or "").strip()
        job_sc_file = Path(job_sc_raw).name if job_sc_raw else ""
        if job_sc_file and not _is_safe_shortcut_start_basename(job_sc_file):
            job_sc_file = ""
        try:
            job_sc_prob = float(newmap.option(job, "--shortcut-start-prob", "0") or 0)
        except (TypeError, ValueError):
            job_sc_prob = 0.0
        if not (math.isfinite(job_sc_prob) and 0.0 <= job_sc_prob <= 1.0):
            job_sc_prob = 0.0
        if job_sc_file and job_sc_prob > 0.0:
            extras.append(f"지름길 시작 {job_sc_file} ({round(job_sc_prob * 100):g}%)")
        else:
            job_sc_file = ""
            job_sc_prob = 0.0
        # The level a job drives at now: one race is a draw, and its best race is the luckiest of all its draws.
        recent = [seconds for _, outcome, seconds in races[-RECENT:] if outcome == "finished"]
        if queued_fresh:
            live_pace = None
            live_state = None
            resources = {"best": None, "last": None,
                         "recent": {"recorded": 0, "zero": 0, "finished": 0, "final_500_median": None}}
            flags = [arg for arg in (job.get("args") or ()) if arg in ("--finish-aware", "--no-finish-aware")]
            finish_mode = {"enabled": flags[-1] == "--finish-aware" if flags else None,
                           "source": "planned" if flags else "unknown"}
            has_best = has_last = has_lora_best = has_lora_last = False
            heatmap_range = None
            last_update = None
        else:
            live_pace = pace(name, job) if status in farm.ACTIVE else None
            live_state = live_progress(name, job) if status in farm.ACTIVE else None
            resources = parsed_log["resources"]
            finish_mode = cached(("finish_mode", name),
                                 (stamp(run_cfg), log_stamp, tuple(job["args"])),
                                 lambda c=run_cfg, pl=parsed_log, j=job: _finish_mode_from_parsed(c, pl, j))
            has_best = stamp(best_pt) is not None
            has_last = stamp(last_pt) is not None
            has_lora_best = stamp(best_lora_pt) is not None
            has_lora_last = stamp(last_lora_pt) is not None
            heatmap_range = job_heatmap_range(name, job) if status in farm.ACTIVE else None
            last_update = log_stamp[0] / 1e9 if log_stamp else None
        try:
            evolution = spectate.evolution_count(name, data, evolution_chains)
        except ValueError:
            evolution = 0
        dep = job.get("after") or None
        dep_status = (data["jobs"].get(dep) or {}).get("status") if dep else None
        after_resolved = bool(job.get("after_resolved"))
        wait_reason = (f"선행 대기 · {dep}"
                       if status == "queued" and dep and not after_resolved and dep_status in farm.ACTIVE
                       else None)
        cohort_summary = manifest.get("cohortSummary")
        rows.append({"name": name, "map": newmap.option(job, "--map", "village_R01"), "kart": newmap.kart_of(job),
                     "repeat": repeat, "frequency": frequency.label(repeat),
                     "mode": race[0], "speedVersion": race[1], "speedTier": race[2],
                     "build": race_options.build_of(race),
                     "buildLabel": kart_build.label(race_options.build_of(race)) if race_options.build_of(race) else "",
                     "pet": pet_id, "petLabel": pet_label,
                     "trainMode": meta["train_mode"], "arch": meta["arch"],
                     "baseModel": meta["base_model"], "loraRank": meta.get("lora_rank") or None,
                     "cohortSummary": cohort_summary,
                     "modelDir": model_store.rel_display(run_model_dir),
                     "outputDir": model_store.rel_display(run_out_dir),
                     "hasLoraBest": has_lora_best,
                     "hasLoraLast": has_lora_last,
                     "speed": race_options.label(*race[:3]),
                     "stage": 2 if newmap.option(job, "--init") else 1,
                     "machine": job["worker"], "status": status, "statusText": "가져옴" if job.get("imported") else newmap.status_text(job),
                     "error": job.get("error"),
                     "imported": job.get("imported"),
                     "started": job.get("started"), "ended": job.get("ended"),
                     "submitted": job.get("submitted"),
                     "active": status in farm.ACTIVE, "planned": float(newmap.option(job, "--hours", "1")),
                      "hours": live_pace["hours"] if live_pace else (races[-1][0] if races else 0.0),
                      "best": min(finished, default=None), "races": races, "collisions": collisions, "links": links,
                     "finishMode": finish_mode, "resources": resources,
                     "model": has_best, "extras": extras, "seed": seed,
                     "shortcutStart": job_sc_file or None, "shortcutStartProb": job_sc_prob,
                     "evolution": evolution,
                     "last": has_last, "settings": settings, "switches": switches,
                     "init": newmap.option(job, "--init"), "start": newmap.start_of(job, data["jobs"]),
                     "after": dep,
                     "afterWhich": (job.get("after_which") or "best") if dep else None,
                     "afterResolved": after_resolved,
                     "waitReason": wait_reason,
                     "recent": {"median": round(statistics.median(recent), 3) if recent else None, "finished": len(recent),
                                "races": len(races[-RECENT:])},
                      "oldRules": newmap.old_rules(job),
                      "pace": live_pace, "live": live_state,
                      "heatmapRange": heatmap_range,
                      "lastUpdate": last_update})
    return rows


def overview_job(row, kart_names, map_names):
    """The compact task preview shared by current and history pages."""
    result = {key: row.get(key) for key in (
        "name", "map", "kart", "machine", "status", "statusText", "active", "planned",
        "hours", "best", "seed", "submitted", "started", "ended", "stage", "recent", "collisions", "links", "resources",
        "oldRules", "model", "last", "imported", "extras", "finishMode", "repeat", "frequency", "error",
        "mode", "speedVersion", "speedTier", "build", "buildLabel", "pet", "petLabel", "speed", "evolution",
        "trainMode", "arch", "baseModel", "loraRank", "cohortSummary", "modelDir", "outputDir",
        "hasLoraBest", "hasLoraLast", "after", "afterWhich", "afterResolved", "waitReason",
        "shortcutStart", "shortcutStartProb")}
    result.update({
        "kartName": kart_names.get(row["kart"], f"카트 {row['kart']}"),
        "mapName": map_names.get(row["map"].lower(), row["map"]),
        "recentTimes": [seconds for _, outcome, seconds in (row.get("races") or [])
                        if outcome == "finished"][-RECENT:],
        "lastRace": row["races"][-1] if row.get("races") else None,
    })
    if row.get("active"):
        result["races"] = row.get("races")
        result["heatmapRange"] = row.get("heatmapRange")
    return result


def job_detail(name):
    """One task for the score dialog, including the races hidden from overview polling."""
    data = hub_data()
    row = next((candidate for candidate in jobs(data) if candidate["name"] == name), None)
    if row is None:
        return None
    kart_names = {entry["id"]: entry["name"] for entry in karts()}
    map_names = {entry["track"].lower(): entry.get("name", "") for entry in newmap.maps()}
    result = overview_job(row, kart_names, map_names)
    model = model_store.weight_path(name, "best.pt", job=data["jobs"].get(name), runs_dir=farm.RUNS)
    best_race = min((race for race in row["races"] if race[1] == "finished"),
                    key=lambda race: race[2], default=None)
    result.update({
        "bestRace": best_race,
        "races": row["races"],
        "recentRaces": row["races"][-RECENT:],
        "canReplay": bool(best_race and model.is_file()),
        "replay": cached_job_replay(row, model),
    })
    raw_job = data["jobs"].get(name)
    last_model, _ = job_replay_model(name, "last", job=raw_job)
    farthest_model, farthest_fallback = job_replay_model(name, "farthest", job=raw_job)
    result.update({
        "progress": job_progress(name, job=raw_job),
        "lastReplay": cached_job_replay(row, last_model, source="last") if last_model else None,
        "farthestReplay": cached_job_replay(row, farthest_model, source="farthest") if farthest_model else None,
        "canLastReplay": bool(last_model),
        "canFarthestReplay": bool(farthest_model),
        "lastReplaySnapshot": bool(last_model and last_model.name == EVAL_SNAPSHOT),
        "farthestFallback": farthest_fallback,
    })
    return result


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def job_best_seconds(row):
    return min((race[2] for race in (row.get("races") or []) if race[1] == "finished"), default=None)


REPLAY_LABELS = {"best": "최고 기록", "last": "마지막", "farthest": "최장 거리"}
REPLAY_MODELS = {"best": "best.pt", "last": "last.pt", "farthest": "farthest.pt"}
EVAL_SNAPSHOT = "eval.pt"
JOB_REPLAY_SECONDS = 300.0


def job_progress(name, job=None):
    """The last and the furthest timed evaluation in a run's progress.csv."""
    path = model_store.output_path(name, "progress.csv", job=job, runs_dir=farm.RUNS)

    def read():
        try:
            lines = path.read_text("utf-8").splitlines()
            if len(lines) < 2:
                return None
            header = lines[0].split(",")
            rows = []
            for line in lines[1:]:
                values = line.split(",")
                if len(values) < len(header):
                    continue
                entry = dict(zip(header, values))
                outcome = (entry.get("race_outcome") or "").strip()
                if not outcome:
                    continue
                try:
                    progress, round_number = float(entry["race_m"]), int(entry.get("round") or 0)
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    seconds = float(entry["race_s"]) if outcome == "finished" else None
                except (KeyError, TypeError, ValueError):
                    seconds = None
                try:
                    hours = float(entry["hours"])
                except (KeyError, TypeError, ValueError):
                    hours = None
                rows.append({"round": round_number, "hours": hours, "outcome": outcome,
                             "progress": progress, "seconds": seconds})
            if not rows:
                return None
            farthest = max(rows, key=lambda row: (row["progress"], row["round"]))
            return {"last": rows[-1], "farthest": farthest}
        except (OSError, ValueError, IndexError):
            return None
    return cached(("job_progress", name), stamp(path), read)


def job_replay_model(name, source, job=None):
    """The checkpoint for one replay source.

    A race shown as "the latest" must use the weights evaluation actually ran
    with.  last.pt keeps moving while training continues, so prefer the frozen
    eval.pt snapshot and fall back for tasks trained before it existed.
    """
    if source not in REPLAY_MODELS:
        return None, False
    eval_snap = model_store.weight_path(name, EVAL_SNAPSHOT, job=job, runs_dir=farm.RUNS)
    if source == "last" and eval_snap.is_file():
        return eval_snap, False
    model = model_store.weight_path(name, REPLAY_MODELS[source], job=job, runs_dir=farm.RUNS)
    if model.is_file():
        return model, False
    if source != "farthest":
        return None, False
    progress, last = job_progress(name, job=job), model_store.weight_path(name, "last.pt", job=job, runs_dir=farm.RUNS)
    if (progress and last.is_file()
            and progress["last"]["progress"] >= progress["farthest"]["progress"] - 1e-6):
        # The last evaluation is also the furthest; use the same frozen weights
        # that produced its progress number when the worker uploaded them.
        return (eval_snap if eval_snap.is_file() else last), True
    return None, False


def job_replay_key(row, seconds=None, source="best"):
    if source == "best":
        return f"{row['name']}-solo-{int(round(seconds * 1000))}"
    return f"{row['name']}-{source}"


def job_replay_path(row, model, seconds=None, source="best"):
    """A score-versioned cache: retraining reuses the replay until the task's best time improves."""
    if model is None or not model.is_file():
        return None
    if source == "best" and seconds is None:
        return None
    return config.LOCAL / "replays" / f"{job_replay_key(row, seconds, source)}-{file_digest(model)[:12]}.json"


def job_source_replay_entries(row, source):
    folder = config.LOCAL / "replays"
    if folder.is_dir() and source in REPLAY_LABELS and source != "best":
        pattern = re.compile(rf"^{re.escape(row['name'])}-{re.escape(source)}-[0-9a-f]+(?:-\d+)?\.json$")
        entries = [path for path in folder.glob(f"{row['name']}-{source}-*.json")
                   if pattern.match(path.name) and path.stat().st_size]
        return sorted(entries, key=lambda path: path.stat().st_mtime, reverse=True)
    return []


def job_replay_entries(row):
    folder = config.LOCAL / "replays"
    if not folder.is_dir():
        return []
    pattern = re.compile(rf"^{re.escape(row['name'])}-solo-(\d+)-[0-9a-f]+(?:-\d+)?\.json$")
    entries = []
    for path in folder.glob(f"{row['name']}-solo-*.json"):
        match = pattern.match(path.name)
        if match and path.stat().st_size:
            entries.append((path, int(match.group(1)) / 1000))
    return sorted(entries, key=lambda entry: entry[0].stat().st_mtime, reverse=True)


def replay_has_keys(path):
    """Whether a replay file carries the per-tick key record the player shows as fingering."""
    def read():
        try:
            return isinstance(json.loads(path.read_text("utf-8")).get("inputs"), dict)
        except (OSError, ValueError, AttributeError):
            return False
    try:
        version = (path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        return False
    return cached(("replay-keys", str(path)), version, read)


def replay_lacks_keys(replay):
    """A current replay cached before keys were recorded.

    It is rebuilt once from the same model instead of being reopened, so the
    player can show the fingering.  An outdated replay stays as it is: it is
    history, and the page already offers to regenerate it.
    """
    return bool(replay) and not replay.get("stale") and replay.get("keys") is False


def cached_job_replay(row, model=None, seconds=None, source="best"):
    if source != "best":
        entries = job_source_replay_entries(row, source)
        if not entries:
            return None
        path = entries[0]
        digest = file_digest(model)[:12] if model is not None and model.is_file() else None
        return {"id": hashlib.sha256(path.name.encode()).hexdigest()[:20], "name": path.stem,
                "cached": True, "stale": bool(digest and f"-{digest}" not in path.stem),
                "source": source, "keys": replay_has_keys(path)}
    seconds = job_best_seconds(row) if seconds is None else seconds
    if seconds is None:
        return None
    entries = job_replay_entries(row)
    if not entries:
        return None
    current_ms = int(round(seconds * 1000))
    path, replay_seconds = next(((entry, value) for entry, value in entries
                                 if int(round(value * 1000)) == current_ms), entries[0])
    stale = int(round(replay_seconds * 1000)) != current_ms
    return {"id": hashlib.sha256(path.name.encode()).hexdigest()[:20], "name": path.stem,
            "cached": True, "stale": stale, "seconds": replay_seconds, "current": seconds,
            "keys": replay_has_keys(path)}


def export_task_driver(model, out, track, name, laps, kart, source, seconds, race=race_options.DEFAULT, job=None):
    """Export one task model as the 82-input driver consumed by the eight-kart race probe."""
    spec = importlib.util.spec_from_file_location("_kart_task_export_policy",
                                                  config.LIVE / "export_policy.py")
    export_policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_policy)
    race = race_options.normalize(*race)

    def setting(key, default):
        try:
            cfg_path = model_store.output_path(source, "config.json", job=job, runs_dir=farm.RUNS)
            return json.loads(cfg_path.read_text("utf-8")).get(key, default)
        except (OSError, ValueError, AttributeError):
            return default

    export_policy.export(model, out, track, name, int(laps), float(seconds), source, {
        "kart": int(kart),
        "kartName": live_tools.kart_name(int(kart)),
        "finishDriftGuard": live_tools.training_finish_drift_guard(model_store.output_dir(source, job=job, runs_dir=farm.RUNS)),
        "finishAware": bool(setting("finish_aware", True)),
        "equalBranches": bool(setting("equal_branches", False)),
        **race_options.fields(race),
        "speed": race_options.speed(*race), "booster": race_options.booster(race[0]),
    })


_REPLAY_INPUT_KEYS = ["up", "down", "left", "right", "drift", "boost", "exceed"]


def _arch_supports_live_driver(arch):
    key = str(arch or "mlp_82").strip() or "mlp_82"
    try:
        return bool(model_registry.get_backbone(key).supports_live_driver)
    except Exception:
        return key in ("mlp_82", "mlp_82_wide")


def _inputs_from_trajectory(traj_data, tick_ms, max_ticks, repeat):
    """Convert a fingering trajectory JSON (keys or DrivingAction edges) into kart-race `inputs` format."""
    ticks_list = traj_data.get("ticks") if isinstance(traj_data, dict) else None
    if not isinstance(ticks_list, list) or not ticks_list:
        return None
    meta_tick_ms = max(1, int(tick_ms or 100))
    meta_max_ticks = max(0, int(max_ticks or 0))
    timing = traj_data.get("timing") if isinstance(traj_data, dict) else None
    native_tick_ms = timing.get("tickMs") if isinstance(timing, dict) else None
    native_repeat = timing.get("repeat") if isinstance(timing, dict) else None
    if isinstance(native_tick_ms, (int, float)) and not isinstance(native_tick_ms, bool) and native_tick_ms >= 1:
        key_tick_ms = max(1, int(native_tick_ms))
        if meta_max_ticks > 0:
            key_ticks = (meta_max_ticks * meta_tick_ms + key_tick_ms - 1) // key_tick_ms
        else:
            key_ticks = max(
                (int(round(float(row["timeMs"]) / key_tick_ms)) for row in ticks_list
                 if isinstance(row, dict) and isinstance(row.get("timeMs"), (int, float))),
                default=0,
            )
        has_native = True
    else:
        key_tick_ms = meta_tick_ms
        key_ticks = meta_max_ticks
        has_native = False
    edge_key = fingering.EDGE_KEY
    held_keys = {key: False for key in _REPLAY_INPUT_KEYS}
    per_frame = {}
    for row in ticks_list:
        if not isinstance(row, dict):
            continue
        t_ms = row.get("timeMs")
        if not isinstance(t_ms, (int, float)):
            continue
        keys = row.get("keys")
        edges = row.get("edges")
        if isinstance(keys, dict):
            for key in _REPLAY_INPUT_KEYS:
                held_keys[key] = bool(keys.get(key))
        elif isinstance(edges, list):
            for edge in edges:
                if not isinstance(edge, dict):
                    continue
                kname = edge_key.get(edge.get("action"))
                if kname is not None:
                    held_keys[kname] = bool(edge.get("down"))
        else:
            continue
        frame_tick = min(key_ticks, max(0, int(round(float(t_ms) / key_tick_ms))))
        mask = 0
        for bit, key in enumerate(_REPLAY_INPUT_KEYS):
            if held_keys.get(key):
                mask |= (1 << bit)
        per_frame[frame_tick] = mask
    changes = []
    held = 0
    for frame_tick in sorted(per_frame):
        mask = per_frame[frame_tick]
        if mask != held:
            held = mask
            changes.append([frame_tick, mask])
    if has_native:
        slot_repeat = 1 if key_tick_ms >= 50 else max(1, int(native_repeat or repeat or frequency.DEFAULT_REPEAT))
        return {
            "keys": list(_REPLAY_INPUT_KEYS),
            "tickMs": key_tick_ms,
            "ticks": key_ticks,
            "slots": [{"repeat": slot_repeat, "changes": changes}],
        }
    slot_repeat = 1 if key_tick_ms >= 50 else max(1, int(repeat or frequency.DEFAULT_REPEAT))
    return {
        "keys": list(_REPLAY_INPUT_KEYS),
        "slots": [{"repeat": slot_repeat, "changes": changes}],
    }


def _build_unified_job_replay(task, row, snapshot, output, track_name, laps, label):
    """Record a solo KSV via train.py --race for non-live-policy backbones and convert to kart-race JSON."""
    scratch = output.parent
    ksv_out = scratch / "solo.ksv"
    traj_out = scratch / "keys.json"
    merged_ksv = scratch / "merged.ksv"
    summary_out = scratch / "summary.json"
    arch = str(row.get("arch") or "").strip()
    repeat = int(row.get("repeat") or frequency.DEFAULT_REPEAT)
    task["text"] = f"{label} 모델({arch or '통합'})로 솔로 타임어택 리플레이를 녹화하는 중입니다..."
    race_cmd = [
        sys.executable, "-X", "utf8", "-u", str(HERE / "train.py"),
        "--map", row["map"], "--kart", str(row["kart"]), "--race", "--init", str(snapshot),
        "--repeat", str(repeat),
        "--ksv", str(ksv_out), "--ksv-name", str(row["name"])[:64],
        "--trajectory", str(traj_out),
        *race_options.cli_args(*row_race(row)),
    ]
    if arch:
        race_cmd.extend(["--arch", arch])
    raw_job = (hub_data().get("jobs") or {}).get(row["name"]) or {}
    if isinstance(raw_job.get("args"), list):
        mrt = newmap.option(raw_job, "--min-repress-ticks", "")
        if mrt != "":
            race_cmd.extend(["--min-repress-ticks", str(mrt)])
    env = {**os.environ, "KART_KSV_PARTIAL": "1"}
    done = subprocess.run(
        race_cmd, cwd=HERE, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=600,
    )
    if done.returncode != 0 or not ksv_out.is_file() or not ksv_out.stat().st_size:
        detail = (done.stdout + done.stderr).strip()[-2200:]
        raise RuntimeError("경기 리플레이 녹화에 실패했습니다." + (f"\n{detail}" if detail else ""))
    task["text"] = "녹화된 리플레이를 관전용 경기 형식으로 변환하는 중입니다..."
    merge_cmd = [
        spectate._node(), str(spectate.bundle()),
        "--input", str(ksv_out), "--label", str(row["name"]),
        "--player", str(row["name"])[:64],
        "--ksv", str(merged_ksv), "--race", str(output), "--summary", str(summary_out),
        "--laps", str(laps), "--track-name", track_name,
        "--kart", str(int(row["kart"])), "--kart-name", live_tools.kart_name(int(row["kart"]))[:64],
    ]
    merged = subprocess.run(
        merge_cmd, cwd=config.CLIENT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180,
    )
    if merged.returncode != 0 or not output.is_file():
        detail = (merged.stdout + merged.stderr).strip()[-2200:]
        raise RuntimeError("리플레이 형식 변환에 실패했습니다." + (f"\n{detail}" if detail else ""))
    race = json.loads(output.read_text("utf-8"))
    meta = race.setdefault("metadata", {})
    track_meta = meta.setdefault("track", {})
    if not track_meta.get("id"):
        track_meta["id"] = newmap.virtual_walls.base_track(row["map"])
    meta.setdefault("replay", {})["ksvSteering"] = True
    if traj_out.is_file():
        try:
            traj_data = json.loads(traj_out.read_text("utf-8"))
            inputs = _inputs_from_trajectory(traj_data, meta.get("tickMs", 100), meta.get("ticks", 0), repeat)
            if inputs is not None:
                race["inputs"] = inputs
        except (OSError, ValueError):
            pass
    return race


def build_job_replay(task, row, model, seconds, force=False, source="best", model_note=""):
    """Race one task's best model and publish the result into the replay library."""
    label = REPLAY_LABELS.get(source, "경기")
    cached = cached_job_replay(row, model, seconds, source)
    if cached and not force and not replay_lacks_keys(cached):
        task["replay"] = cached
        return {"ok": True, "text": f"{row['name']}: 기존 {label} 리플레이가 있어 캐시된 기록을 바로 엽니다."}
    if source == "best" and seconds is None:
        raise ValueError("이 작업에는 아직 완주 기록이 없어 최고 기록 리플레이를 생성할 수 없습니다.")
    map_row = newmap.find_map(row["map"], trainable=False)
    laps = int(map_row.get("laps") or 2)
    track_name = next((item.get("name", row["map"]) for item in newmap.maps()
                       if item["track"].lower() == row["map"].lower()), row["map"])
    config.LOCAL.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="job-replay-", dir=config.LOCAL) as scratch:
        scratch = Path(scratch)
        snapshot, driver, output = scratch / "best.pt", scratch / "driver.json", scratch / "race.json"
        shutil.copyfile(model, snapshot)
        suffix = f"-{int(time.time())}" if force else ""
        final = job_replay_path(row, snapshot, seconds, source)
        final = final.with_name(f"{final.stem}{suffix}{final.suffix}") if suffix else final
        if final.is_file() and final.stat().st_size and not force and replay_has_keys(final):
            replay = {"id": hashlib.sha256(final.name.encode()).hexdigest()[:20],
                      "name": final.stem, "cached": True, "source": source, "keys": True}
            task["replay"] = replay
            return {"ok": True, "text": f"{row['name']}: 기존 {label} 리플레이가 있어 캐시된 기록을 바로 엽니다."}
        use_unified = not _arch_supports_live_driver(row.get("arch", "mlp_82"))
        if not use_unified:
            task["text"] = f"{label} 모델을 경기용 AI 드라이버로 내보내는 중..."
            try:
                export_task_driver(snapshot, driver, row["map"], track_name, laps,
                                   row["kart"], row["name"], seconds if seconds is not None else 0.0, row_race(row),
                                   job=hub_data()["jobs"].get(row["name"]))
            except (ValueError, SystemExit):
                use_unified = True
        if use_unified:
            race = _build_unified_job_replay(task, row, snapshot, output, track_name, laps, label)
        else:
            task["text"] = "솔로 타임어택 리플레이를 생성하는 중입니다. 보통 10여 초 정도 걸립니다..."
            done = subprocess.run([
                sys.executable, "-X", "utf8", "-u", str(config.BENCH / "race_probe.py"),
                "--driver", str(driver), "--out", str(output), "--seconds", f"{JOB_REPLAY_SECONDS:g}", "--racers", "1",
                "--no-collisions", "--no-slipstream", "--no-catchup", "--faithful",
            ], cwd=config.BENCH, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            if done.returncode != 0 or not output.is_file():
                detail = (done.stdout + done.stderr).strip()[-2200:]
                raise RuntimeError("경기 리플레이 생성에 실패했습니다." + (f"\n{detail}" if detail else ""))
            race = json.loads(output.read_text("utf-8"))
        metadata = race.get("metadata") or {}
        race_track = (metadata.get("track") or {}).get("id", "")
        if race.get("format") != "kart-race" or \
                newmap.virtual_walls.base_track(race_track).lower() != newmap.virtual_walls.base_track(row["map"]).lower() or \
                len(race.get("participants") or []) != 1 or not race.get("frames"):
            raise ValueError("경기 리플레이 파일 형식이 올바르지 않아 리플레이 목록에 추가하지 않았습니다.")
        standings = race.get("standings") or [{}]
        finished = standings[0].get("outcome") == "finished"
        prev_replay = race.get("metadata", {}).get("replay")
        ksv_steering = bool(isinstance(prev_replay, dict) and prev_replay.get("ksvSteering"))
        race.setdefault("metadata", {})["replay"] = {
            "source": source, "job": row["name"], "partial": not finished,
            "progressM": standings[0].get("distance"), "lap": standings[0].get("lap"),
            **({"ksvSteering": True} if ksv_steering else {}),
        }
        output.write_text(json.dumps(race, ensure_ascii=False), "utf-8")
        final.parent.mkdir(parents=True, exist_ok=True)
        output.replace(final)
    race_seconds = int(metadata.get("ticks") or 0) * int(metadata.get("tickMs") or 16) / 1000
    distance = standings[0].get("distance")
    replay = {"id": hashlib.sha256(final.name.encode()).hexdigest()[:20],
              "name": final.stem, "cached": False, "stale": False, "keys": replay_has_keys(final),
              "source": source, "seconds": seconds, "current": seconds,
              "duration": race_seconds, "finished": finished, "distance": distance,
              "lap": standings[0].get("lap")}
    task["replay"] = replay
    if source == "best":
        text = f"{row['name']}: 솔로 타임어택 리플레이가 생성되었습니다({race_seconds:.2f}초). 여는 중입니다."
    elif finished:
        text = f"{row['name']}: {label} 리플레이가 생성되었습니다(완주 {float(seconds or race_seconds):.2f}초). 여는 중입니다."
    else:
        detail = f", 최장 {float(distance):.0f}m" if isinstance(distance, (int, float)) else ""
        text = f"{row['name']}: {label} 리플레이가 생성되었습니다(미완주, 녹화 {race_seconds:.2f}초{detail}). 여는 중입니다."
    return {"ok": True, "text": text + (f" {model_note}" if model_note else "")}


def start_job_replay(name, data=None, force=False, source="best"):
    data = hub_data() if data is None else data
    row = next((candidate for candidate in jobs(data) if candidate["name"] == name), None)
    if row is None:
        return {"ok": False, "text": "패널에서 이 작업을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    if source not in REPLAY_LABELS:
        return {"ok": False, "text": "알 수 없는 리플레이 소스입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    model, fallback = job_replay_model(name, source, job=data["jobs"].get(name))
    if model is None:
        if source == "farthest":
            return {"ok": False, "text": "이 작업은 학습 중 최장 진행 스냅샷이 저장되지 않았습니다. 한 번 더 학습한 뒤 생성할 수 있습니다."}
        return {"ok": False, "text": "이 작업은 아직 마지막 모델이 저장되지 않았습니다. 학습이 조금 더 진행된 뒤 리플레이를 생성해 주세요."}
    seconds = job_best_seconds(row) if source == "best" else None
    if source == "best" and seconds is None:
        return {"ok": False, "text": "이 작업에는 아직 완주 기록이 없어 최고 기록 리플레이를 생성할 수 없습니다."}
    label = REPLAY_LABELS[source]
    cached = cached_job_replay(row, model, seconds, source)
    if cached and not force and not replay_lacks_keys(cached):
        if source == "best":
            text = (f"{name}: 기존 리플레이({cached['seconds']:.2f}초)를 바로 엽니다. "
                    f"최고 기록이 {seconds:.2f}초로 갱신되었으니 필요하면 '다시 생성'을 눌러 주세요." if cached["stale"]
                    else f"{name}: 기존 최고 기록 경기 리플레이가 있어 캐시된 기록을 바로 엽니다.")
        else:
            text = (f"{name}: 모델 스냅샷이 갱신되었습니다. 이전 {label} 리플레이도 계속 볼 수 있으며 필요할 때 다시 생성할 수 있습니다."
                    if cached["stale"] else f"{name}: 기존 {label} 리플레이가 있어 캐시된 기록을 바로 엽니다.")
        return {"ok": True, "text": text, "replay": cached}
    note = ("이전 작업에서는 최장 진행 스냅샷을 별도로 저장하지 않았으며, 마지막 모델이 마침 최장 진행 기록이므로 마지막 모델을 사용합니다."
            if fallback else "")
    if source == "last" and model.name != EVAL_SNAPSHOT:
        note = ("이전 작업에서는 평가 스냅샷을 저장하지 않아 이번 리플레이는 현재 last.pt를 사용하며, "
                "'최근' 기록과 완전히 일치하지 않을 수 있습니다.")
    if replay_lacks_keys(cached) and not force:
        note = ("기존 리플레이에 키 입력 기록이 없어 같은 모델로 다시 생성했습니다. 플레이어에서 키 입력을 확인할 수 있습니다. " + note)
    key = ("job-replay", name) if source == "best" else ("job-replay", name, source)
    return background(key, f"{label} 리플레이 생성({name})", exclusive=True,
                      work_fn=lambda task: build_job_replay(
                          task, row, model, seconds, force, source=source, model_note=note))


def lineage(name):
    import task_lineage
    data = hub_data()
    found = task_lineage.build(name, data, farm.RUNS)
    if found is None:
        return None
    for node in found["nodes"]:
        nlog = model_store.output_path(node["name"], "log.txt", job=data["jobs"].get(node["name"]), runs_dir=farm.RUNS)
        races = cached(("races", node["name"]), stamp(nlog),
                       lambda n=node["name"]: newmap.races(n))
        node["best"] = min((seconds for _, outcome, seconds in races if outcome == "finished"), default=None)
    return found


def replay_old_rules(path):
    try:
        return json.loads(path.with_suffix(".rules.json").read_text("utf-8"))["rules"] != newmap.RULES
    except (OSError, ValueError, KeyError):
        return True


def verified_drivers(kart):
    """Times rerun under this kart's current resources, rather than historical training scores."""
    profile_path = newmap.CLIENT / "kart-profiles.json"
    paths = sorted(config.LIVE_DRIVERS.glob("*.json"))

    def read():
        try:
            profiles = json.loads(profile_path.read_text("utf-8"))
            profile = profiles["profiles"][str(kart)]
        except (OSError, ValueError, KeyError):
            return {}
        digest = hashlib.sha256(json.dumps({"profile": profile, "sources": profiles.get("sourceDigest")}, sort_keys=True).encode()).hexdigest()
        result = {}
        for path in paths:
            if path.name.endswith(("-ref.json", ".tmp.json")):
                continue
            try:
                data = json.loads(path.read_text("utf-8"))
                if data.get("kart", 0) == kart and data.get("profileDigest") == digest and data.get("rules", {}).get("visual"):
                    race = race_options.from_row(data)
                    result[(data["track"].lower(), int(data.get("repeat", frequency.DEFAULT_REPEAT)), *race)] = {
                        "seconds": data["seconds"], "source": data["source"],
                        "pageSeconds": data["seconds"] - data["tickMs"] / 1000}
            except (OSError, ValueError, KeyError):
                continue
        return result
    return cached(("verified-drivers", kart), (stamp(profile_path), tuple(stamp(path) for path in paths)), read)


def saved_driver_maps(race=None):
    """A saved AI driver is training history even if its original job is no longer in the hub."""
    paths = sorted(config.LIVE_DRIVERS.glob("*.json"))

    def read():
        found = set()
        for path in paths:
            if path.name.endswith(("-ref.json", ".tmp.json")):
                continue
            try:
                data = json.loads(path.read_text("utf-8"))
                if race is None or race_options.from_row(data) == race_options.normalize(*race):
                    found.add(data["track"].lower())
            except (OSError, ValueError, KeyError, AttributeError):
                continue
        return found
    return cached(("saved-driver-maps", race), tuple((path.name, stamp(path)) for path in paths), read)


def driver_inventory(data):
    paths = [newmap.CLIENT / "kart-profiles.json", *live_tools.DRIVERS.glob("*.json"),
             *live_tools.DRIVERS.glob("*.failed")]
    # Driver validity depends on the job arguments and saved best model. Hub
    # heartbeats and the active log do not change which driver is current.
    jobs_version = tuple(sorted((name, tuple(job.get("args", ())),
                                 stamp(model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS)))
                                for name, job in data["jobs"].items()))
    paths.extend(model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS) for name, job in data["jobs"].items())
    version = (jobs_version, tuple((str(path), stamp(path)) for path in paths),
               live_tools.driver_builder_digest())
    return cached("driver-inventory", version, lambda: live_tools.driver_inventory(data))


def cached_driver_inventory(data):
    """Build the first inventory off the overview request's critical path."""
    paths = [newmap.CLIENT / "kart-profiles.json", *live_tools.DRIVERS.glob("*.json"),
             *live_tools.DRIVERS.glob("*.failed")]
    jobs_version = tuple(sorted((name, tuple(job.get("args", ())),
                                 stamp(model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS)))
                                for name, job in data["jobs"].items()))
    paths.extend(model_store.weight_path(name, "best.pt", job=job, runs_dir=farm.RUNS) for name, job in data["jobs"].items())
    version = (jobs_version, tuple((str(path), stamp(path)) for path in paths),
               live_tools.driver_builder_digest())
    future = None
    with DRIVER_INVENTORY_LOCK:
        if version != DRIVER_INVENTORY["version"] and DRIVER_INVENTORY["future"] is None:
            future = PROBES.submit(driver_inventory, data)
            DRIVER_INVENTORY.update(version=version, future=future)
        value = DRIVER_INVENTORY["value"]
    if future is not None:
        def done(result, expected=version, expected_future=future):
            try:
                value = result.result()
            except Exception:
                value = []
            with DRIVER_INVENTORY_LOCK:
                if DRIVER_INVENTORY["future"] is expected_future:
                    if DRIVER_INVENTORY["version"] == expected:
                        DRIVER_INVENTORY["value"] = value
                    DRIVER_INVENTORY["future"] = None
        future.add_done_callback(done)
    return value


def driver_statuses(inventory, tasks):
    """Overlay only outcomes for the same model; new training results remain pending."""
    result = [dict(row) for row in inventory]
    latest = next((task for task in tasks if task["key"][0] == "driver-update-all"), None)
    if latest:
        for row in result:
            item = next((item for item in latest.get("items", []) if item["track"].lower() == row["track"].lower()
                         and item["kart"] == row["kart"]
                         and item.get("repeat", frequency.DEFAULT_REPEAT) == row.get("repeat", frequency.DEFAULT_REPEAT)
                         and row_race(item) == row_race(row)
                         and item.get("source") == row.get("source")
                         and item.get("trained") == row.get("trained")), None)
            if row["state"] != "current" and item:
                if item["state"] == "failed" or latest["state"] == "running" and item["state"] in ("waiting", "updating"):
                    row.update(state=item["state"], reason=item.get("reason", "AI 드라이버를 순차적으로 제작 중"))
    return result



TRASH_DIR = farm.HERE / "trash"


def _dir_size(path):
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def trash_summary():
    trash_stamp = stamp(TRASH_DIR)
    if trash_stamp is None:
        return {"count": 0, "bytes": 0, "path": str(TRASH_DIR)}

    def read():
        if not TRASH_DIR.is_dir():
            return {"count": 0, "bytes": 0, "path": str(TRASH_DIR)}
        entries = [p for p in TRASH_DIR.iterdir() if p.name not in (".DS_Store", "Thumbs.db")]
        return {"count": len(entries), "bytes": sum(_dir_size(p) for p in entries), "path": str(TRASH_DIR)}

    return cached("trash_summary", (str(TRASH_DIR), trash_stamp), read)


def _clean_autopilot_job(job_name):
    state_file = farm.STATE / "autopilot.json"
    if not state_file.is_file():
        return
    try:
        raw = json.loads(state_file.read_text("utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(raw, dict):
        return
    changed = False
    plans = raw.get("plans")
    if isinstance(plans, dict):
        for plan in plans.values():
            if not isinstance(plan, dict):
                continue
            for key in ("jobs", "current"):
                val = plan.get(key)
                if isinstance(val, list) and job_name in val:
                    plan[key] = [x for x in val if x != job_name]
                    changed = True
                elif isinstance(val, str) and val == job_name:
                    plan[key] = None
                    changed = True
    if changed:
        tmp = state_file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), "utf-8")
            os.replace(tmp, state_file)
        except OSError:
            tmp.unlink(missing_ok=True)


def _evict_job_caches(job_name, moved_paths=()):
    prefixes = set()
    for p in moved_paths:
        prefixes.add(os.path.normcase(str(p)))
        try:
            prefixes.add(os.path.normcase(str(Path(p).resolve())))
        except OSError:
            pass
    with LOCK:
        for key in list(CACHE):
            if isinstance(key, tuple) and len(key) >= 2 and key[1] == job_name:
                CACHE.pop(key, None)
    if prefixes:
        with STAMP_LOCK:
            for key in list(STAMP_CACHE):
                norm = os.path.normcase(key)
                if any(norm == pref or norm.startswith(pref + os.sep) for pref in prefixes):
                    STAMP_CACHE.pop(key, None)
                    STAMP_FUTURES.pop(key, None)


def _is_connection_refused(err):
    import errno
    seen = set()
    cur = err
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (urllib.error.HTTPError, TimeoutError)):
            return False
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, OSError):
            if cur.errno in (errno.ECONNREFUSED, 10061) or getattr(cur, "winerror", None) == 10061:
                return True
        reason = getattr(cur, "reason", None)
        if reason is not None and reason is not cur:
            cur = reason
            continue
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _hub_admin_call(body):
    try:
        resp = farm.ask(body)
    except (SystemExit, OSError) as err:
        if _is_connection_refused(err):
            return True, None
        raise ValueError(str(err) or "작업 허브 요청 실패") from None
    if isinstance(resp, dict) and resp.get("error"):
        raise ValueError(resp["error"])
    return False, resp


def trash_job(job_name):
    if not isinstance(job_name, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,160}", job_name) or ".." in job_name:
        raise ValueError("유효하지 않은 작업명입니다.")
    data = hub_data()
    hub_job = (data.get("jobs") or {}).get(job_name)
    if hub_job and hub_job.get("status") in ("queued", "running", "stopping"):
        raise ValueError("실행 중이거나 대기 중인 작업은 휴지통으로 이동할 수 없습니다. 먼저 중지해 주세요.")
    removed_hub_job = None
    if hub_job is not None:
        hub_offline, resp = _hub_admin_call({"cmd": "delete-job", "job": job_name})
        if not hub_offline:
            removed_hub_job = resp.get("job") if isinstance(resp, dict) and isinstance(resp.get("job"), dict) else hub_job
        else:
            hub_file = farm.STATE / "hub.json"
            if hub_file.is_file():
                raw = json.loads(hub_file.read_text("utf-8"))
                removed_hub_job = (raw.get("jobs") or {}).pop(job_name, None)
                tmp = hub_file.with_name(f"hub.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), "utf-8")
                os.replace(tmp, hub_file)
    candidates = []
    seen_paths = set()

    def add_candidate(bucket, path):
        if not path or not path.exists():
            return
        try:
            key = os.path.normcase(str(path.resolve()))
        except OSError:
            key = os.path.normcase(str(path))
        if key in seen_paths:
            return
        seen_paths.add(key)
        candidates.append((bucket, path))

    add_candidate("runs", farm.RUNS / job_name)
    add_candidate("pack-runs", farm.HERE / "pack" / "runs" / job_name)
    local_worker_dir = farm.HERE / "local-worker"
    if local_worker_dir.is_dir():
        for child in sorted(local_worker_dir.iterdir()):
            add_candidate(f"worker-{child.name}-runs", child / "runs" / job_name)
    job_for_path = removed_hub_job if isinstance(removed_hub_job, dict) else hub_job
    try:
        model_dir = model_store.resolve_model_dir(job_name, job=job_for_path, runs_dir=farm.RUNS, create=False)
    except ValueError:
        model_dir = None
    if model_dir is not None:
        bucket = "models" if model_store.is_canonical_model_dir(model_dir) else "runs"
        add_candidate(bucket, model_dir)
    if removed_hub_job is None and not candidates:
        raise KeyError("해당 작업 기록이나 모델 파일을 찾을 수 없습니다.")
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest_root = TRASH_DIR / f"{stamp}__{job_name}"
    suffix = 1
    while dest_root.exists():
        suffix += 1
        dest_root = TRASH_DIR / f"{stamp}__{job_name}_{suffix}"
    dest_root.mkdir(parents=True, exist_ok=True)
    moved = []
    moved_paths = []
    total_bytes = 0
    for bucket, src in candidates:
        bucket_dir = dest_root / bucket
        bucket_dir.mkdir(parents=True, exist_ok=True)
        total_bytes += _dir_size(src)
        shutil.move(str(src), str(bucket_dir / src.name))
        moved.append({"bucket": bucket, "from": str(src)})
        moved_paths.append(src)
    meta = {
        "name": job_name,
        "trashedAt": time.time(),
        "hubJob": removed_hub_job,
        "moved": moved,
        "bytes": total_bytes,
    }
    (dest_root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
    _evict_job_caches(job_name, moved_paths)
    _clean_autopilot_job(job_name)
    return {
        "ok": True,
        "name": job_name,
        "moved": len(moved),
        "bytes": total_bytes,
        "trashDir": str(dest_root),
        "trash": trash_summary(),
    }


def empty_trash():
    if not TRASH_DIR.is_dir():
        return {"ok": True, "count": 0, "freedBytes": 0, "trash": trash_summary()}
    entries = [p for p in TRASH_DIR.iterdir() if p.name not in (".DS_Store", "Thumbs.db")]
    freed = 0
    count = 0
    for entry in entries:
        freed += _dir_size(entry)
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        count += 1
    return {"ok": True, "count": count, "freedBytes": freed, "trash": trash_summary()}


def _arg_from_list(args, flag):
    if not isinstance(args, list):
        return None
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return args[i + 1]
        if isinstance(tok, str) and tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _resolve_trash_entry(trash_id):
    if not isinstance(trash_id, str) or not trash_id or "/" in trash_id or "\\" in trash_id or ".." in trash_id:
        raise ValueError("유효하지 않은 휴지통 항목 ID입니다.")
    entry = (TRASH_DIR / trash_id).resolve()
    try:
        entry.relative_to(TRASH_DIR.resolve())
    except ValueError:
        raise ValueError("유효하지 않은 휴지통 경로입니다.")
    if not entry.exists():
        raise KeyError("해당 휴지통 항목을 찾을 수 없습니다.")
    return entry


def list_trash_items():
    if not TRASH_DIR.is_dir():
        return []
    existing_jobs = set((hub_data().get("jobs") or {}).keys())
    items = []
    for entry in TRASH_DIR.iterdir():
        if entry.name in (".DS_Store", "Thumbs.db"):
            continue
        meta = {}
        meta_file = entry / "meta.json"
        if entry.is_dir() and meta_file.is_file():
            try:
                raw = json.loads(meta_file.read_text("utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except (OSError, ValueError):
                pass
        name = str(meta.get("name") or (entry.name.split("__", 1)[1] if "__" in entry.name else entry.name))
        trashed_at = meta.get("trashedAt")
        if not isinstance(trashed_at, (int, float)):
            try:
                trashed_at = entry.stat().st_mtime
            except OSError:
                trashed_at = 0
        hub_job = meta.get("hubJob") if isinstance(meta.get("hubJob"), dict) else None
        moved = meta.get("moved") if isinstance(meta.get("moved"), list) else []
        conflict = name in existing_jobs or any(
            isinstance(m, dict) and m.get("from") and Path(str(m["from"])).exists() for m in moved
        )
        args = hub_job.get("args") if hub_job else []
        items.append({
            "id": entry.name,
            "name": name,
            "trashedAt": trashed_at,
            "bytes": _dir_size(entry),
            "map": _arg_from_list(args, "--map") or "",
            "kart": _arg_from_list(args, "--kart") or "",
            "status": (hub_job.get("status") if hub_job else "") or "",
            "movedCount": len(moved),
            "hasHubJob": bool(hub_job),
            "conflict": conflict,
        })
    items.sort(key=lambda x: (x.get("trashedAt") or 0, x.get("id") or ""), reverse=True)
    return items


def restore_trash_item(trash_id):
    entry = _resolve_trash_entry(trash_id)
    meta_file = entry / "meta.json"
    if not meta_file.is_file():
        raise ValueError("복구 메타데이터(meta.json)가 없어 자동 복구할 수 없습니다.")
    meta = json.loads(meta_file.read_text("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("복구 메타데이터 형식이 올바르지 않습니다.")
    job_name = str(meta.get("name") or "").strip()
    if not job_name:
        raise ValueError("복구할 작업 이름이 비어 있습니다.")
    hub_job = meta.get("hubJob") if isinstance(meta.get("hubJob"), dict) else None
    moved = meta.get("moved") if isinstance(meta.get("moved"), list) else []
    data = hub_data()
    if hub_job is not None and job_name in (data.get("jobs") or {}):
        raise ValueError(f"'{job_name}' 작업이 이미 목록에 존재해 복구할 수 없습니다.")
    plans = []
    for item in moved:
        if not isinstance(item, dict):
            continue
        bucket = str(item.get("bucket") or "")
        orig_from = str(item.get("from") or "")
        if not bucket or not orig_from:
            continue
        dest_path = Path(orig_from)
        src_path = entry / bucket / dest_path.name
        if not src_path.exists():
            continue
        if dest_path.exists():
            raise ValueError(f"복구 대상 경로가 이미 존재합니다: {dest_path}")
        plans.append((src_path, dest_path))
    hub_registered = False
    hub_offline = False
    prev_hub_raw = None
    if hub_job is not None:
        hub_offline, _resp = _hub_admin_call({"cmd": "restore-job", "job": job_name, "record": hub_job})
        if hub_offline:
            hub_file = farm.STATE / "hub.json"
            prev_hub_raw = hub_file.read_text("utf-8") if hub_file.is_file() else None
            raw = json.loads(prev_hub_raw) if prev_hub_raw is not None else {"jobs": {}, "workers": {}}
            restored_rec = dict(hub_job)
            if restored_rec.get("status") in ("queued", "running", "stopping"):
                restored_rec["status"] = "stopped"
            raw.setdefault("jobs", {})[job_name] = restored_rec
            hub_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = hub_file.with_name(f"hub.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), "utf-8")
            os.replace(tmp, hub_file)
        hub_registered = True
    moved_back = []
    try:
        for src_path, dest_path in plans:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_path), str(dest_path))
            moved_back.append((src_path, dest_path))
    except Exception:
        for src_path, dest_path in reversed(moved_back):
            try:
                src_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest_path), str(src_path))
            except OSError:
                pass
        if hub_registered:
            if hub_offline:
                try:
                    hub_file = farm.STATE / "hub.json"
                    if prev_hub_raw is None:
                        hub_file.unlink(missing_ok=True)
                    else:
                        tmp = hub_file.with_name(f"hub.{os.getpid()}.tmp")
                        tmp.write_text(prev_hub_raw, "utf-8")
                        os.replace(tmp, hub_file)
                except OSError:
                    pass
            else:
                try:
                    farm.ask({"cmd": "delete-job", "job": job_name})
                except (SystemExit, OSError, ValueError):
                    pass
        raise
    restored_files = len(moved_back)
    shutil.rmtree(entry, ignore_errors=True)
    _evict_job_caches(job_name, [dest_path for _, dest_path in plans])
    return {
        "ok": True,
        "id": trash_id,
        "name": job_name,
        "restoredFiles": restored_files,
        "trash": trash_summary(),
    }


def delete_trash_item(trash_id):
    entry = _resolve_trash_entry(trash_id)
    freed = _dir_size(entry)
    name = entry.name.split("__", 1)[1] if "__" in entry.name else entry.name
    meta_file = entry / "meta.json"
    if entry.is_dir() and meta_file.is_file():
        try:
            raw = json.loads(meta_file.read_text("utf-8"))
            if isinstance(raw, dict) and raw.get("name"):
                name = str(raw["name"])
        except (OSError, ValueError):
            pass
    if entry.is_dir():
        shutil.rmtree(entry)
    else:
        entry.unlink()
    return {
        "ok": True,
        "id": trash_id,
        "name": name,
        "freedBytes": freed,
        "trash": trash_summary(),
    }


def overview(kart=0, global_only=False, race=race_options.DEFAULT):
    """Scores for one kart, with machine occupancy and map training presence shared across all karts."""
    race = race_options.normalize(*race)
    hub = port_status(farm.PORT)
    live = port_status(LIVE_PORT)
    web = live if WEB_PORT == LIVE_PORT else port_status(WEB_PORT)
    data, now = hub_data(), time.time()
    all_rows = jobs(data)  # 机器忙不忙是全局事实：别的车型的任务也在占着机器，不能因为切了车型就当成空闲
    matches_race = lambda row: row_race(row) == race
    rows = [row for row in all_rows if row["kart"] == kart and matches_race(row)]
    trained_any = set() if global_only else {row["map"].lower() for row in all_rows if matches_race(row)}
    active_any = set() if global_only else {row["map"].lower() for row in all_rows
                                            if row["active"] and matches_race(row)}
    if not global_only:
        trained_any.update(track.lower() for _, track, _ in newmap.replays(None, race=race))
        trained_any.update(saved_driver_maps(race))
    machines, here = [], not newmap.trains_here()  # this computer only hands out work, unless it was told to train too
    workers = data["workers"].items()
    if farm.LOCAL_ONLY:
        workers = ((name, machine) for name, machine in workers if farm.is_local_worker(name, machine))
    busy_by_machine = {}
    for row in all_rows:
        if row["active"]:
            busy_by_machine.setdefault(row["machine"], []).append(row)
    for name, machine in workers:
        if machine.get("retired"):
            continue
        busy = busy_by_machine.get(name, [])
        slots = farm.capacity(machine)
        machines.append({"name": name, "local": here and machine.get("address") == "127.0.0.1",
                         "localWorker": farm.is_local_worker(name, machine), "address": machine.get("address", "?"),
                         "cpus": machine.get("info", {}).get("cpus"), "approved": machine["approved"],
                         "online": now - machine.get("seen", 0) < SILENT,
                         "slots": slots, "available": max(0, slots - len(busy)),
                         "mode": "parallel",
                         "adaptive": machine.get("info", {}).get("worker_version", 0) >= 6,
                         "loadBalance": ((machine["load_balance"].get("reason", "")
                                          + f" · 작업당 {machine['load_balance']['workers']}×{192 // machine['load_balance']['workers']}")
                                         if machine.get("load_balance", {}).get("workers") else ""),
                         "resourceWait": machine.get("resource_wait", ""),
                         "runtime": machine.get("python_runtime", {}),
                         "environmentManage": machine.get("info", {}).get("worker_version", 0) >= 7,
                         "environmentState": machine.get("python_setup_state", "unknown"),
                         "environmentPending": machine.get("python_setup_request", 0) > machine.get("python_setup_ack", 0),
                         "running": sum(row["status"] != "queued" for row in busy),
                         "queued": sum(row["status"] == "queued" for row in busy),
                         "jobs": [{"name": row["name"], "kart": row["kart"], "status": row["status"]} for row in busy],
                         "job": busy[0]["name"] if busy else None,
                         "jobKart": busy[0]["kart"] if busy else None})
    # Running jobs are a global fact: the current-task module must show them even
    # when no draft map or kart is selected. Carry the same training facts the
    # detail table uses, plus a compact view of the parent task they started from.
    active_jobs = [{key: row.get(key) for key in (
                        "name", "map", "kart", "machine", "best", "hours", "planned", "seed", "submitted", "started",
                        "stage", "status", "statusText", "extras", "finishMode", "pace", "live", "recent",
                        "collisions", "links", "resources", "oldRules", "init", "start", "imported", "last",
                        "model", "lastUpdate", "repeat", "frequency", "mode", "speedVersion", "speedTier",
                        "build", "buildLabel", "pet", "petLabel", "speed", "evolution",
                        "trainMode", "arch", "baseModel", "loraRank", "cohortSummary", "modelDir", "outputDir",
                        "hasLoraBest", "hasLoraLast", "after", "afterWhich", "afterResolved", "waitReason",
                        "shortcutStart", "shortcutStartProb")}
                    | {"active": True, "lastRace": row["races"][-1] if row.get("races") else None,
                       "races": row.get("races") or [],
                       "recentTimes": [seconds for _, outcome, seconds in (row.get("races") or [])
                                       if outcome == "finished"][-RECENT:]}
                    for row in all_rows if row.get("active")]
    rows_by_name = {row["name"]: row for row in all_rows}
    for job in active_jobs:
        start = job.get("start")
        parent = rows_by_name.get(start[0]) if start else None
        job["parent"] = ({"name": parent["name"], "which": start[1] if len(start) > 1 else "best",
                          "best": parent.get("best"), "hours": parent.get("hours"),
                          "planned": parent.get("planned"), "started": parent.get("started"),
                          "status": parent.get("statusText") or parent.get("status")}
                         if parent else None)
    kart_names = {entry["id"]: entry["name"] for entry in karts()}
    map_names = {row["track"].lower(): row.get("name", "") for row in newmap.maps()}
    for job in active_jobs:
        job["kartName"] = kart_names.get(job["kart"], f"카트 {job['kart']}")
        job["mapName"] = map_names.get(job["map"].lower(), job["map"])
    with LOCK:
        sorted_tasks = sorted(TASKS.values(), key=lambda task: -task["started"])
        top_tasks = [json.loads(json.dumps(task)) for task in sorted_tasks[:6]]
        driver_updates = [json.loads(json.dumps(task)) for task in sorted_tasks
                          if task["key"][0].startswith("driver-update")][:6]
        latest_driver_all = next(
            (json.loads(json.dumps(task)) for task in sorted_tasks if task["key"][0] == "driver-update-all"),
            None,
        )
    # The current-task page uses the global overview, but it also owns the
    # "update all drivers" control. Include the compact inventory there too;
    # it is cached and built off the request path, so this does not add a
    # blocking scan of every saved model.
    inventory = driver_statuses(cached_driver_inventory(data), [latest_driver_all] if latest_driver_all else [])
    compact_inventory = [{key: row[key] for key in ("track", "kart", "repeat", "mode", "speedVersion",
                                                    "speedTier", "build", "state", "reason")
                          if key in row}
                         for row in inventory]
    inventory_by_key = {}
    for row in inventory:
        ikey = (row["track"].lower(), row["kart"],
                row.get("repeat") or frequency.DEFAULT_REPEAT, row_race(row))
        inventory_by_key.setdefault(ikey, row)
    for job in active_jobs:
        jkey = (job["map"].lower(), job["kart"],
                job.get("repeat") or frequency.DEFAULT_REPEAT, row_race(job))
        job["driver"] = inventory_by_key.get(jkey, {"state": "untrained", "reason": "사용 가능한 완주 모델이 아직 없음"})
    active_jobs.sort(key=lambda job: job["name"])
    base_models = model_store.list_base_models(hub_jobs=data["jobs"])
    local_worker_rec = next((rec for wname, rec in (data.get("workers") or {}).items() if farm.is_local_worker(wname, rec)), None)
    gpu_profiles = farm.read_gpu_profiles(local_worker_rec) if hasattr(farm, "read_gpu_profiles") else {"gpu": "", "fp32": None, "bf16": None, "oom": {"fp32": [], "bf16": []}}
    if global_only:
        return {"hub": hub, "web": web, "webPort": WEB_PORT, "live": live, "livePort": LIVE_PORT,
                "panelPort": PORT, "workerPort": WORKER_DASHBOARD_PORT,
                "aiExport": cached_live_status(live), "join": "" if farm.LOCAL_ONLY else f"irm http://{lan_address()}:{farm.PORT}/join | iex",
                "localOnly": farm.LOCAL_ONLY,
                "panelSettings": load_panel_settings(),
                "machines": machines, "maps": [], "staticVersion": static_version(), "activeJobs": active_jobs,
                "baseModels": base_models, "gpuProfiles": gpu_profiles,
                "recentWindow": RECENT, "autopilot": autopilot_view(all_rows), "coach": coach_summary(),
                "jobs": [overview_job(row, kart_names, map_names) for row in all_rows],
                "tasks": top_tasks, "canUpdateDrivers": True, "driverInventory": compact_inventory,
                "serviceStartup": dict(SERVICE_STARTUP), "trash": trash_summary(), "driverUpdates": driver_updates}
    # rows are already filtered to this kart, so all three buckets below are kart-isolated by construction.
    best, old, active = {}, {}, set()
    for row in rows:
        track = row["map"].lower()
        if row["best"] is not None:
            times = old if row["oldRules"] else best
            times[track] = min(times.get(track, math.inf), row["best"])
        if row["active"]:
            active.add(track)
    for path, track, ms in newmap.replays(kart, race=race):
        times = old if replay_old_rules(path) else best
        key = track.lower()
        times[key] = min(times.get(key, math.inf), ms / 1000)
    for (key, _, *driver_race), driver in verified_drivers(kart).items():
        if tuple(driver_race) != race:
            continue
        best[key] = min(best.get(key, math.inf), driver["seconds"])
    own, known = own_records(), {row["track"].lower(): row for row in newmap.maps()}
    races = [row for row in race_tracks() if not row.get("virtual")]

    def card(track, row, static=False):
        key = track.lower()
        result = {"track": track, "best": best.get(key, old.get(key)), "bestOld": key not in best and key in old,
                  "active": key in active, "trainedAny": key in trained_any, "activeAny": key in active_any,
                  "ran": key in own, "own": own[key][1] if key in own else None,
                  "name": row.get("name") or track}
        if static:
            result.update({"laps": row.get("laps"),
                           "kind": newmap.KINDS.get(row.get("gameType"), row.get("gameType", "")),
                           "trainable": bool(row.get("trainable")),
                           "why": "" if row.get("trainable") else newmap.why_not(row) if row else "학습 환경 리소스에 이 트랙이 없습니다(설치된 게임보다 리소스 버전이 낮음)"})
        return result
    listed = {row["track"].lower() for row in races}
    maps = [card(row["track"], row) for row in races] + [card(track, known.get(key, {})) for key, (track, _) in own.items() if key not in listed]
    maps = [row for row in maps if row["best"] is not None or row["active"] or row["trainedAny"] or row["activeAny"] or row["ran"]]
    # The full inventory is only needed to count pending combinations. Keep
    # model provenance out of every active job row and the recurring overview.
    for job in active_jobs:
        job["driver"] = {key: job["driver"][key] for key in ("track", "kart", "state", "reason", "repeat",
                                                             "mode", "speedVersion", "speedTier", "build")
                         if key in job["driver"]}
    return {"hub": hub, "web": web, "webPort": WEB_PORT,
            "live": live, "livePort": LIVE_PORT, "panelPort": PORT, "workerPort": WORKER_DASHBOARD_PORT,
            # Without the page running, asking it would only wait for the timeout.
            "aiExport": cached_live_status(live),
            "join": "" if farm.LOCAL_ONLY else f"irm http://{lan_address()}:{farm.PORT}/join | iex",
            "localOnly": farm.LOCAL_ONLY, "machines": machines, "maps": maps,
            "staticVersion": static_version(), "activeJobs": active_jobs, "baseModels": base_models, "gpuProfiles": gpu_profiles, "recentWindow": RECENT,
            "autopilot": autopilot_view(all_rows), "coach": coach_summary(),
            "jobs": [overview_job(row, kart_names, map_names) for row in all_rows],
            "tasks": top_tasks, "canUpdateDrivers": True, "driverInventory": compact_inventory,
            "serviceStartup": dict(SERVICE_STARTUP), "trash": trash_summary(),
            "driverUpdates": driver_updates}


def own_recording(track, made_set=None):
    """(what the game has for a map: "none", "own" or "ai"; that file; the player's own recording of the map or None)."""
    current, aside = newmap.game_recording(track)
    if not current:
        holds = "none"
    else:
        digests = newmap.made() if made_set is None else made_set
        holds = "ai" if newmap.digest(current) in digests else "own"
    return holds, current, current if holds == "own" else aside[-1] if aside else None


def own_records():
    """{track in lower case: (track, seconds or None)} for every map the player has a recording of in the game. Read again
    whenever the game saves or a recording is swapped, so a race just driven shows up within one refresh of the page."""
    folder = newmap.player_folder()
    files = sorted(folder.glob("*.ksv*")) if folder.is_dir() else []

    def read():
        found = {}
        made_set = newmap.made()
        for path in files:
            track, _, number = path.name.split(".ksv")[0].rpartition("_")
            if track and number.isdigit() and track.lower() not in found:
                own = own_recording(track, made_set=made_set)[2]
                if own:
                    found[track.lower()] = (track, seconds_of(own, track))
        return found
    return cached("own", (tuple((path.name, stamp(path)) for path in files), stamp(newmap.MADE)), read)


def seconds_of(path, track):
    """The time a recording was driven in. Nothing else of its header leaves this function: it names the player."""
    def read():
        run = subprocess.run(["node", "ksv-info.mjs", str(path), track], cwd=newmap.CLIENT, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        found = re.search(r"time=([\d.]+) s", run.stdout)
        return float(found[1]) if run.returncode == 0 and found else None
    return cached(("seconds", str(path)), stamp(path), read)


def borrowable(track, kart, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT,
               *, all_jobs=None, kart_names=None, hub_jobs=None):
    """Karts with a finished model on this track: candidates to borrow a starting line from.

    A kart qualifies only if it actually has a saved best.pt with a real finished time, so you can never borrow
    an empty or borrowed-but-unproven model. A build belongs to one kart, so the line always comes from a
    stock-kart model of the same mode and speed. The current kart is excluded while it is stock (borrowing from
    yourself is pointless); with a build selected, its own stock model is the most useful line to start from.
    """
    race = race_options.normalize(*race)
    stock, built = race[:3], bool(race_options.build_of(race))
    if all_jobs is None:
        data = hub_data()
        all_jobs = jobs(data)
        hub_jobs = data["jobs"]
    by_kart = {}
    track_lc = track.lower()
    for job in all_jobs:
        if job["map"].lower() != track_lc or (job["kart"] == kart and not built) or job["best"] is None \
                or job["repeat"] != repeat or row_race(job) != stock:
            continue
        raw_job = hub_jobs.get(job["name"]) if hub_jobs else None
        if not model_store.weight_path(job["name"], "best.pt", job=raw_job, runs_dir=farm.RUNS).exists():
            continue
        other = job["kart"]
        by_kart[other] = min(by_kart.get(other, math.inf), job["best"])
    names = kart_names if kart_names is not None else {entry["id"]: entry["name"] for entry in karts()}
    return [{"id": k, "name": names.get(k, f"카트 {k}") + ("(현재 카트 순정)" if k == kart else ""), "seconds": s}
            for k, s in sorted(by_kart.items(), key=lambda item: (item[0] != kart, item[1]))]


def replay_job(ms, names):
    """The job a replay was driven by, when it is one of `names`: newmap.py replay leaves the model it raced beside the
    replay as <job>-<seconds>s.pt."""
    suffix = f"-{ms / 1000:.3f}s.pt"
    return next((path.name[:-len(suffix)] for path in newmap.GHOSTS.glob(f"*{suffix}") if path.name[:-len(suffix)] in names), None)


def detail(track, kart=0, repeat=frequency.DEFAULT_REPEAT, race=race_options.DEFAULT):
    race = race_options.normalize(*race)
    row = next(row for row in tracks() if row["track"] == track)
    holds, current, own = own_recording(track)
    data = hub_data()
    all_jobs_list = jobs(data)
    track_lc = track.lower()
    all_map_rows = [job for job in all_jobs_list if job["map"].lower() == track_lc]
    race_rows = [job for job in all_map_rows if row_race(job) == race]
    rows = [job for job in race_rows if job["kart"] == kart]
    kart_names = {entry["id"]: entry["name"] for entry in karts()}
    grouped_by_kart = {}
    for job in race_rows:
        if job["repeat"] == repeat:
            grouped_by_kart.setdefault(job["kart"], []).append(job)
    driver_re = re.compile(rf"^{re.escape(track)}_(AI(?:-k\d+)?)(?:[-_])")
    replays_by_driver = {}
    for path, trk, ms in newmap.replays(None, track, repeat=repeat, race=race):
        m = driver_re.match(path.name)
        if m:
            replays_by_driver.setdefault(m.group(1), []).append((path, trk, ms))
    all_karts = []
    map_best = min((job["best"] for job in race_rows
                    if job["best"] is not None and job["repeat"] == repeat
                    ), default=None)
    for kart_id in sorted(kart_names):
        grouped = grouped_by_kart.get(kart_id, [])
        kart_replays = replays_by_driver.get(newmap.replay_driver(kart_id), [])
        replay_best = min((ms / 1000 for _, _, ms in kart_replays), default=None)
        candidates = [value for value in (min((job["best"] for job in grouped if job["best"] is not None), default=None), replay_best) if value is not None]
        if candidates:
            map_best = min(map_best, *candidates) if map_best is not None else min(candidates)
        all_karts.append({"id": kart_id, "name": kart_names.get(kart_id, f"카트 {kart_id}"),
                          "active": sum(job["active"] for job in grouped),
                          "jobs": [{"name": job["name"], "active": job["active"], "statusText": job["statusText"],
                                    "best": job["best"], "hours": job["hours"], "planned": job["planned"],
                                    "machine": job["machine"]} for job in grouped],
                          "best": min((job["best"] for job in grouped if job["best"] is not None), default=None)})
    names = {job["name"] for job in rows if job["repeat"] == repeat}
    current_kart_replays = replays_by_driver.get(newmap.replay_driver(kart), [])
    replays = sorted(({"file": path.name, "seconds": ms / 1000, "job": replay_job(ms, names),
                       "oldRules": replay_old_rules(path), "repeat": newmap.replay_repeat(path)}
                      for path, _, ms in current_kart_replays),
                     key=lambda replay: replay["seconds"])
    probes = [{"file": path.name, "seconds": ms / 1000, "diagnostic": True,
               "repeat": newmap.replay_repeat(path)}
              for path, _, ms in newmap.probe_replays(kart, track, repeat=repeat, race=race)]
    first = newmap.latest_first_job(track, kart, data, repeat=repeat, race=race)
    first_checkpoint = newmap.latest_first_checkpoint(track, kart, data, repeat=repeat, race=race)
    base_track_lc = newmap.virtual_walls.base_track(track).lower()
    variant_models = [
        {
            "name": job["name"],
            "map": job["map"],
            "kart": job["kart"],
            "repeat": job["repeat"],
            "mode": job["mode"],
            "speedVersion": job["speedVersion"],
            "speedTier": job["speedTier"],
            "build": job["build"],
            "pet": job["pet"],
            "model": bool(job.get("model")),
            "last": bool(job.get("last")),
            "best": job["best"],
            "imported": job.get("imported"),
            "submitted": job.get("submitted"),
            "isSiblingVariant": newmap.virtual_walls.base_track(job["map"]).lower() == base_track_lc,
        }
        for job in all_jobs_list
        if job["map"].lower() != track_lc
        and job.get("trainMode") != "base"
        and job["kart"] == kart
        and job["repeat"] == repeat
        and row_race(job) == race
        and (job.get("model") or job.get("last"))
    ]
    variant_models.sort(key=lambda item: (
        not item["isSiblingVariant"],
        item["best"] if item["best"] is not None else math.inf,
        -(item["submitted"] or 0),
        item["name"],
    ))
    return {"track": track, "name": row["name"], "laps": row["laps"], "kind": newmap.KINDS.get(row["gameType"], row["gameType"]),
            "jobs": rows, "allJobs": race_rows, "allKarts": all_karts, "mapBest": map_best,
            "variantModels": variant_models,
            "verified": verified_drivers(kart).get((track_lc, repeat, *race)),
            # What 自己配一个训练 offers: every option newmap.py custom takes, with the value the standard steps give it.
            "knobs": [{"name": flag, "label": label, "integer": kind is int, "standard": default, "low": low, "high": high, "help": text}
                      for flag, label, kind, default, low, high, text in newmap.KNOBS if visible_setting(flag)],
            "switches": [{"name": flag, "label": label, "help": text} for flag, label, text, only in newmap.SWITCHES
                         if visible_setting(flag) and (not only or only.lower() == track_lc)],
            "gauge": newmap.GAUGE_REWARD, "recent": RECENT, "finishVersion": 1,
            "replays": replays + probes,
            "probe": {"replays": probes, "eligible": bool(first_checkpoint), "source": first_checkpoint},
            "latestFirst": {"name": first, "seconds": newmap.best_seconds(first, job=data["jobs"].get(first))} if first else None,
            "borrowable": borrowable(track, kart, repeat, race, all_jobs=all_map_rows, kart_names=kart_names, hub_jobs=data["jobs"]),
            "game": {"holds": holds, "file": current.name if current else None, "backups": len(newmap.game_recording(track)[1]),
                     "ai": seconds_of(current, track) if holds == "ai" else None, "own": seconds_of(own, track) if own else None}}


def summarise(stamps, seconds, laps):
    """A recording as the page draws it: race clock, place, speed and boost of every stamp, and where speed was lost abruptly."""
    if len(stamps) > 1 and math.dist((stamps[0]["x"], stamps[0]["y"]), (stamps[1]["x"], stamps[1]["y"])) > 2000:
        stamps = stamps[1:]  # the game's own files open with a placeholder stamp at the origin
    stamps = [s for s in stamps if s["time"] / 10 - COUNTDOWN <= seconds + 0.05]
    t = [round(s["time"] / 10 - COUNTDOWN, 1) for s in stamps]
    x, y = [s["x"] / 10 for s in stamps], [s["y"] / 10 for s in stamps]  # metres
    v = [0.0] + [math.dist((x[i], y[i]), (x[i - 1], y[i - 1])) / max(t[i] - t[i - 1], 0.1) * 3.6 for i in range(1, len(t))]  # km/h
    # 1 nitro or its automatic second stage, 2 mini-boost after a drift, 3 start boost
    kind = [1 if s["status"] & 7 == 1 or s["status"] & 8192 else 2 if s["status"] & 7 == 3 else 3 if s["status"] & 7 == 7 else 0 for s in stamps]
    drops = []
    for i in range(5, len(t)):
        if t[i] > 0 and v[i - 5] > 160 and v[i] < 0.65 * v[i - 5] and (not drops or t[i] - drops[-1]["t"] > 1.5):
            drops.append({"t": t[i], "x": round(x[i], 1), "y": round(y[i], 1), "from": round(v[i - 5]), "to": round(min(v[i:i + 4]))})
    racing = [i for i in range(len(t)) if t[i] >= 0]
    first = next((t[i] for i in racing if kind[i] == 1), None)
    gaps, since = [], None
    for i in racing:
        if kind[i] == 1 or i == racing[-1]:
            if since is not None and t[i] - since >= 1.0:
                gaps.append({"t": since, "seconds": round(t[i] - since, 1)})
            since = None
        elif since is None and first is not None and t[i] > first:
            since = t[i]
    # Race clock at every later pass of the place the kart started from: where one lap ends and the next begins.
    home, passes, i = racing[0], [], racing[0]
    while i < len(t):
        if t[i] > (passes[-1] if passes else 0) + 15 and t[i] < seconds - 3 and math.dist((x[i], y[i]), (x[home], y[home])) < 40:
            while i + 1 < len(t) and math.dist((x[i + 1], y[i + 1]), (x[home], y[home])) < math.dist((x[i], y[i]), (x[home], y[home])):
                i += 1
            passes.append(t[i])
        i += 1
    return {"seconds": seconds, "t": t, "x": [round(value, 1) for value in x], "y": [round(value, 1) for value in y],
            "v": [round(value) for value in v], "kind": kind, "drops": drops, "firstNitro": first, "gaps": gaps,
            "coverage": round(sum(kind[i] == 1 for i in racing) / max(len(racing), 1), 3),
            "laps": passes if len(passes) == laps - 1 else []}


def import_ksv_reference(track, filename, payload):
    """Parse an uploaded .ksv replay into a compact reference JSON stored under farm.STATE/ksv-references/."""
    row = next((r for r in tracks() if r["track"] == track), None)
    if not row:
        raise ValueError("트랙이 존재하지 않습니다. 패널을 새로고침한 뒤 다시 시도해 주세요.")
    if not payload or len(payload) > 16 * 1024 * 1024:
        raise ValueError("KSV 리플레이가 비어 있거나 16MB 제한을 초과합니다.")
    base_track = newmap.virtual_walls.base_track(track)
    node = ksv_node()
    if not node:
        raise RuntimeError("Node.js를 찾을 수 없습니다. 프로젝트 설치 프로그램을 다시 실행해 주세요.")
    sections = track_sections(track)["sections"]
    source_name = Path(filename or f"{base_track}.ksv").name
    with tempfile.TemporaryDirectory() as scratch:
        ksv_path = Path(scratch) / "upload.ksv"
        stamps_path = Path(scratch) / "stamps.json"
        ksv_path.write_bytes(payload)
        proc = subprocess.run(
            [node, "ksv-info.mjs", str(ksv_path), base_track, str(stamps_path)],
            cwd=newmap.CLIENT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        found = re.search(r"time=([\d.]+) s", proc.stdout)
        if proc.returncode != 0 or not found or not stamps_path.exists():
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            reason = f" ({detail[-1][:120]})" if detail else ""
            raise ValueError(f"이 KSV 리플레이를 해석할 수 없습니다. 현재 트랙의 완전한 타임어택 리플레이인지 확인해 주세요{reason}.")
        best_ms = int(round(float(found[1]) * 1000))
        stamps = json.loads(stamps_path.read_text("utf-8"))
    ref = ksv_reference.build(base_track, source_name, best_ms, stamps, sections)
    encoded = json.dumps(ref, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ref_id = hashlib.sha256(encoded).hexdigest()[:12]
    target = farm.STATE / "ksv-references" / f"{ref_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(encoded)
    return {
        "ok": True,
        "id": ref_id,
        "track": base_track,
        "source": source_name,
        "timeMs": ref["timeMs"],
        "seconds": round(ref["timeMs"] / 1000.0, 3),
        "finishProgress": ref["finishProgress"],
        "samples": len(ref["samples"]),
        "linePoints": len(ref["line"]),
    }


def trace(track, which, kart=0):
    """One of a map's AI replays by file name, or the player's own recording for "own"."""
    row = next(row for row in tracks() if row["track"] == track)
    if which == "own":
        path = own_recording(track)[2]
    else:
        path = next((path for path, _, _ in newmap.replays(kart, track) if path.name == which), None)
        if not path:
            path = next((path for path, _, _ in newmap.probe_replays(kart, track) if path.name == which), None)
    if not path or not path.exists():
        return None

    def read():
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "stamps.json"
            run = subprocess.run(["node", "ksv-info.mjs", str(path), track, str(out)], cwd=newmap.CLIENT, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace")
            found = re.search(r"time=([\d.]+) s", run.stdout)
            if run.returncode != 0 or not found or not out.exists():
                raise RuntimeError("이 리플레이를 읽을 수 없습니다.")
            return summarise(json.loads(out.read_text("utf-8")), float(found[1]), int(row["laps"]))
    return cached(("trace", str(path)), stamp(path), read)


def run(*args, script=None):
    done = subprocess.run([sys.executable, "-X", "utf8", str(script or HERE / "newmap.py"), *args], cwd=(script or HERE / "newmap.py").parent,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {"ok": done.returncode == 0, "text": (done.stdout + done.stderr).strip()}


def background(key, title, *args, script=None, success_text=None, failure_text=None, exclusive=False, work_fn=None):
    """A step that takes minutes: the page gets its outcome from the task list of the next overviews."""
    with LOCK:
        for pending in TASKS.values():
            same_group = pending["key"][0].startswith("driver-update") and key[0].startswith("driver-update")
            if pending["state"] == "running" and (pending["key"] == key or exclusive and (pending["key"][0] == key[0] or same_group)):
                return {"ok": False, "text": f"{pending['title']}: 이미 진행 중입니다. 완료될 때까지 기다려 주세요."}
        task = {"id": str(time.time_ns()), "key": key, "title": title, "state": "running", "text": "", "started": time.time()}
        TASKS[task["id"]] = task

    def work():
        try:
            result = work_fn(task) if work_fn else run(*args, script=script) if script else run(*args)
        except (Exception, SystemExit) as error:
            result = {"ok": False, "text": str(error)}
        text = success_text if result["ok"] and success_text else (
            f"{failure_text}\n{result['text']}" if not result["ok"] and failure_text else result["text"])
        with LOCK:
            task.update(state="done" if result["ok"] else "failed", text=text, ended=time.time())
    threading.Thread(target=work, daemon=True).start()
    return {"ok": True, "text": f"{title}: 시작했습니다. 백그라운드에서 순차적으로 준비 중이며 완료되면 여기에 알려 드립니다.", "task": task["id"]}


def update_all_drivers(task, candidates):
    with LOCK:
        task.update(total=len(candidates), completed=0, items=[{**row, "state": "waiting"} for row in candidates])
    failures = []
    for index, row in enumerate(candidates):
        repeat = row.get("repeat", frequency.DEFAULT_REPEAT)
        race = race_options.from_row(row)
        rhythm = "" if repeat == frequency.DEFAULT_REPEAT else f" · {frequency.label(repeat)}"
        settings = "" if race == race_options.DEFAULT else f" · {race_options.label(*race)}"
        with LOCK:
            task["items"][index]["state"] = "updating"
            task["title"] = f"드라이버 업데이트 {index + 1}/{len(candidates)} · {row['track']} · {live_tools.kart_name(row['kart'])}{settings}{rhythm}"
        try:
            args = ["driver", row["track"], "--kart", str(row["kart"]), *race_options.cli_args(*race)]
            if repeat != frequency.DEFAULT_REPEAT:
                args += ["--repeat", str(repeat)]
            result = run(*args, script=config.LIVE / "live.py")
        except Exception as error:
            result = {"ok": False, "text": str(error)}
        with LOCK:
            task["items"][index].update(state="done" if result["ok"] else "failed", reason=result["text"])
            task["completed"] = index + 1
        if not result["ok"]:
            failures.append(f"{row['track']} · {live_tools.kart_name(row['kart'])}{settings}{rhythm}: {result['text'][-600:]}")
    text = f"AI 드라이버 업데이트 완료: 성공 {len(candidates) - len(failures)}건, 실패 {len(failures)}건. 오프라인 주행을 재시작할 필요 없이 게임 페이지를 새로고침하면 새 주행이 적용됩니다."
    if failures:
        text += "\n실패한 조합은 기존 드라이버가 유지되며 다시 클릭해 재시도할 수 있습니다.\n" + "\n".join(failures)
    return {"ok": not failures, "text": text}


def coach():
    global COACH
    with COACH_LOCK:
        if COACH is None:
            COACH = coach_ai.Coach(
                config.LOCAL, [knob for knob in newmap.KNOBS if knob[0] in COACH_KNOBS],
                [(flag, label, text) for flag, label, text, _ in newmap.SWITCHES if flag in COACH_SWITCHES])
        return COACH


_COACH_CONFIG_KEYS = {
    "--critic-loss": "critic_loss",
    "--critic-bins": "critic_bins",
    "--critic-vmin": "critic_vmin",
    "--critic-vmax": "critic_vmax",
    "--critic-sigma-ratio": "critic_sigma_ratio",
}


def coach_job_settings(job, name=None):
    """({setting: value} a job ran with, the switches it had on), of what the coach may change."""
    continuing = bool(newmap.option(job, "--init"))
    job_name = name or (job.get("name") if isinstance(job, dict) else "")
    cfg = {}
    if job_name:
        try:
            cfg_path = model_store.output_path(job_name, "config.json", job=job, runs_dir=farm.RUNS)
            if cfg_path.is_file():
                loaded = json.loads(cfg_path.read_text("utf-8"))
                if isinstance(loaded, dict):
                    cfg = loaded
        except (OSError, ValueError):
            cfg = {}
    critic_loss = str(cfg.get("critic_loss") or newmap.option(job, "--critic-loss", "mse") or "mse")
    settings = {}
    for flag, _, kind, *_ in coach().knobs:
        cfg_key = _COACH_CONFIG_KEYS.get(flag)
        if cfg_key and cfg.get(cfg_key) is not None:
            raw = cfg[cfg_key]
        else:
            explicit = newmap.option(job, flag, "")
            if explicit != "":
                raw = explicit
            elif critic_loss == "hl_gauss_popart" and flag == "--critic-vmin":
                raw = -5.0
            elif critic_loss == "hl_gauss_popart" and flag == "--critic-vmax":
                raw = 5.0
            else:
                raw = newmap.standard(flag, continuing)
        try:
            settings[flag] = kind(float(raw))
        except (TypeError, ValueError):
            settings[flag] = kind(newmap.standard(flag, continuing))
    return settings, [flag for flag, *_ in coach().switches if flag in job["args"]]


def _run_lines(name, filename):
    try:
        return model_store.output_path(name, filename, runs_dir=farm.RUNS).read_text("utf-8", "replace").splitlines()
    except OSError:
        return []


def coach_basis(name, data=None):
    """What an advice for this job would be based on right now: asked again with nothing new, it is not asked again."""
    job = (data or hub_data())["jobs"].get(name)
    if not job:
        return None
    return coach_ai.basis(_run_lines(name, "log.txt"), newmap.status_of(job))


def coach_gather(name):
    """Everything the coach is told about one training: (facts, basis, its settings, its switches).

    Only names and numbers leave this computer: no folder, no computer name.
    """
    data = hub_data()
    job = data["jobs"].get(name)
    if not job:
        raise coach_ai.CoachError("패널에서 이 작업을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요.")
    rows = {row["name"]: row for row in jobs(data)}
    row = rows[name]
    log_lines = _run_lines(name, "log.txt")
    kart_names = {entry["id"]: entry["name"] for entry in karts()}
    known = next((entry for entry in newmap.maps() if entry["track"].lower() == row["map"].lower()), {})
    lap = next((re.search(r"lapLength=(\d+) m", line) for line in log_lines[:400] if "lapLength=" in line), None)
    start = row.get("start")
    origin = None
    if start and start[0] in rows:
        origin = {"job": start[0], "network": start[1], "bestS": rows[start[0]]["best"]}
    task = {"job": name, "map": row["map"], "mapName": known.get("name") or row["map"], "laps": known.get("laps"),
            "lapLengthM": int(lap[1]) if lap else None,
            "kart": kart_names.get(row["kart"], f"카트 {row['kart']}"), "race": row["speed"],
            "decisionsPerSecond": row["frequency"],
            "criticLoss": newmap.option(job, "--critic-loss", "mse"),
            "stage": "처음부터 시작(1단계)" if row["stage"] == 1 else "기존 모델에서 이어서 학습",
            "startedFrom": origin, "status": row["statusText"],
            "trainedHours": row["hours"], "plannedHours": row["planned"]}
    settings, switches = coach_job_settings(job, name=name)

    def same_setup(other):
        return (other["map"].lower() == row["map"].lower() and other["kart"] == row["kart"]
                and other["repeat"] == row["repeat"]
                and row_race(other) == row_race(row))  # the same mode, speed and kart build

    earlier = sorted((other for other in rows.values() if other["name"] != name and same_setup(other)),
                     key=lambda other: data["jobs"][other["name"]].get("submitted", 0))[-COACH_HISTORY:]
    history = []
    for other in earlier:
        own_settings, own_switches = coach_job_settings(data["jobs"][other["name"]], name=other["name"])
        history.append({"job": other["name"], "stage": "1단계" if other["stage"] == 1 else "이어서 학습",
                        "criticLoss": newmap.option(data["jobs"][other["name"]], "--critic-loss", "mse"),
                        "startedFrom": other["start"][0] if other.get("start") else None,
                        "hours": other["hours"], "bestS": other["best"],
                        "recentMedianS": (other.get("recent") or {}).get("median"),
                        "settings": own_settings, "switchesOn": own_switches,
                        "setUpByCoach": bool(coach().applied_to(other["name"]))})
    previous = None
    followed = coach().applied_to(name)
    if followed and followed[0] in rows:
        before, advice = rows[followed[0]], followed[1]["advice"]
        previous = {"forJob": followed[0], "headline": advice.get("headline"),
                    "changes": [{"flag": entry["flag"], "from": entry["before"], "to": entry["value"]}
                                for entry in advice.get("settings", [])]
                    + [{"flag": entry["flag"], "on": entry["on"]} for entry in advice.get("switches", [])],
                    "startedFromNetwork": advice.get("start"),
                    "bestBeforeS": before["best"], "bestAfterS": row["best"],
                    "recentMedianBeforeS": (before.get("recent") or {}).get("median"),
                    "recentMedianAfterS": (row.get("recent") or {}).get("median")}
    heatmap = job_heatmap_summary(name, job=job, include_probs=False)
    facts = coach_ai.digest(task, settings, switches, log_lines, _run_lines(name, "progress.csv"),
                            history=history, previous=previous, heatmap=heatmap)
    return facts, coach_ai.basis(log_lines, row["status"]), settings, switches


def coach_prompt(name):
    """External-LLM-ready prompt and sanitized training record for one job (works without an API key)."""
    facts, based_on, _, _ = coach_gather(name)
    prompt = coach().export_prompt(facts)
    safe = re.sub(r"[^\w.-]+", "_", name).strip("._") or "training"
    return {
        "ok": True,
        "job": name,
        "filename": f"{safe}-coach-prompt.md",
        "prompt": prompt,
        "races": based_on["races"],
        "charCount": len(prompt),
    }


def coach_status(name):
    """The coach's word on one training, for the page and for 教练带练: its state and the advice itself."""
    try:
        found = coach().state(name, coach_basis(name))
    except coach_ai.CoachError as error:
        return {"state": "failed", "error": str(error), "record": None}
    record = found.pop("record")
    if record:
        found.update(advice=record["advice"], at=record.get("at"), model=record.get("model"),
                     provider=record.get("provider"), basis=record.get("basis"),
                     applied=[entry.get("job") for entry in record.get("applied", [])])
    return found


def coach_action(body):
    """AI 教练: ask about a training, or check the key."""
    action = body.get("action")
    if action == "coach-test":
        try:
            return coach().test()
        except coach_ai.CoachError as error:
            return {"ok": False, "text": str(error), "models": []}
    name = str(body.get("job") or "")
    if name not in hub_data()["jobs"]:
        return {"ok": False, "text": "패널에서 이 작업을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    if not coach().configured():
        return {"ok": False, "text": "AI 코치가 아직 설정되지 않았습니다. 오른쪽 상단 'AI 코치'에서 API 키를 입력해 주세요."}
    try:
        return coach().request(name, lambda: coach_gather(name), force=bool(body.get("force")))
    except coach_ai.CoachError as error:
        return {"ok": False, "text": str(error)}


def autopilot_machine(data):
    """(this computer's training worker, or None and what to do about it) for 一键训练."""
    local = [(name, machine) for name, machine in data.get("workers", {}).items()
             if farm.is_local_worker(name, machine) and machine.get("approved") and not machine.get("retired")]
    online = [name for name, machine in local if time.time() - machine.get("seen", 0) < SILENT]
    if online:
        return online[0], ""
    if SERVICE_STARTUP.get("state") == "starting":
        return None, "이 PC의 학습 프로그램이 시작 중입니다. 10여 초 뒤에 다시 눌러 주세요."
    return None, ("이 PC의 학습 프로그램이 실행 중이 아닙니다. 오른쪽 상단 '서비스 진단'에서 '백그라운드 서비스 시작'을 누르거나 "
                  "실행 창을 닫고 start를 다시 더블클릭해 주세요.")


def autopilot_has_model(track, kart, repeat, race, data):
    """Whether this kart already has a model that finished a race on this map: 一键训练 then only continues."""
    return autopilot_best_job(track, kart, repeat, race, data) is not None


def autopilot_best_job(track, kart, repeat, race, data):
    """The job whose saved model is this kart's fastest on this map, or None."""
    try:
        return newmap.best_job(track, kart, data, repeat=repeat, race=race)[1]
    except SystemExit:
        return None


def autopilot():
    global AUTOPILOT
    with AUTOPILOT_LOCK:
        if AUTOPILOT is None:
            AUTOPILOT = autopilot_plans.Autopilot(
                config.LOCAL / "autopilot.json", hub_data=hub_data, act=act,
                has_finished_model=autopilot_has_model,
                has_saved_model=lambda name: any(
                    model_store.weight_path(name, f"{which}.pt", runs_dir=farm.RUNS).is_file()
                    for which in ("best", "last")),
                pick_machine=autopilot_machine,
                job_hours=lambda name: next((row["hours"] for row in jobs(hub_data()) if row["name"] == name), 0.0),
                status_of=newmap.status_of,
                best_job=autopilot_best_job, job_best=newmap.best_seconds,
                coach_ready=lambda: coach().configured(),
                coach_ask=lambda name: coach().request(name, lambda: coach_gather(name)),
                coach_state=coach_status)
        return AUTOPILOT


def coach_summary():
    """Whether the AI coach is set up, for every page that offers it."""
    settings = coach().settings()
    return {"configured": coach().configured(), "label": settings["label"], "model": settings["model"]}


def autopilot_view(rows):
    return {"plans": autopilot().view({row["name"]: row for row in rows}), "presets": autopilot_plans.presets(),
            "watching": AUTOPILOT_WATCHING}


def autopilot_action(body):
    """一键训练: start a plan, or stop / resume / put away one the page shows."""
    action = body.get("action")
    if action != "autopilot-start":
        plan = str(body.get("plan") or "")
        return {"autopilot-stop": autopilot().stop, "autopilot-resume": autopilot().resume,
                "autopilot-dismiss": autopilot().dismiss}[action](plan)
    track = body.get("track")
    row = next((row for row in tracks() if row["track"] == track), None)
    if not row:
        return {"ok": False, "text": "이 트랙은 현재 학습할 수 없습니다. 다른 트랙을 선택해 주세요."}
    kart = body.get("kart", 0)
    kart_row = next((entry for entry in karts() if entry["id"] == kart), None)
    if isinstance(kart, bool) or not isinstance(kart, int) or not kart_row:
        return {"ok": False, "text": "알 수 없는 카트입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
    try:
        repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
    except (TypeError, ValueError):
        repeat = 0
    if not frequency.valid(repeat):
        return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    try:
        race = request_race(body)
    except ValueError as error:
        return {"ok": False, "text": f"{error} 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    return autopilot().start(track, kart, str(body.get("preset") or autopilot_plans.DEFAULT_PRESET), repeat, race,
                             names={"track": row.get("name") or track, "kart": kart_row.get("name") or ""},
                             coach=body.get("coach") is True)


def launch(what):
    port, command, folder, name = {"hub": (farm.PORT, ["farm.py", "serve"], farm.HERE, "작업 분배 서버"),
                                   "web": (LIVE_PORT, ["live.py", "page", "--no-open", "--port", str(LIVE_PORT)], config.LIVE, "오프라인 주행"),
                                   # (--no-open: the panel's own button opens the page once it is up)
                                   "live": (LIVE_PORT, ["live.py", "page", "--no-open", "--port", str(LIVE_PORT)], config.LIVE,
                                            "오프라인 주행")}[what]
    if listening(port):
        return {"ok": True, "text": f"{name}이(가) 이미 실행 중입니다."}
    if os.name == "nt":
        subprocess.Popen([sys.executable, *command], cwd=folder, creationflags=subprocess.CREATE_NEW_CONSOLE)
        output, keep = "새로 열린 콘솔 창", "새 콘솔 창에서 실행 중이니 해당 창을 닫지 마세요."
    else:
        # macOS and Linux have no console window to open: it runs in the background and writes to a log file.
        log = config.LOGS / f"{what}.log"
        log.parent.mkdir(exist_ok=True)
        subprocess.Popen([sys.executable, *command], cwd=folder, stdout=open(log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)
        output, keep = f"로그 파일 logs/{log.name}", f"백그라운드에서 실행 중(패널을 닫아도 유지됨)이며 출력은 logs/{log.name}에 기록됩니다."
    for _ in range(40):
        if listening(port):
            return {"ok": True, "text": f"{name}이(가) 시작되었습니다. {keep}"}
        time.sleep(0.25)
    if what in ("web", "live"):
        # before it serves, live.py bundles the page and makes the AI drivers that are missing or outdated
        progress = "새로 열린 콘솔 창에서 진행 상황을 볼 수 있으니 창을 닫지 마세요" if os.name == "nt" else f"진행 상황은 logs/{what}.log에 기록됩니다"
        return {"ok": True, "text": f"오프라인 주행을 준비 중입니다. 페이지를 번들링하고 기록이 있는 트랙의 AI 드라이버를 생성하며 1~2분 정도 걸릴 수 있습니다({progress}). "
                                   "준비가 끝나면 상단 '오프라인 주행'이 '실행 중'으로 표시되며 직접 주행, AI 주행, 키 입력 리플레이를 선택할 수 있습니다."}
    return {"ok": False, "text": f"{name}이(가) 시작되지 않았습니다. {output}의 내용을 확인해 주세요."}


def cohort_preview(body):
    """Expand and validate a Base Model or multi-target LoRA cohort matrix."""
    trainable = {row["track"]: row for row in tracks()}
    valid_karts = {entry["id"]: entry for entry in karts()}
    cohort = cohort_builder.build_cohort(body, trainable, valid_karts, newmap.CLIENT)
    return {"ok": True, "cohort": cohort}


def _unique_job_name(base_slug: str, existing_jobs: dict) -> str:
    clean = model_store.sanitize_slug(base_slug, fallback="train")[:54]
    used = newmap.existing_job_names(existing_jobs)
    if clean not in used:
        return clean
    idx = 2
    while f"{clean}-{idx}" in used:
        idx += 1
    return f"{clean}-{idx}"


def _pick_submit_machine(body, data):
    wanted = body.get("machine")
    if wanted:
        record = data["workers"].get(wanted)
        if record is not None and (not farm.LOCAL_ONLY or farm.is_local_worker(wanted, record)) and record.get("approved"):
            return wanted, None
        return None, "외부 학습 PC가 비활성화되었거나 로컬 워커가 승인되지 않았습니다. 먼저 로컬 워커가 온라인 상태인지 확인해 주세요."
    for name, record in data["workers"].items():
        if record.get("approved") and not record.get("retired") and (not farm.LOCAL_ONLY or farm.is_local_worker(name, record)):
            return name, None
    return None, "로컬 워커를 사용할 수 없습니다. 먼저 오른쪽 상단 '서비스 진단'에서 백그라운드 서비스를 시작해 주세요."


POPART_RESET_MODES = ("auto", "stats", "full", "keep")


def _parse_popart_reset(body):
    raw = body.get("criticPopartReset")
    if raw is None or raw == "":
        return "auto", None
    if not isinstance(raw, str):
        return None, "알 수 없는 PopArt 초기화 방식입니다. auto, stats, full 또는 keep 중 하나를 선택해 주세요."
    mode = raw.strip()
    if mode not in POPART_RESET_MODES:
        return None, "알 수 없는 PopArt 초기화 방식입니다. auto, stats, full 또는 keep 중 하나를 선택해 주세요."
    return mode, None


def _load_shortcut_start_module():
    try:
        import shortcut_start
        return shortcut_start
    except ImportError:
        return None


def _validate_shortcut_start_basename(raw):
    if not isinstance(raw, str):
        raise ValueError("지름길 시작 설정 파일명이 올바르지 않습니다.")
    name = raw.strip()
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ".." in name
        or ":" in name
        or "\x00" in name
        or Path(name).name != name
        or not name.lower().endswith(".json")
    ):
        raise ValueError("지름길 시작 설정은 shortcut-starts 폴더 내의 .json 파일명만 허용됩니다.")
    return name


def _is_safe_shortcut_start_basename(raw):
    try:
        _validate_shortcut_start_basename(raw)
        return True
    except ValueError:
        return False


def _shortcut_start_dir(mod):
    if mod is not None and hasattr(mod, "SHORTCUT_START_DIR"):
        return Path(mod.SHORTCUT_START_DIR)
    return HERE / "shortcut-starts"


def list_shortcut_starts_api(track_id=""):
    raw_track = str(track_id or "").strip()
    if raw_track and (len(raw_track) > 128 or "/" in raw_track or "\\" in raw_track or ".." in raw_track or "\x00" in raw_track):
        raise ValueError("트랙 ID 형식이 올바르지 않습니다.")
    base_track = newmap.virtual_walls.base_track(raw_track) if raw_track else ""
    mod = _load_shortcut_start_module()
    if mod is None or not hasattr(mod, "list_shortcut_starts"):
        return {"ok": True, "track": base_track, "items": []}
    sc_dir = _shortcut_start_dir(mod).resolve()
    items = []
    for entry in mod.list_shortcut_starts(base_track or None) or []:
        if not isinstance(entry, dict):
            continue
        raw_file = str(entry.get("file") or "").strip()
        if not _is_safe_shortcut_start_basename(raw_file):
            continue
        candidate = (sc_dir / raw_file).resolve()
        if candidate.parent != sc_dir or not candidate.is_file():
            continue
        items.append({
            "name": str(entry.get("name") or Path(raw_file).stem),
            "file": raw_file,
            "track": str(entry.get("track") or ""),
            "label": str(entry.get("label") or entry.get("name") or Path(raw_file).stem),
            "spawns": int(entry.get("spawns") or 0),
        })
    return {"ok": True, "track": base_track, "items": items}


def _parse_shortcut_start_args(body, track):
    raw_file = body.get("shortcutStart")
    raw_prob = body.get("shortcutStartProb")
    if raw_file is None:
        sc_file = ""
    elif not isinstance(raw_file, str):
        return None, "", 0.0, "지름길 시작 설정(shortcutStart) 형식이 올바르지 않습니다."
    else:
        sc_file = raw_file.strip()
    if raw_prob is None or raw_prob == "":
        sc_prob = 0.0
    elif isinstance(raw_prob, bool):
        return None, "", 0.0, "지름길 스폰 비율(shortcutStartProb)은 0~1 사이의 숫자여야 합니다."
    else:
        try:
            sc_prob = float(raw_prob)
        except (TypeError, ValueError):
            return None, "", 0.0, "지름길 스폰 비율(shortcutStartProb)은 0~1 사이의 숫자여야 합니다."
        if not math.isfinite(sc_prob) or not 0.0 <= sc_prob <= 1.0:
            return None, "", 0.0, "지름길 스폰 비율(shortcutStartProb)은 0~1 사이의 숫자여야 합니다."
    if not sc_file:
        if sc_prob > 0.0:
            return None, "", 0.0, "지름길 스폰 비율을 0보다 크게 설정하려면 지름길 시작 설정 파일을 먼저 선택해 주세요."
        return [], "", 0.0, None
    try:
        sc_file = _validate_shortcut_start_basename(sc_file)
    except ValueError as error:
        return None, "", 0.0, str(error)
    mod = _load_shortcut_start_module()
    if mod is None or not hasattr(mod, "resolve_shortcut_start_path") or not hasattr(mod, "load_shortcut_start"):
        return None, "", 0.0, "지름길 시작 로더(shortcut_start.py)를 찾을 수 없습니다."
    sc_dir = _shortcut_start_dir(mod).resolve()
    try:
        resolved = Path(mod.resolve_shortcut_start_path(sc_file)).resolve()
    except (ValueError, OSError) as error:
        return None, "", 0.0, f"지름길 시작 설정을 찾을 수 없습니다: {error}"
    if resolved.parent != sc_dir or not resolved.is_file():
        return None, "", 0.0, "지름길 시작 설정은 shortcut-starts 폴더 내의 파일만 허용됩니다."
    try:
        mod.load_shortcut_start(str(resolved), expected_track=track)
    except (ValueError, OSError) as error:
        return None, "", 0.0, f"지름길 시작 설정이 유효하지 않습니다: {error}"
    if sc_prob <= 0.0:
        return [], sc_file, 0.0, None
    return ["--shortcut-start", str(resolved), "--shortcut-start-prob", f"{sc_prob:g}"], sc_file, sc_prob, None


def submit_base_job(body, data):
    """Validate and submit a Base Model (multi-track/kart/build/pet) training task."""
    _, popart_reset_err = _parse_popart_reset(body)
    if popart_reset_err:
        return {"ok": False, "text": popart_reset_err}
    machine, err = _pick_submit_machine(body, data)
    if err:
        return {"ok": False, "text": err}
    arch = str(body.get("arch") or "pro_137")
    try:
        model_registry.get_backbone(arch)
    except ValueError as error:
        return {"ok": False, "text": str(error)}
    try:
        hours = float(body.get("hours") or 4.0)
    except (TypeError, ValueError):
        return {"ok": False, "text": "학습 시간은 숫자여야 합니다."}
    if not 0.05 <= hours <= 72:
        return {"ok": False, "text": "베이스 모델 학습 시간은 0.05~72시간 사이여야 합니다."}
    try:
        repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
    except (TypeError, ValueError):
        return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    if not frequency.valid(repeat):
        return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
    try:
        cohort = cohort_preview(body)["cohort"]
    except ValueError as error:
        return {"ok": False, "text": str(error)}
    if not cohort["entries"]:
        return {"ok": False, "text": "베이스 모델 학습 매트릭스에는 최소 1개의 유효한 조합이 필요합니다. 먼저 트랙과 카트를 선택해 주세요."}

    raw_name = str(body.get("name") or "").strip()
    default_slug = f"base-{arch}-{cohort['tracksCount']}m-{cohort['kartsCount']}k"
    job_name = _unique_job_name(raw_name or default_slug, data["jobs"])
    slots = max(1, min(16, int(body.get("maxActiveSlots") or 4)))
    rotate_every = max(1, min(100, int(body.get("rotateEvery") or 5)))
    lr = float(body.get("lr") or 3e-4)
    seed = body.get("seed")
    if seed is None or seed == "":
        seed = secrets.randbelow(1_000_000)
    seed = int(seed)

    first = cohort["entries"][0]
    cohort_file = f"cohort-{job_name}.json"
    train_args = [
        "--train-mode", "base",
        "--arch", arch,
        "--map", first["track"],
        "--kart", str(first["kart"]),
        "--hours", f"{hours:g}",
        "--rules", str(newmap.RULES),
        "--cohort-spec", cohort_file,
        "--max-active-slots", str(slots),
        "--rotate-every", str(rotate_every),
        "--lr", f"{lr:g}",
        "--seed", str(seed),
        *race_options.cli_args(cohort["mode"], cohort["speedVersion"], cohort["speedTier"],
                               first.get("build", ""), first.get("pet", 0)),
    ]
    if repeat != frequency.DEFAULT_REPEAT:
        train_args += ["--repeat", str(repeat)]
    raw_mrt = body.get("minRepressTicks")
    if raw_mrt is not None and raw_mrt != "" and raw_mrt != "auto":
        try:
            mrt_val = int(raw_mrt)
        except (TypeError, ValueError):
            return {"ok": False, "text": "키 입력 쿨다운(틱)은 0~60 사이의 정수여야 합니다."}
        if isinstance(raw_mrt, bool) or not 0 <= mrt_val <= 60:
            return {"ok": False, "text": "키 입력 쿨다운(틱)은 0~60 사이의 정수여야 합니다."}
        train_args += ["--min-repress-ticks", str(mrt_val)]

    mdir = model_store.resolve_model_dir(job_name, {"train_mode": "base", "arch": arch}, runs_dir=farm.RUNS, create=True)
    out_dir = model_store.output_dir(job_name, {"train_mode": "base", "arch": arch}, runs_dir=farm.RUNS, create=True)
    cohort_json = json.dumps(cohort, indent=2, ensure_ascii=False)
    (out_dir / "cohort_spec.json").write_text(cohort_json, "utf-8")
    model_store.write_manifest(mdir, {
        "name": job_name, "kind": "base", "arch": arch,
        "map": first["track"], "kart": first["kart"], "pet": first.get("pet", 0),
        "cohortSummary": {k: cohort[k] for k in ("totalEntries", "tracksCount", "kartsCount", "buildsCount", "petsCount")},
    })
    farm.PACK.mkdir(parents=True, exist_ok=True)
    (farm.PACK / cohort_file).write_text(cohort_json, "utf-8")
    farm.pack(cohort["tracks"])
    farm.ask({"cmd": "submit", "worker": machine, "job": job_name, "args": train_args})
    return {
        "ok": True,
        "job": job_name,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "text": (f"베이스 모델 학습 작업 {job_name}을(를) 시작했습니다(아키텍처 {arch}, {cohort['tracksCount']}개 트랙 × "
                 f"{cohort['kartsCount']}대 카트, 총 {cohort['totalEntries']}개 조합, 예정 {hours:g}시간).\n"
                 f"저장 경로: {model_store.rel_display(mdir)} (출력: {model_store.rel_display(out_dir)})"),
    }


def submit_lora_job(body, data):
    """Validate and submit a LoRA fine-tuning task nested under `models/<base>/loras/<lora>/`."""
    machine, err = _pick_submit_machine(body, data)
    if err:
        return {"ok": False, "text": err}
    base_name = model_store._normalize_base_name(str(body.get("baseModel") or ""))
    if not base_name:
        return {"ok": False, "text": "먼저 사용 가능한 베이스 모델(Base Model)을 선택해 주세요."}
    base_job = data["jobs"].get(base_name)
    base_pt = model_store.weight_path(base_name, "best.pt", job=base_job, runs_dir=farm.RUNS)
    if not base_pt.is_file():
        base_pt = model_store.weight_path(base_name, "last.pt", job=base_job, runs_dir=farm.RUNS)
    if not base_pt.is_file():
        return {"ok": False, "text": f"베이스 모델 {base_name}에 아직 저장된 가중치 파일(best.pt / last.pt)이 없습니다."}
    try:
        info = model_registry.inspect_checkpoint(base_pt)
        arch = info["arch"]
    except Exception as error:
        return {"ok": False, "text": f"베이스 모델 {base_name}의 아키텍처 정보를 읽을 수 없습니다: {error}"}

    try:
        hours = float(body.get("hours") or 1.5)
        if not 0.05 <= hours <= 24:
            return {"ok": False, "text": "LoRA 파인튜닝 시간은 0.05~24시간 사이여야 합니다."}
        repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
        if not frequency.valid(repeat):
            return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        lora_rank = int(body.get("loraRank") or 16)
        lora_alpha = float(body.get("loraAlpha") or (lora_rank * 2))
        lora_scope = str(body.get("loraScope") or ("foundation_track" if arch.startswith("foundation_") else "actor_only"))
        lora_lr = float(body.get("lr") or 5e-4)
        import lora as lora_mod
        lora_mod.LoRAConfig(rank=lora_rank, alpha=lora_alpha, scope=lora_scope).validate()
    except (TypeError, ValueError) as error:
        return {"ok": False, "text": str(error)}

    # Default single-target mode, with optional small-batch multi-target cohort
    multi_target = bool(body.get("multiTarget")) and (body.get("tracks") or body.get("customLoadouts"))
    if multi_target:
        try:
            cohort = cohort_preview(body)["cohort"]
        except ValueError as error:
            return {"ok": False, "text": str(error)}
    else:
        track = str(body.get("track") or "")
        track_row = next((r for r in tracks() if r["track"].lower() == track.lower()), None)
        if not track_row:
            return {"ok": False, "text": "학습 가능한 대상 트랙을 선택해 주세요."}
        kart = int(body.get("kart") or 0)
        kart_entry = next((entry for entry in karts() if entry["id"] == kart), None)
        if not kart_entry:
            return {"ok": False, "text": "알 수 없는 카트입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        try:
            race = request_race(body)
        except ValueError as error:
            return {"ok": False, "text": str(error)}
        cohort = cohort_builder.single_entry_cohort(
            track=track_row["track"], kart=kart,
            build=race_options.build_of(race), pet=race_options.pet_of(race),
            laps=int(track_row.get("laps") or 2), race=race,
            track_name=track_row.get("name") or track_row["track"],
            kart_name=kart_entry.get("name") or f"카트 {kart}",
            client_dir=newmap.CLIENT,
        )
    if not cohort["entries"]:
        return {"ok": False, "text": "LoRA 대상 조합이 비어 있습니다. 먼저 트랙과 카트를 선택해 주세요."}

    first = cohort["entries"][0]
    raw_name = str(body.get("name") or "").strip()
    pet_tag = f"-fp{first['pet']}" if first.get("pet") else ""
    default_slug = f"lora-{first['track']}-k{first['kart']}{pet_tag}-r{lora_rank}"
    job_name = _unique_job_name(raw_name or default_slug, data["jobs"])
    seed = body.get("seed")
    if seed is None or seed == "":
        seed = secrets.randbelow(1_000_000)
    seed = int(seed)

    base_pack_name = f"base-{base_name}.pt"
    cohort_file = f"cohort-{job_name}.json"
    train_args = [
        "--train-mode", "lora",
        "--base-model", base_name,
        "--init", base_pack_name,
        "--arch", arch,
        "--map", first["track"],
        "--kart", str(first["kart"]),
        "--hours", f"{hours:g}",
        "--rules", str(newmap.RULES),
        "--cohort-spec", cohort_file,
        "--lora-rank", str(lora_rank),
        "--lora-alpha", f"{lora_alpha:g}",
        "--lora-scope", lora_scope,
        "--lora-lr", f"{lora_lr:g}",
        "--seed", str(seed),
        *race_options.cli_args(cohort["mode"], cohort["speedVersion"], cohort["speedTier"],
                               first.get("build", ""), first.get("pet", 0)),
    ]
    if repeat != frequency.DEFAULT_REPEAT:
        train_args += ["--repeat", str(repeat)]

    job_meta = {"train_mode": "lora", "base_model": base_name, "arch": arch}
    mdir = model_store.resolve_model_dir(job_name, job_meta, runs_dir=farm.RUNS, create=True)
    out_dir = model_store.output_dir(job_name, job_meta, runs_dir=farm.RUNS, create=True)
    cohort_json = json.dumps(cohort, indent=2, ensure_ascii=False)
    (out_dir / "cohort_spec.json").write_text(cohort_json, "utf-8")
    model_store.write_manifest(mdir, {
        "name": job_name, "kind": "lora", "arch": arch, "baseModel": base_name,
        "loraRank": lora_rank, "loraAlpha": lora_alpha, "loraScope": lora_scope,
        "map": first["track"], "kart": first["kart"], "build": first.get("build", ""), "pet": first.get("pet", 0),
        "cohortSummary": {k: cohort[k] for k in ("totalEntries", "tracksCount", "kartsCount", "buildsCount", "petsCount")},
    })
    farm.PACK.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base_pt, farm.PACK / base_pack_name)
    (farm.PACK / cohort_file).write_text(cohort_json, "utf-8")
    farm.pack(cohort["tracks"])
    farm.ask({"cmd": "submit", "worker": machine, "job": job_name, "args": train_args})
    return {
        "ok": True,
        "job": job_name,
        "baseModel": base_name,
        "modelDir": model_store.rel_display(mdir),
        "outputDir": model_store.rel_display(out_dir),
        "text": (f"LoRA 파인튜닝 작업 {job_name}을(를) 시작했습니다(베이스 모델 {base_name} · 아키텍처 {arch} · r={lora_rank} · {hours:g}시간).\n"
                 f"저장 경로: {model_store.rel_display(mdir)} (출력: {model_store.rel_display(out_dir)})"),
    }


def _resolve_custom_after(body, data, track, kart, race, repeat):
    """Resolve optional chained dependency (after, after_which) for custom training."""
    raw_after = body.get("after")
    after = None
    after_which = str(body.get("afterWhich") or "best").strip() or "best"
    if isinstance(raw_after, str) and raw_after.strip():
        after = raw_after.strip()
    elif body.get("start"):
        start_text = str(body.get("start")).strip()
        if start_text in ("__prev_best__", "__prev_last__"):
            after_which = "last" if start_text == "__prev_last__" else "best"
            machine = str(body.get("machine") or "").strip()
            matches = [
                (job_name, entry)
                for job_name, entry in data["jobs"].items()
                if entry.get("status") in farm.ACTIVE
                and newmap.option(entry, "--train-mode", "single") != "base"
                and newmap.option(entry, "--map", "village_R01").lower() == track.lower()
                and newmap.kart_of(entry) == kart
                and job_race(entry) == race
                and job_repeat(entry) == repeat
            ]
            if machine:
                pinned = [item for item in matches if item[1].get("worker") == machine]
                if pinned:
                    matches = pinned
            if not matches:
                raise ValueError("이어 받을 진행/대기 중 작업이 없습니다.")
            after = max(matches, key=lambda item: (item[1].get("submitted") or 0, item[0]))[0]
        elif start_text.startswith("after:"):
            rest = start_text[6:]
            if ":" in rest:
                after, _, after_which = rest.partition(":")
            else:
                after = rest
            after = after.strip()
    if after is None:
        return None, None
    if after_which not in ("best", "last"):
        raise ValueError("선행 모델 선택(afterWhich)은 best 또는 last여야 합니다.")
    if not after:
        raise ValueError("선행 작업 이름이 비어 있습니다.")
    dep_job = data["jobs"].get(after)
    if not dep_job:
        raise ValueError(f"선행 작업 '{after}'을(를) 찾을 수 없습니다.")
    dep_status = newmap.status_of(dep_job)
    if dep_status not in (*farm.ACTIVE, "done"):
        raise ValueError(f"선행 작업 '{after}'의 상태({newmap.status_text(dep_job)})에서는 이어 받을 수 없습니다.")
    return after, after_which


def _set_worker_slots(body, data):
    """Validate and update a worker's parallel slot count via hub admin API."""
    machine = body.get("machine")
    if not isinstance(machine, str) or not machine.strip():
        raise ValueError("워커 이름을 지정해 주세요.")
    machine = machine.strip()
    worker = data["workers"].get(machine)
    if not worker or not worker.get("approved") or worker.get("retired"):
        raise ValueError("승인된 워커를 찾을 수 없습니다.")
    raw_slots = body.get("slots")
    if isinstance(raw_slots, bool) or isinstance(raw_slots, float):
        raise ValueError("동시 작업 수는 1~4 사이의 정수여야 합니다.")
    if isinstance(raw_slots, int):
        slots = raw_slots
    elif isinstance(raw_slots, str) and re.fullmatch(r"\s*[+-]?\d+\s*", raw_slots):
        slots = int(raw_slots.strip())
    else:
        raise ValueError("동시 작업 수는 1~4 사이의 정수여야 합니다.")
    if not 1 <= slots <= 4:
        raise ValueError("동시 작업 수는 1~4 사이의 정수여야 합니다.")
    import panel_services
    try:
        panel_services.admin({"cmd": "slots", "name": machine, "slots": slots})
    except SystemExit as err:
        raise ValueError(str(err) or "동시 작업 수 변경 실패") from None
    except (OSError, RuntimeError) as error:
        raise ValueError(str(error) or "동시 작업 수 변경 실패") from None
    return {"ok": True, "slots": slots, "text": f"{machine} 동시 작업 수를 {slots}개로 변경했습니다."}


def act(body):
    action = body.get("action")
    if action in ("live-stop", "live-restart"):
        if not LIVE_LOCK.acquire(blocking=False):
            return {"ok": False, "text": "오프라인 주행 작업을 처리 중입니다. 잠시만 기다려 주세요."}
        try:
            return live_control(action)
        finally:
            LIVE_LOCK.release()
    if body.get("action") in ("services-stop", "services-start"):
        if not SERVICE_LOCK.acquire(blocking=False):
            return {"ok": False, "text": "백그라운드 서비스 작업을 처리 중입니다. 잠시만 기다려 주세요."}
        stopping = body["action"] == "services-stop"
        SERVICE_STARTUP.update(state="stopping" if stopping else "starting",
                               text="학습 결과를 저장하고 백그라운드 서비스를 중지하는 중..." if stopping else "백그라운드 서비스를 시작하는 중...")
        def control():
            try:
                if stopping:
                    import panel_services
                    text = panel_services.stop_services(lan_address)
                    SERVICE_STARTUP.update(state="stopped", text=text)
                else:
                    start_services()
            except Exception as error:
                SERVICE_STARTUP.update(state="failed", text=str(error))
            finally:
                SERVICE_LOCK.release()
        threading.Thread(target=control, daemon=True).start()
        return {"ok": True, "text": SERVICE_STARTUP["text"]}
    if str(body.get("action") or "") in ("autopilot-start", "autopilot-stop", "autopilot-resume", "autopilot-dismiss"):
        return autopilot_action(body)
    if str(body.get("action") or "") in ("coach-advise", "coach-test"):
        return coach_action(body)
    action, track, data = body.get("action"), body.get("track"), hub_data()
    if action == "job-replay":
        source = str(body.get("source") or "best")
        if source == "best":
            return start_job_replay(str(body.get("job") or ""), data, bool(body.get("force")))
        return start_job_replay(str(body.get("job") or ""), data, bool(body.get("force")), source)
    if action == "ksv-best":
        name = body.get("job", "")
        try:
            source = best_ksv_source(name)
        except (ValueError, FileNotFoundError) as error:
            return {"ok": False, "text": str(error)}
        return background((action, name), f"최고 모델 KSV 변환({name})", exclusive=True,
                          work_fn=lambda task: best_ksv_export(task, name, source))
    if action == "train-base":
        return submit_base_job(body, data)
    if action == "train-lora":
        return submit_lora_job(body, data)
    row = next((row for row in tracks() if row["track"] == track), None)
    if action == "continue-job":
        name = str(body.get("job") or "")
        job = data["jobs"].get(name)
        if not job:
            return {"ok": False, "text": "패널에서 이 작업을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        job_track = newmap.option(job, "--map", "village_R01")
        kart = newmap.kart_of(job)
        hours = float(body.get("hours") or newmap.option(job, "--hours", "2"))
        if not 0.05 <= hours <= 24:
            return {"ok": False, "text": "학습 시간은 0.05~24시간 사이여야 합니다."}
        repeat = job_repeat(job)
        race = job_race(job)
        # Continue from the best saved model, or the last one when the job never finished a timed race; the page may
        # ask for either one ("from"), and 教练带练 names the model itself, which may be another round's ("model").
        wanted = str(body.get("from") or "")
        if wanted not in ("", "best", "last"):
            return {"ok": False, "text": "시작점은 '최고 기록' 또는 '마지막 상태'만 선택할 수 있습니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        candidates = {"best": (name,), "last": (f"{name}:last",)}.get(wanted, (name, f"{name}:last"))
        if body.get("model"):
            candidates = (str(body["model"]),)
        start = None
        for candidate in candidates:
            try:
                newmap.model_of(candidate, job_track, kart, data, repeat=repeat, race=race)
                start = candidate
                break
            except SystemExit:
                continue
        if not start:
            return {"ok": False, "text": ("이 작업은 완주 기록이 없어 '최고 기록' 모델을 사용할 수 없습니다. '마지막 상태'를 선택해 주세요." if wanted == "best" else
                                          "이 작업은 마지막 모델이 저장되지 않았습니다. '최고 기록'을 선택해 주세요." if wanted == "last" else
                                          "이 작업에는 아직 사용할 수 있는 모델이 저장되지 않았습니다. 기록이 나온 뒤 이어서 학습해 주세요.")}
        machine = str(body.get("machine") or job.get("worker") or "")
        if machine not in data["workers"] or (farm.LOCAL_ONLY and not farm.is_local_worker(machine, data["workers"][machine])):
            machine = next((name for name, record in data["workers"].items()
                            if farm.is_local_worker(name, record) and record.get("approved")), "")
        if not machine:
            return {"ok": False, "text": "로컬 워커를 사용할 수 없어 학습 작업을 시작할 수 없습니다."}
        # Keep every explicit training option of the old job, including its seed; only the hours change.
        settings = {}
        for flag, _, kind, default, *_ in newmap.KNOBS:
            if not visible_setting(flag):
                continue
            raw = newmap.option(job, flag, None)
            if raw is None:
                continue
            try:
                value = kind(float(raw))
            except ValueError:
                continue
            if value != default or flag == "--seed":
                settings[flag] = value
        switches = [flag for flag, *_ in newmap.SWITCHES if flag in job["args"] and visible_setting(flag)]
        advised = None
        if body.get("coach"):
            # The coach's advice for this job, as coach.py checked it: only allowed settings inside their ranges.
            advised = coach().record(name)
            if not advised:
                return {"ok": False, "text": "이 학습에 대한 AI 코치의 조언을 찾을 수 없습니다. 먼저 '코치 분석 요청'을 눌러 주세요."}
            settings, switches = coach_ai.apply(advised["advice"], settings, switches)
        job_arch = str(newmap.option(job, "--arch", "") or "").strip()
        job_critic_loss = newmap.option(job, "--critic-loss", "mse")
        job_sc_raw = str(newmap.option(job, "--shortcut-start", "") or "").strip()
        job_sc_file = Path(job_sc_raw).name if job_sc_raw else ""
        try:
            job_sc_prob = float(newmap.option(job, "--shortcut-start-prob", "0") or 0)
        except (TypeError, ValueError):
            job_sc_prob = 0.0
        job_sc_extra = {}
        if job_sc_file and _is_safe_shortcut_start_basename(job_sc_file) and math.isfinite(job_sc_prob) and 0.0 < job_sc_prob <= 1.0:
            sc_mod = _load_shortcut_start_module()
            sc_dir = _shortcut_start_dir(sc_mod).resolve()
            if (sc_dir / job_sc_file).resolve().parent == sc_dir and (sc_dir / job_sc_file).is_file():
                job_sc_extra = {"shortcutStart": job_sc_file, "shortcutStartProb": job_sc_prob}
        result = act({"action": "custom", "track": job_track, "machine": machine, "hours": hours, "kart": kart,
                      "start": start, "settings": settings, "switches": switches, "repeat": repeat,
                      **({"arch": job_arch} if job_arch and job_arch != "mlp_82" else {}),
                      **({"criticLoss": job_critic_loss} if job_critic_loss in ("hl_gauss", "hl_gauss_popart") else {}),
                      **job_sc_extra,
                      **race_options.fields(race),
                      **({"tag": "coach"} if advised else {})})
        if advised and result.get("ok"):
            created = autopilot_plans.DISPATCHED.search(result.get("text") or "")
            if created:
                coach().mark_applied(name, created[1])  # the next advice is told how this one turned out
        return result
    if action == "driver-update-all":
        candidates = [row for row in driver_inventory(data) if row["state"] in ("missing", "outdated", "failed")]
        if not candidates:
            return {"ok": True, "text": "현재 업데이트할 AI 드라이버가 없습니다. 아직 완주하지 못했거나 카트 리소스를 사용할 수 없는 조합은 제작할 수 없습니다."}
        return background((action,), f"드라이버 {len(candidates)}개 업데이트", exclusive=True,
                          work_fn=lambda task: update_all_drivers(task, candidates))
    if action == "driver-update":
        if not row:
            return {"ok": False, "text": "학습 가능한 해당 트랙이 없습니다. 패널을 새로고침한 뒤 다시 선택해 주세요."}
        kart = body.get("kart", 0)
        if isinstance(kart, bool) or not isinstance(kart, int) or kart not in {entry["id"] for entry in karts()}:
            return {"ok": False, "text": "알 수 없는 카트입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        try:
            repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
        except (TypeError, ValueError):
            return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        if not frequency.valid(repeat):
            return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        try:
            race = request_race(body)
        except ValueError as error:
            return {"ok": False, "text": f"{error} 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        kart_name = next(entry["name"] for entry in karts() if entry["id"] == kart)
        rhythm = "" if repeat == frequency.DEFAULT_REPEAT else f" · {frequency.label(repeat)}"
        settings = "" if race == race_options.DEFAULT else f" · {race_options.label(*race)}"
        target = f"{row['name']} · {kart_name}{settings}{rhythm}"
        args = ["driver", track, "--kart", str(kart), *race_options.cli_args(*race)]
        if repeat != frequency.DEFAULT_REPEAT:
            args += ["--repeat", str(repeat)]
        return background((action, track, kart, repeat, *race), f"최신 주행 업데이트({target})",
                          *args, script=config.LIVE / "live.py",
                          success_text=f"{target}: 새 주행이 준비되었습니다. 오프라인 주행 창을 닫을 필요 없이 게임 페이지를 새로고침하면 적용됩니다.",
                          failure_text=f"{target}: 업데이트에 실패해 기존 드라이버가 유지됩니다.", exclusive=True)
    machine = data["workers"].get(body.get("machine"))
    machine_ok = machine is not None and (
        not farm.LOCAL_ONLY or farm.is_local_worker(body["machine"], machine))
    if action in ("start", "next", "custom") and body.get("machine") and not machine_ok:
        return {"ok": False, "text": "외부 학습 PC가 비활성화되어 로컬 워커에만 작업을 배정할 수 있습니다."}
    if action in ("start", "next") and row and machine_ok:
        hours = float(body.get("hours") or newmap.HOURS[action])
        if not 0.05 <= hours <= 24:
            return {"ok": False, "text": "학습 시간은 0.05~24시간 사이여야 합니다."}
        try:
            repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
        except (TypeError, ValueError):
            return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        if not frequency.valid(repeat):
            return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        try:
            race = request_race(body)
        except ValueError as error:
            return {"ok": False, "text": f"{error} 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        kart = int(body.get("kart") or 0)
        if kart not in {entry["id"] for entry in karts()}:
            return {"ok": False, "text": "알 수 없는 카트입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        critic_loss = str(body.get("criticLoss") or "mse").strip()
        if critic_loss not in ("mse", "hl_gauss", "hl_gauss_popart"):
            return {"ok": False, "text": "알 수 없는 크리틱 손실 방식입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        critic_popart_reset, popart_reset_err = _parse_popart_reset(body)
        if popart_reset_err:
            return {"ok": False, "text": popart_reset_err}
        critic_bins_val = None
        critic_vmin_val = None
        critic_vmax_val = None
        if critic_loss in ("hl_gauss", "hl_gauss_popart"):
            raw_cb = body.get("criticBins")
            if raw_cb is not None and raw_cb != "":
                if isinstance(raw_cb, bool) or not isinstance(raw_cb, (int, float)) or int(raw_cb) != raw_cb or not 5 <= int(raw_cb) <= 255:
                    return {"ok": False, "text": "HL-Gauss 분포 구간 수(bins)는 5~255 사이의 정수여야 합니다."}
                critic_bins_val = int(raw_cb)
            raw_vmin = body.get("criticVmin")
            if raw_vmin is not None and raw_vmin != "":
                if isinstance(raw_vmin, bool) or not isinstance(raw_vmin, (int, float)) or not math.isfinite(raw_vmin) or not -50.0 <= float(raw_vmin) <= 0.0:
                    return {"ok": False, "text": "HL-Gauss 가치 하한(vmin)은 -50~0 사이의 숫자여야 합니다."}
                critic_vmin_val = float(raw_vmin)
            raw_vmax = body.get("criticVmax")
            if raw_vmax is not None and raw_vmax != "":
                if isinstance(raw_vmax, bool) or not isinstance(raw_vmax, (int, float)) or not math.isfinite(raw_vmax) or not 0.0 <= float(raw_vmax) <= 50.0:
                    return {"ok": False, "text": "HL-Gauss 가치 상한(vmax)은 0~50 사이의 숫자여야 합니다."}
                critic_vmax_val = float(raw_vmax)
            def_vmin, def_vmax = (-5.0, 5.0) if critic_loss == "hl_gauss_popart" else (-10.0, 10.0)
            if (critic_vmin_val if critic_vmin_val is not None else def_vmin) >= (critic_vmax_val if critic_vmax_val is not None else def_vmax):
                return {"ok": False, "text": "HL-Gauss 가치 하한(vmin)은 상한(vmax)보다 작아야 합니다."}
        link_args = []
        raw_link_reward = body.get("linkReward")
        if raw_link_reward is not None and raw_link_reward != "":
            if isinstance(raw_link_reward, bool) or not isinstance(raw_link_reward, (int, float)) or not math.isfinite(raw_link_reward) or not 0.0 <= float(raw_link_reward) <= 50.0:
                return {"ok": False, "text": "연계 드리프트 보상(linkReward)은 0~50 사이의 숫자여야 합니다."}
            if float(raw_link_reward) > 0.0:
                link_args += ["--link-reward", f"{float(raw_link_reward):g}"]
        raw_link_min_kmh = body.get("linkMinKmh")
        if raw_link_min_kmh is not None and raw_link_min_kmh != "":
            if isinstance(raw_link_min_kmh, bool) or not isinstance(raw_link_min_kmh, (int, float)) or not math.isfinite(raw_link_min_kmh) or not 0.0 <= float(raw_link_min_kmh) <= 500.0:
                return {"ok": False, "text": "연계 드리프트 최소 속도(linkMinKmh)는 0~500 사이의 숫자여야 합니다."}
            if float(raw_link_min_kmh) != 180.0:
                link_args += ["--link-min-kmh", f"{float(raw_link_min_kmh):g}"]
        if body.get("linkRewardAnneal"):
            link_args.append("--link-reward-anneal")
        sc_args, sc_file, sc_prob, sc_err = _parse_shortcut_start_args(body, track)
        if sc_err:
            return {"ok": False, "text": sc_err, "error": sc_err, "_http_status": 400}
        args = [action, track, body["machine"], f"{hours:g}"]
        args += race_options.cli_args(*race)
        if repeat != frequency.DEFAULT_REPEAT:
            args += ["--repeat", str(repeat)]
        if kart:
            args += ["--kart", str(kart)]  # 0/absent keeps the exact old path: practice kart V1
        arch = str(body.get("arch") or "").strip()
        if arch and arch != "mlp_82":
            try:
                model_registry.get_backbone(arch)
            except ValueError as error:
                return {"ok": False, "text": str(error)}
            # Non-default single-mode backbone submits directly to farm with --arch so train.py routes to train_unified.
            job_slug = _unique_job_name(
                f"{track}-{arch}-k{kart}{race_options.tag(*race)}{frequency.tag(repeat)}", data["jobs"]
            )
            seed_val = body.get("seed") if body.get("seed") is not None else secrets.randbelow(1_000_000)
            direct_args = [
                "--train-mode", "single", "--arch", arch, "--map", track, "--hours", f"{hours:g}",
                "--rules", str(newmap.RULES), "--seed", str(int(seed_val)), *race_options.cli_args(*race),
            ]
            if repeat != frequency.DEFAULT_REPEAT:
                direct_args += ["--repeat", str(repeat)]
            if kart:
                direct_args += ["--kart", str(kart)]
            if body.get("bf16"):
                direct_args.append("--bf16")
            if body.get("minibatch") is not None and not isinstance(body.get("minibatch"), bool):
                direct_args += ["--minibatch", str(int(body["minibatch"]))]
            if body.get("lr") is not None and not isinstance(body.get("lr"), bool):
                direct_args += ["--lr", f"{float(body['lr']):g}"]
            if critic_loss in ("hl_gauss", "hl_gauss_popart"):
                direct_args += ["--critic-loss", critic_loss]
                if critic_bins_val is not None:
                    direct_args += ["--critic-bins", str(critic_bins_val)]
                if critic_vmin_val is not None:
                    direct_args += ["--critic-vmin", f"{critic_vmin_val:g}"]
                if critic_vmax_val is not None:
                    direct_args += ["--critic-vmax", f"{critic_vmax_val:g}"]
                if critic_loss == "hl_gauss_popart" and critic_popart_reset != "auto":
                    direct_args += ["--critic-popart-reset", critic_popart_reset]
            raw_mrt = body.get("minRepressTicks")
            if raw_mrt is not None and raw_mrt != "" and raw_mrt != "auto":
                try:
                    mrt_val = int(raw_mrt)
                except (TypeError, ValueError):
                    return {"ok": False, "text": "키 입력 쿨다운(틱)은 0~60 사이의 정수여야 합니다."}
                if isinstance(raw_mrt, bool) or not 0 <= mrt_val <= 60:
                    return {"ok": False, "text": "키 입력 쿨다운(틱)은 0~60 사이의 정수여야 합니다."}
                direct_args += ["--min-repress-ticks", str(mrt_val)]
            direct_args += link_args
            farm.pack([track])
            if sc_args and sc_file and sc_prob > 0.0:
                sc_src = (_shortcut_start_dir(_load_shortcut_start_module()).resolve() / sc_file).resolve()
                sc_dst = farm.PACK / sc_file
                sc_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sc_src, sc_dst)
                direct_args += ["--shortcut-start", sc_file, "--shortcut-start-prob", f"{sc_prob:g}"]
            farm.ask({"cmd": "submit", "worker": body["machine"], "job": job_slug, "args": direct_args})
            mdir = model_store.resolve_model_dir(job_slug, {"train_mode": "single", "arch": arch}, runs_dir=farm.RUNS, create=True)
            return {"ok": True, "job": job_slug,
                    "text": f"단일 트랙 작업 {job_slug}을(를) 시작했습니다(아키텍처 {arch}, {hours:g}시간). 경로: {model_store.rel_display(mdir)}."}
        if body.get("fromFirst") is not None:
            first = newmap.latest_first_job(track, kart, data, repeat=repeat, race=race)
            if action != "next" or body.get("borrow") is not None or not first or body["fromFirst"] != first:
                return {"ok": False, "text": "이 트랙에서 현재 카트의 가장 최근 1단계 저장 모델만 사용할 수 있습니다. 새로고침한 뒤 다시 선택해 주세요."}
            args += ["--from-first", first]
        if action == "next" and body.get("borrow") is not None:
            borrow = int(body["borrow"])
            # Only an explicit pick of a kart that actually has a finished model on this map is accepted.
            # borrowable() leaves the kart itself out unless a build is selected (then its stock model qualifies).
            if borrow not in {entry["id"] for entry in borrowable(track, kart, repeat, race)}:
                return {"ok": False, "text": "이 트랙에서 이미 기록을 낸 다른 카트(튜닝 적용 시 현재 카트 순정 모델 포함)만 빌려올 수 있습니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
            args += ["--borrow-kart", str(borrow)]
        if body.get("bf16"):
            args.append("--bf16")
        if body.get("minibatch") is not None:
            mb_val = body.get("minibatch")
            if isinstance(mb_val, bool) or not isinstance(mb_val, (int, float)) or int(mb_val) != mb_val or not 4096 <= int(mb_val) <= 16777216:
                return {"ok": False, "text": "미니배치 크기는 4096~16777216 사이의 정수여야 합니다."}
            args += ["--minibatch", str(int(mb_val))]
        if body.get("lr") is not None:
            lr_val = body.get("lr")
            if isinstance(lr_val, bool) or not isinstance(lr_val, (int, float)) or not math.isfinite(lr_val) or not 1e-6 <= float(lr_val) <= 0.01:
                return {"ok": False, "text": "학습률(LR)은 1e-6~0.01 사이의 숫자여야 합니다."}
            args += ["--lr", f"{float(lr_val):g}"]
        if critic_loss in ("hl_gauss", "hl_gauss_popart"):
            args += ["--critic-loss", critic_loss]
            if critic_bins_val is not None:
                args += ["--critic-bins", str(critic_bins_val)]
            if critic_vmin_val is not None:
                args += ["--critic-vmin", f"{critic_vmin_val:g}"]
            if critic_vmax_val is not None:
                args += ["--critic-vmax", f"{critic_vmax_val:g}"]
            if critic_loss == "hl_gauss_popart" and critic_popart_reset != "auto":
                args += ["--critic-popart-reset", critic_popart_reset]
        args += link_args
        args += sc_args
        seed = body.get("seed")
        if seed is None:
            seed = secrets.randbelow(1_000_000)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 999_999:
            return {"ok": False, "text": "랜덤 시드는 0에서 999999 사이여야 합니다."}
        args += ["--seed", str(seed)]
        return run(*args)
    if action == "custom" and row and machine_ok:
        # 自己配一个训练: the page sends only what differs from the standard steps; newmap.py custom checks the values.
        try:
            repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
        except (TypeError, ValueError):
            return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        if not frequency.valid(repeat):
            return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        try:
            race = request_race(body)
        except ValueError as error:
            return {"ok": False, "text": f"{error} 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        kart = int(body.get("kart") or 0)
        if kart not in {entry["id"] for entry in karts()}:
            return {"ok": False, "text": "알 수 없는 카트입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        hours = float(body.get("hours") or 1)
        if not 0.05 <= hours <= 24:
            return {"ok": False, "text": "학습 시간은 0.05~24시간 사이여야 합니다."}
        critic_loss = str(body.get("criticLoss") or "mse").strip()
        if critic_loss not in ("mse", "hl_gauss", "hl_gauss_popart"):
            return {"ok": False, "text": "알 수 없는 크리틱 손실 방식입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        critic_popart_reset, popart_reset_err = _parse_popart_reset(body)
        if popart_reset_err:
            return {"ok": False, "text": popart_reset_err}
        args = ["custom", track, body["machine"], f"{hours:g}"]
        args += race_options.cli_args(*race)
        if repeat != frequency.DEFAULT_REPEAT:
            args += ["--repeat", str(repeat)]
        if kart:
            args += ["--kart", str(kart)]
        try:
            after, after_which = _resolve_custom_after(body, data, track, kart, race, repeat)
        except ValueError as error:
            return {"ok": False, "text": str(error)}
        if after:
            args += ["--after", after, "--after-which", after_which]
        elif body.get("start"):
            name, _, which = str(body["start"]).partition(":")
            start_job = data["jobs"].get(name)
            if not start_job or which not in ("", "last"):
                return {"ok": False, "text": "패널에서 시작점 작업을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
            if newmap.kart_of(start_job) != kart:
                return {"ok": False, "text": "다른 카트의 모델은 이어서 훈련할 수 없습니다."}
            if job_repeat(start_job) != repeat:
                return {"ok": False, "text": "조작 빈도가 다른 모델은 이어서 훈련할 수 없습니다."}
            if job_race(start_job) != race:
                return {"ok": False, "text": "경기 모드/속도/튜닝/펫 설정이 다른 모델은 이어서 훈련할 수 없습니다."}
            if newmap.option(start_job, "--train-mode", "single") == "base":
                return {"ok": False, "text": "베이스 모델은 트랙 커스텀 시작점으로 사용할 수 없습니다."}
            args += ["--from", str(body["start"])]
        kinds = {flag: kind for flag, _, kind, *_ in newmap.KNOBS}
        settings = dict(body.get("settings") or {})
        if any(not visible_setting(flag) for flag in settings):
            return {"ok": False, "text": "일부 설정이 일시적으로 숨겨졌습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        if "--seed" not in settings:
            settings["--seed"] = secrets.randbelow(1_000_000)
        for flag, value in settings.items():
            if (flag not in kinds or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or (kinds[flag] is int and value != int(value))):
                return {"ok": False, "text": "패널에서 인식할 수 없는 설정이 있거나 숫자가 아닌 값이 입력되었습니다. 페이지를 새로고침한 뒤 다시 입력해 주세요."}
            args += [flag, str(int(value)) if kinds[flag] is int else repr(float(value))]
        ksv_ref = str(body.get("ksvReference") or "").strip()
        ksv_weights = float(settings.get("--ksv-time-reward") or 0) + float(settings.get("--ksv-route-reward") or 0)
        if ksv_weights > 0 and not ksv_ref:
            return {"ok": False, "text": "KSV 속도/라인 보상이 입력되어 있습니다. 먼저 현재 트랙의 참고용 KSV 리플레이를 업로드해 주세요."}
        if ksv_ref and ksv_weights <= 0:
            return {"ok": False, "text": "참고용 KSV가 업로드되어 있습니다. KSV 속도 보상 또는 KSV 라인 보상 중 최소 한 항목을 0보다 크게 설정해 주세요."}
        if ksv_ref:
            if not re.fullmatch(r"[0-9a-f]{12}", ksv_ref):
                return {"ok": False, "text": "참고용 KSV ID가 올바르지 않습니다. 다시 업로드해 주세요."}
            if not (farm.STATE / "ksv-references" / f"{ksv_ref}.json").is_file():
                return {"ok": False, "text": "참고용 KSV 파일이 더 이상 존재하지 않습니다. 다시 업로드해 주세요."}
            args += ["--ksv-reference", ksv_ref]
        for flag in body.get("switches") or []:
            if flag not in {name for name, *_ in newmap.SWITCHES} or not visible_setting(flag):
                return {"ok": False, "text": "패널에서 인식할 수 없는 옵션 스위치가 있습니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
            args.append(flag)
        _c_def_vmin, _c_def_vmax = (-5.0, 5.0) if critic_loss == "hl_gauss_popart" else (-10.0, 10.0)
        if float(settings.get("--critic-vmin", _c_def_vmin)) >= float(settings.get("--critic-vmax", _c_def_vmax)):
            return {"ok": False, "text": "HL-Gauss 가치 하한(vmin)은 상한(vmax)보다 작아야 합니다."}
        problem = section_problem(track, body.get("settings") or {})
        if problem:
            return {"ok": False, "text": problem}
        tag = str(body.get("tag") or "")
        if tag and not newmap.TAG.fullmatch(tag):
            return {"ok": False, "text": "메모는 영문자로 시작하는 영문·숫자만 사용할 수 있으며 최대 16자입니다."}
        if tag:
            args += ["--tag", tag]
        arch = str(body.get("arch") or "").strip()
        if arch and arch != "mlp_82":
            try:
                model_registry.get_backbone(arch)
            except ValueError as error:
                return {"ok": False, "text": str(error)}
            args += ["--arch", arch]
        raw_mrt = body.get("minRepressTicks")
        if raw_mrt is not None and raw_mrt != "" and raw_mrt != "auto":
            try:
                mrt_val = int(raw_mrt)
            except (TypeError, ValueError):
                return {"ok": False, "text": "키 입력 쿨다운(틱)은 0~60 사이의 정수여야 합니다."}
            if isinstance(raw_mrt, bool) or not 0 <= mrt_val <= 60:
                return {"ok": False, "text": "키 입력 쿨다운(틱)은 0~60 사이의 정수여야 합니다."}
            args += ["--min-repress-ticks", str(mrt_val)]
        if critic_loss in ("hl_gauss", "hl_gauss_popart"):
            args += ["--critic-loss", critic_loss]
            if critic_loss == "hl_gauss_popart" and critic_popart_reset != "auto":
                args += ["--critic-popart-reset", critic_popart_reset]
        sc_args, sc_file, sc_prob, sc_err = _parse_shortcut_start_args(body, track)
        if sc_err:
            return {"ok": False, "text": sc_err, "error": sc_err, "_http_status": 400}
        args += sc_args
        if body.get("queue") or after:
            args.append("--queue")
        result = run(*args)
        if result.get("ok"):
            created = autopilot_plans.DISPATCHED.search(result.get("text") or "")
            if created:
                result["job"] = created.group(1)
        return result
    if action == "stop" and body.get("job") in data["jobs"]:
        result = run("stop", body["job"])
        if result["ok"]:
            autopilot().note_stopped(body["job"])  # its plan must not start the next step by itself
        return result
    if action == "extend" and body.get("job") in data["jobs"]:
        try:
            add_hours = round(float(body.get("hours", 0)), 2)
        except (TypeError, ValueError):
            return {"ok": False, "text": "연장 시간은 숫자로 입력해 주세요."}
        if add_hours < 0.01 or add_hours > 1000:
            return {"ok": False, "text": "연장 시간은 0.01시간 이상 1000시간 이하로 입력해 주세요."}
        try:
            resp = farm.ask({"cmd": "extend", "job": body["job"], "hours": add_hours})
        except SystemExit as err:
            return {"ok": False, "text": str(err) or "작업 시간을 연장하지 못했습니다."}
        if isinstance(resp, dict) and resp.get("error"):
            return {"ok": False, "text": str(resp["error"])}
        lines = resp.get("lines", []) if isinstance(resp, dict) else []
        return {"ok": True, "hours": resp.get("hours") if isinstance(resp, dict) else None,
                "text": "\n".join(lines) or f"{body['job']}: +{add_hours:.2f}시간 연장됨"}
    if action == "approve" and body.get("machine") in data["workers"]:
        return run("approve", body["machine"], script=farm.HERE / "farm.py")
    if action == "worker-environment":
        import panel_services
        try:
            result = panel_services.admin({"cmd": "prepare-python", "name": body.get("machine")})
            return {"ok": True, "text": "\n".join(result["lines"])}
        except (OSError, RuntimeError) as error:
            return {"ok": False, "text": str(error)}
    if action == "worker-slots":
        try:
            return _set_worker_slots(body, data)
        except ValueError as error:
            return {"ok": False, "text": str(error)}
    if action == "restore" and row:
        return run(action, track)
    if action in ("game", "install", "replay", "probe", "probe-delete") and row:
        kart = int(body.get("kart") or 0)
        if kart not in {entry["id"] for entry in karts()}:
            return {"ok": False, "text": "알 수 없는 카트입니다. 페이지를 새로고침한 뒤 다시 선택해 주세요."}
        try:
            repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
        except (TypeError, ValueError):
            return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        if not frequency.valid(repeat):
            return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        try:
            race = request_race(body)
        except ValueError as error:
            return {"ok": False, "text": f"{error} 페이지를 새로고침한 뒤 다시 시도해 주세요."}
        args = [action, track, *race_options.cli_args(*race)]
        if kart:
            args += ["--kart", str(kart)]
        if repeat != frequency.DEFAULT_REPEAT and action != "probe":
            args += ["--repeat", str(repeat)]
        if action == "probe-delete":
            if not list(newmap.probe_replays(kart, track, repeat=repeat, race=race)):
                return {"ok": True, "text": "이 트랙에는 삭제할 진단 리플레이가 없습니다."}
            return run(*args)
        if action not in ("replay", "probe"):
            return run(*args)
        label = f"{'진단 리플레이 생성' if action == 'probe' else '리플레이 내보내기'}({row['name']}" + (f", 카트 {kart}" if kart else "") + ")"
        if action == "replay" and body.get("job"):  # one job's model instead of the map's fastest
            name, _, which = str(body["job"]).partition(":")
            if name not in data["jobs"] or which not in ("", "last"):
                return {"ok": False, "text": "패널에서 이 작업을 찾을 수 없습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
            args += ["--job", str(body["job"])]
            label = label[:-1] + f", {name} {'마지막 네트워크' if which else '최고 기록'})"
        if action == "probe":
            try:
                repeat = int(body.get("repeat") or frequency.DEFAULT_REPEAT)
            except (TypeError, ValueError):
                return {"ok": False, "text": "알 수 없는 조작 빈도입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
            if not frequency.valid(repeat):
                return {"ok": False, "text": "조작 빈도가 허용 범위를 벗어났습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}
            if repeat != frequency.DEFAULT_REPEAT:
                args += ["--repeat", str(repeat)]
            if not newmap.latest_first_checkpoint(track, kart, data, repeat=repeat, race=race):
                return {"ok": False, "text": "종료되어 체크포인트가 저장된 1단계 학습만 지원합니다. 현재 사용 가능한 저장본이 없습니다."}
        return background((action, track, kart, repeat, *race), label, *args)
    if action == "launch" and body.get("what") in ("hub", "web", "live"):
        return launch(body["what"])
    return {"ok": False, "text": "패널에서 인식할 수 없는 작업입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요."}


CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class PanelServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], CLIENT_DISCONNECT_ERRORS):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True

    def map_viewer(self):
        """A map-viewer handler sharing this request's socket and stream state."""
        handler = map_viewer_handler()
        viewer = handler.__new__(handler)
        viewer.__dict__ = self.__dict__
        return viewer

    def guarded(self, answer):
        # Allow localhost and same-LAN private IPv4/IPv6 clients on the panel port while blocking external hosts.
        server_port = getattr(self.server, "server_port", PORT)
        if not is_allowed_host(self.headers.get("Host"), server_port):
            return self.reply(403, {"error": "forbidden"})
        try:
            answer()
        except CLIENT_DISCONNECT_ERRORS:
            self.close_connection = True
        except StopIteration:
            self.reply(404, {"error": "해당 트랙을 찾을 수 없습니다."})
        except SystemExit as error:
            message = re.sub(r"[A-Za-z]:\\[^\s'\"]*", "…", f"{type(error).__name__}: {error}")
            print(f"요청 {self.path} 실패: {message}", flush=True)
            self.reply(500, {"error": message})
        except Exception as error:  # the page shows it; folders are cut out because they name the Windows user
            message = re.sub(r"[A-Za-z]:\\[^\s'\"]*", "…", f"{type(error).__name__}: {error}")
            print(f"요청 {self.path} 실패: {message}", flush=True)
            self.reply(500, {"error": message})

    def do_GET(self):
        url = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}

        def answer():
            kart = int(query.get("kart") or 0)
            if url.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/panel.css":
                self.reply(200, PAGE_CSS.read_bytes(), "text/css; charset=utf-8")
            elif url.path == "/panel-core.js":
                self.reply(200, PAGE_CORE.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-api.js":
                self.reply(200, PAGE_API.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-appearance.js":
                self.reply(200, PAGE_APPEARANCE.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-updates.js":
                self.reply(200, PAGE_UPDATES.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-notes.js":
                self.reply(200, PAGE_NOTES.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-catalog.js":
                self.reply(200, PAGE_CATALOG.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-task-setup.js":
                self.reply(200, PAGE_TASK_SETUP.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-modes.js":
                self.reply(200, PAGE_MODES.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-novice.js":
                self.reply(200, PAGE_NOVICE.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-coach.js":
                self.reply(200, PAGE_COACH.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-replays.js":
                self.reply(200, PAGE_REPLAYS.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-spectate.js":
                self.reply(200, PAGE_SPECTATE.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel-spec-inspector.js":
                self.reply(200, PAGE_SPEC_INSPECTOR.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/panel.js":
                self.reply(200, PAGE_JS.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/api/trash":
                self.reply(200, {"ok": True, "items": list_trash_items(), "trash": trash_summary()})
            elif url.path == "/api/panel-health":
                self.reply(200, {"application": config.PANEL_APPLICATION,
                                 "contract": config.PANEL_CONTRACT,
                                 "pid": os.getpid(), "started": STARTED})
            elif url.path == "/api/static":
                self.reply(200, static_catalog())
            elif url.path == "/api/base-models":
                self.reply(200, {"baseModels": model_store.list_base_models(hub_jobs=hub_data()["jobs"]),
                                 "backbones": model_registry.list_backbones()})
            elif url.path == "/api/ksv-library":
                self.reply(200, ksv_library.scan(force=query.get("force") == "1"))
            elif url.path == "/api/overview":
                self.reply(200, overview(kart, "kart" not in query, query_race(query)))
            elif url.path == "/api/environment":
                self.reply(200, environment_status())
            elif url.path == "/api/appearance":
                self.reply(200, {"settings": appearance.load(), "catalog": appearance.catalog()})
            elif url.path == "/api/panel-settings":
                self.reply(200, {"settings": load_panel_settings()})
            elif url.path == "/api/custom-presets":
                self.reply(200, load_custom_presets_with_errors())
            elif url.path == "/api/shortcut-starts":
                try:
                    self.reply(200, list_shortcut_starts_api(query.get("track", "")))
                except ValueError as error:
                    self.reply(400, {"ok": False, "error": str(error)})
            elif url.path == "/api/live-progress":
                self.reply(200, live_progress_snapshot())
            elif url.path == "/api/updates":
                self.reply(200, panel_updates.status())
            elif url.path == "/api/update-guide":
                self.reply(200, panel_updates.update_guide())
            elif url.path == "/api/model-export":
                try:
                    data, filename = model_export(query.get("job", ""), query.get("which", ""))
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except FileNotFoundError as error:
                    return self.reply(404, {"error": str(error)})
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/keys-export":
                try:
                    data, filename = keys_export(query.get("job", ""))
                except FileNotFoundError as error:
                    return self.reply(404, {"error": str(error)})
                except KeysExportBusy as error:
                    return self.reply(409, {"error": str(error)})
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except subprocess.TimeoutExpired:
                    return self.reply(504, {"error": "키 입력 생성 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/ksv-best-download":
                with LOCK:
                    result = KSV_RESULTS.get(query.get("id", ""))
                if result is None:
                    return self.reply(404, {"error": "이 KSV가 만료되었거나 패널이 재시작되었습니다. 다시 생성해 주세요."})
                data, filename = result
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/spectate-ksv":
                try:
                    path, filename = spectate.download(query.get("id", ""))
                    data = path.read_bytes()
                except (KeyError, OSError):
                    return self.reply(404, {"error": "병합된 KSV가 존재하지 않거나 이동되었습니다."})
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/ai-export":
                found = live_export()
                if not found:
                    return self.reply(404, {"error": "AI 라이브 세션에서 아직 완료되어 제출된 경기가 없습니다."})
                data = json.dumps(found, ensure_ascii=False).encode("utf-8")
                filename = quote(live_export_filename(found), safe="._-")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/replays":
                self.reply(200, {"replays": replay_library().catalog()})
            elif url.path in ("/api/race", "/api/replay"):
                library = replay_library()
                ident = query.get("id") or next(iter(library.files()), "")
                try:
                    raw = library.read(ident)
                except KeyError:
                    return self.reply(404, {"error": "리플레이가 존재하지 않습니다."})
                except (ValueError, OSError) as error:
                    return self.reply(422, {"error": f"리플레이 파일을 재생할 수 없습니다: {error}"[:240]})
                zipped = "gzip" in self.headers.get("Accept-Encoding", "")
                data = gzip.compress(raw, compresslevel=3) if zipped else raw
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Vary", "Accept-Encoding")
                if zipped:
                    self.send_header("Content-Encoding", "gzip")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/race":
                location = "/race/" + (f"?{url.query}" if url.query else "")
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path in ("/race/", "/race/index.html"):
                self.reply(200, RACE_INDEX.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/race/style.css":
                self.reply(200, RACE_STYLE.read_bytes(), "text/css; charset=utf-8")
            elif url.path == "/race/viewer.js":
                if not RACE_BUNDLE.is_file():
                    return self.reply(503, "경기 플레이어 리소스가 아직 준비되지 않았습니다. 잠시 후 다시 시도해 주세요.", "text/plain; charset=utf-8")
                self.reply(200, RACE_BUNDLE.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/api/critic-traces":
                self.reply(200, {"traces": list_critic_traces(), "jobs": list_critic_trace_jobs()})
            elif url.path == "/api/critic-trace":
                target = resolve_critic_trace(query.get("file", ""))
                if target is None:
                    return self.reply(404, {"error": "요청한 크리틱 트레이스 파일을 찾을 수 없습니다."})
                ver = stamp(target)
                if ver is None:
                    return self.reply(404, {"error": "요청한 크리틱 트레이스 파일을 찾을 수 없습니다."})
                etag = f'"{ver[0]:x}-{ver[1]:x}"'
                inm = self.headers.get("If-None-Match", "")
                if inm and (inm.strip() == "*" or any(part.strip().removeprefix("W/") == etag for part in inm.split(","))):
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Vary", "Accept-Encoding")
                    self.end_headers()
                    return
                zipped = "gzip" in self.headers.get("Accept-Encoding", "")
                if zipped:
                    gz_key = str(target)
                    with LOCK:
                        gz_hit = _CRITIC_TRACE_GZ_CACHE.get(gz_key)
                        if gz_hit is not None and gz_hit[0] == ver:
                            _CRITIC_TRACE_GZ_CACHE.move_to_end(gz_key)
                            data = gz_hit[1]
                        else:
                            data = None
                    if data is None:
                        data = gzip.compress(target.read_bytes(), compresslevel=3)
                        with LOCK:
                            _CRITIC_TRACE_GZ_CACHE[gz_key] = (ver, data)
                            _CRITIC_TRACE_GZ_CACHE.move_to_end(gz_key)
                            while len(_CRITIC_TRACE_GZ_CACHE) > _CRITIC_TRACE_GZ_MAX:
                                _CRITIC_TRACE_GZ_CACHE.popitem(last=False)
                else:
                    data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Vary", "Accept-Encoding")
                if zipped:
                    self.send_header("Content-Encoding", "gzip")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/job-heatmap":
                job_name = (query.get("job") or "").strip()
                if not job_name:
                    return self.reply(400, {"ok": False, "error": "작업 이름이 필요합니다."})
                raw_job = (hub_data().get("jobs") or {}).get(job_name)
                summary = job_heatmap_summary(job_name, job=raw_job, include_probs=True)
                if summary is None:
                    return self.reply(200, {"ok": True, "available": False, "job": job_name})
                self.reply(200, {"ok": True, "available": True, "job": job_name, "heatmap": summary})
            elif url.path == "/api/vizbin-export":
                job_name = (query.get("job") or "").strip()
                which = (query.get("which") or "best").strip()
                dtype = (query.get("dtype") or "f16").strip()
                if not job_name:
                    return self.reply(400, {"error": "작업 이름이 필요합니다."})
                try:
                    data, filename = vizbin_export(job_name, which=which, dtype=dtype)
                except ValueError as exc:
                    return self.reply(400, {"error": str(exc)})
                except FileNotFoundError as exc:
                    return self.reply(404, {"error": str(exc)})
                except Exception as exc:
                    return self.reply(500, {"error": f".vizbin 내보내기 실패: {exc}"})
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/critic-obs-export":
                job_name = (query.get("job") or "").strip()
                which = (query.get("which") or "best").strip()
                if not job_name:
                    return self.reply(400, {"error": "작업 이름이 필요합니다."})
                try:
                    data, filename = critic_obs_export(job_name, which=which)
                except ValueError as exc:
                    return self.reply(400, {"error": str(exc)})
                except FileNotFoundError as exc:
                    return self.reply(404, {"error": str(exc)})
                except RuntimeError as exc:
                    return self.reply(409, {"error": str(exc)})
                except Exception as exc:
                    return self.reply(500, {"error": f"obs 크리틱 JSON 내보내기 실패: {exc}"})
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/ai-bundle-export":
                job_name = (query.get("job") or "").strip()
                which = (query.get("which") or "best").strip()
                dtype = (query.get("dtype") or "f16").strip()
                if not job_name:
                    return self.reply(400, {"error": "작업 이름이 필요합니다."})
                try:
                    data, filename = ai_bundle_export(job_name, which=which, dtype=dtype)
                except ValueError as exc:
                    return self.reply(400, {"error": str(exc)})
                except FileNotFoundError as exc:
                    return self.reply(404, {"error": str(exc)})
                except RuntimeError as exc:
                    return self.reply(409, {"error": str(exc)})
                except Exception as exc:
                    return self.reply(500, {"error": f"AI 패키지(.zip) 내보내기 실패: {exc}"})
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/critic-export":
                job_name = (query.get("job") or "").strip()
                if not job_name:
                    return self.reply(400, {"error": "작업 이름이 필요합니다."})
                raw_job = (hub_data().get("jobs") or {}).get(job_name)
                trace_path = _find_latest_job_critic_trace(job_name, job=raw_job)
                if trace_path is None:
                    return self.reply(404, {"error": "아직 생성된 크리틱 히트맵 트레이스가 없습니다. 첫 평가 완료 후 다시 시도하거나 히트맵 평가를 먼저 실행해 주세요."})
                try:
                    raw_trace = json.loads(trace_path.read_text("utf-8"))
                except Exception as exc:
                    return self.reply(500, {"error": f"크리틱 트레이스 파일 읽기 실패: {exc}"})
                summary = _summarize_critic_trace(trace_path, raw_trace, include_probs=True)
                export_payload = {
                    "format": "kart-critic-export-v1",
                    "job": job_name,
                    "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "traceFile": trace_path.name,
                    "summary": summary,
                    "trace": raw_trace,
                }
                data = json.dumps(export_payload, ensure_ascii=False, indent=2).encode("utf-8")
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", job_name).strip("_") or "critic"
                ts = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
                filename = f"{safe_name}-critic-data-{ts}.json"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/heatmap":
                location = "/heatmap/" + (f"?{url.query}" if url.query else "")
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path in ("/heatmap/", "/heatmap/index.html"):
                v_js = _heatmap_source_hash()
                v_css = hashlib.sha256(HEATMAP_STYLE.read_bytes()).hexdigest()[:12] if HEATMAP_STYLE.is_file() else v_js
                html = HEATMAP_INDEX.read_text("utf-8")
                html = html.replace('href="style.css"', f'href="style.css?v={v_css}"')
                html = html.replace('src="viewer.js"', f'src="viewer.js?v={v_js}"')
                self.reply(200, html.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/heatmap/style.css":
                self.reply(200, HEATMAP_STYLE.read_bytes(), "text/css; charset=utf-8")
            elif url.path == "/heatmap/viewer.js":
                bundle = ensure_heatmap_bundle()
                if bundle is None:
                    return self.reply(503, "3D 히트맵 뷰어 번들이 아직 준비되지 않았습니다. 클라이언트 설치 후 다시 시도해 주세요.", "text/plain; charset=utf-8")
                self.reply(200, bundle.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path.startswith("/heatmap/chunks/"):
                chunk_name = url.path[len("/heatmap/chunks/"):]
                chunk_dir = (HEATMAP_BUNDLE.parent / "chunks").resolve()
                chunk_file = (chunk_dir / chunk_name).resolve()
                try:
                    chunk_file.relative_to(chunk_dir)
                except ValueError:
                    return self.reply(403, {"error": "forbidden"})
                if not chunk_file.is_file():
                    return self.reply(404, {"error": "chunk not found"})
                self.reply(200, chunk_file.read_bytes(), "text/javascript; charset=utf-8")
            elif url.path == "/api/diagnostics":
                data, filename = diagnostics.create_archive()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/api/map":
                try:
                    repeat = int(query.get("repeat") or frequency.DEFAULT_REPEAT)
                except ValueError:
                    repeat = frequency.DEFAULT_REPEAT
                if not frequency.valid(repeat):
                    repeat = frequency.DEFAULT_REPEAT
                self.reply(200, detail(query.get("track", ""), kart, repeat, query_race(query)))
            elif url.path == "/api/trace":
                found = trace(query.get("track", ""), query.get("file", ""), kart)
                self.reply(200 if found else 404, found or {"error": "해당 리플레이가 없습니다."})
            elif url.path == "/api/sections":
                self.reply(200, track_sections(query.get("track", "")))
            elif url.path == "/api/coach":
                self.reply(200, coach().public())
            elif url.path == "/api/coach-advice":
                name = query.get("job", "")
                if name not in hub_data()["jobs"]:
                    return self.reply(404, {"error": "해당 작업이 없습니다."})
                self.reply(200, coach_status(name))
            elif url.path == "/api/coach-prompt":
                name = query.get("job", "")
                if name not in hub_data()["jobs"]:
                    return self.reply(404, {"error": "해당 작업이 없습니다."})
                try:
                    self.reply(200, coach_prompt(name))
                except coach_ai.CoachError as error:
                    self.reply(400, {"error": str(error)})
            elif url.path == "/api/lineage":
                found = lineage(query.get("job", ""))
                self.reply(200 if found else 404, found or {"error": "해당 작업의 계보 기록이 없습니다."})
            elif url.path == "/api/job":
                found = job_detail(query.get("name", ""))
                self.reply(200 if found else 404, found or {"error": "해당 작업이 없습니다."})
            elif url.path == "/api/evolution":
                # The newest record-breaking races of a training chain: what "进化赛" can put in one race.
                try:
                    self.reply(200, spectate.evolution_summary(query.get("job", ""), hub_data()))
                except ValueError as error:
                    self.reply(400, {"error": str(error)})
            elif url.path == "/api/task":
                with LOCK:
                    found = TASKS.get(query.get("id", ""))
                    found = json.loads(json.dumps(found)) if found else None
                self.reply(200 if found else 404, found or {"error": "해당 백그라운드 작업이 없습니다."})
            elif url.path == "/maps":
                location = "/maps/" + (f"?{url.query}" if url.query else "")
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path.startswith("/maps/") or url.path.startswith(("/p3553/", "/__p3553/", "/assets/")):
                if url.path.startswith("/maps/"):
                    self.path = "/" + url.path[len("/maps/"):] + (f"?{url.query}" if url.query else "")
                self.map_viewer()._get()
            elif url.path.startswith("/img/"):
                # Only a bare track id from the map table, so no path traversal. Track ids are [A-Za-z0-9_].
                tid = url.path[len("/img/"):].strip().lower()
                # A virtual map reuses its base track's artwork.
                base = tid.split("-vw-", 1)[0]
                if re.fullmatch(r"[a-z0-9_-]+", tid) and re.fullmatch(r"[a-z0-9_]+", base):
                    image = TRACK_IMG / f"{base}.png"
                    if not image.is_file() and base.endswith("_rvs"):
                        image = TRACK_IMG / f"{base[:-4]}.png"
                    if image.is_file():
                        self.reply(200, image.read_bytes(), "image/png")
                    else:
                        self.reply(404, b"", "image/png")
                else:
                    self.reply(404, b"", "image/png")
            elif url.path.startswith("/kart-img/"):
                # Only a bare numeric kart id, so no path traversal.
                name = url.path[len("/kart-img/"):].strip()
                image = kart_image_path(name)
                if image is not None:
                    self.reply(200, image.read_bytes(), "image/webp")
                else:
                    self.reply(404, b"", "image/webp")
            else:
                self.reply(404, {"error": "not found"})
        self.guarded(answer)

    def do_POST(self):
        def answer():
            origin = self.headers.get("Origin")
            host_header = self.headers.get("Host")
            server_port = getattr(self.server, "server_port", PORT)
            # The wall editor is served under /maps/ but its store belongs to
            # the map-viewer handler.  Forward the write instead of duplicating
            # the validation and JSON layout here.
            if self.path.startswith("/maps/api/virtual-walls"):
                self.path = self.path[len("/maps"):]
                try:
                    self.map_viewer().do_POST()
                finally:
                    with LOCK:
                        CACHE.pop("maps", None)
                        CACHE.pop("races", None)
                return
            if self.path.startswith("/maps/api/shortcut-starts"):
                self.path = self.path[len("/maps"):]
                self.map_viewer().do_POST()
                return
            if self.path == "/api/critic-trace-eval":
                if not is_allowed_origin(origin, host_header, server_port) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("요청 내용이 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    job_name = body.get("job")
                    which = body.get("which") or "best"
                    trace = evaluate_critic_trace(job_name, which)
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
                except FileNotFoundError as error:
                    return self.reply(404, {"error": str(error)})
                except RuntimeError as error:
                    return self.reply(409, {"error": str(error)})
                return self.reply(200, {"ok": True, "trace": trace})
            if self.path == "/api/updates":
                if not is_allowed_origin(origin, host_header, server_port) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("설정 내용이 올바르지 않습니다.")
                    settings = panel_updates.save_settings(json.loads(self.rfile.read(size)))
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
                return self.reply(200, {"settings": settings})
            if self.path == "/api/coach":
                # The key is written to this computer only; the answer carries its last four characters at most.
                if not is_allowed_origin(origin, host_header, server_port) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "forbidden"})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("설정 내용이 올바르지 않습니다.")
                    settings = coach().save(json.loads(self.rfile.read(size)))
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
                return self.reply(200, {"settings": settings})
            if self.path == "/api/appearance":
                if not is_allowed_origin(origin, host_header, server_port) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "forbidden"})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 2048:
                        raise ValueError("외관 설정 요청 크기가 올바르지 않습니다.")
                    settings = appearance.save(json.loads(self.rfile.read(size)))
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
                return self.reply(200, {"settings": settings})
            if self.path == "/api/panel-settings":
                if not is_allowed_origin(origin, host_header, server_port) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "forbidden"})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 2048:
                        raise ValueError("패널 설정 요청 크기가 올바르지 않습니다.")
                    settings = save_panel_settings(json.loads(self.rfile.read(size)))
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
                return self.reply(200, {"settings": settings})
            if self.path == "/api/custom-presets":
                if not is_allowed_origin(origin, host_header, server_port) or self.headers.get_content_type() != "application/json":
                    return self.reply(403, {"error": "forbidden"})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 65536:
                        raise ValueError("프리셋 요청 크기가 올바르지 않습니다.")
                    result = handle_custom_presets(json.loads(self.rfile.read(size)))
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/environment-repair":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if os.name != "nt":
                    return self.reply(400, {"error": "자동 복구는 Windows에서만 지원됩니다. 프로젝트 폴더에서 setup.command를 실행해 주세요."})
                root = config.ROOT
                setup = root / "setup.bat"
                if not setup.is_file():
                    return self.reply(404, {"error": "setup.bat을 찾을 수 없습니다. 프로젝트 압축을 다시 풀어 주세요."})
                subprocess.Popen(["cmd.exe", "/c", "start", "", str(setup)], cwd=root,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.reply(200, {"ok": True, "text": "복구 창을 열었습니다. 완료된 후 패널로 돌아와 새로고침해 확인해 주세요."})
                return
            if self.path == "/api/cohort-preview":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "forbidden"})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 512 * 1024:
                        raise ValueError("매트릭스 미리보기 요청이 너무 크거나 비어 있습니다.")
                    body = json.loads(self.rfile.read(size))
                    return self.reply(200, cohort_preview(body))
                except (ValueError, UnicodeError) as error:
                    return self.reply(400, {"error": str(error)})
            if self.path == "/api/model-import":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "forbidden"})
                try:
                    kind = (self.headers.get("X-Model-Kind") or "").strip().lower()
                    limit = model_import.BASE_MAX_BYTES if kind == "base" else model_import.MAX_BYTES
                    size = int(self.headers.get("Content-Length", 0))
                    if size <= 0 or size > limit:
                        return self.reply(413, {"error": f"PT 파일이 비어 있거나 {limit // (1024 * 1024)}MB를 초과합니다."})
                    if self.headers.get("Content-Type", "").split(";")[0] != "application/octet-stream":
                        return self.reply(400, {"error": "PT 파일을 업로드해 주세요."})
                    payload = self.rfile.read(size)
                    if len(payload) != size:
                        return self.reply(400, {"error": "업로드된 내용이 불완전합니다. 다시 시도해 주세요."})
                    filename = unquote(self.headers.get("X-Model-Filename", ""))
                    if kind == "base":
                        result = model_import.import_base_model(
                            filename, payload, farm.STATE, farm.RUNS,
                            name_override=unquote(self.headers.get("X-Model-Name", "")),
                        )
                    else:
                        result = model_import.import_model(filename, payload,
                            farm.STATE, farm.RUNS, tracks(), {entry["id"] for entry in karts()})
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/ksv-reference":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 16 * 1024 * 1024:
                        raise ValueError("KSV 리플레이가 비어 있거나 16MB 제한을 초과합니다.")
                    payload = self.rfile.read(size)
                    track = unquote(self.headers.get("X-KSV-Track", "")).strip()
                    filename = unquote(self.headers.get("X-KSV-Filename", "")).strip()
                    result = import_ksv_reference(track, filename, payload)
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except subprocess.TimeoutExpired:
                    return self.reply(504, {"error": "KSV 리플레이 분석 시간이 초과되었습니다. 다시 시도해 주세요."})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/job-trash":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "삭제 요청 형식이 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("삭제 요청 내용이 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    job_name = body.get("job") if isinstance(body, dict) else None
                    result = trash_job(job_name)
                except KeyError as error:
                    return self.reply(404, {"error": str(error.args[0] if error.args else error)})
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except OSError as error:
                    return self.reply(500, {"error": f"휴지통 이동 실패: {error}"})
                return self.reply(200, result)
            if self.path == "/api/job-trash-batch":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "일괄 삭제 요청 형식이 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 65536:
                        raise ValueError("일괄 삭제 요청 크기가 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    raw_jobs = body.get("jobs") if isinstance(body, dict) else None
                    if not isinstance(raw_jobs, list) or not raw_jobs:
                        raise ValueError("휴지통으로 이동할 작업을 1개 이상 선택해 주세요.")
                    unique_jobs = []
                    seen = set()
                    for item in raw_jobs:
                        if isinstance(item, str) and item and item not in seen:
                            seen.add(item)
                            unique_jobs.append(item)
                    if not unique_jobs:
                        raise ValueError("유효한 작업명이 없습니다.")
                    if len(unique_jobs) > 200:
                        raise ValueError("한 번에 최대 200개까지 이동할 수 있습니다.")
                except (ValueError, json.JSONDecodeError) as error:
                    return self.reply(400, {"error": str(error)})
                moved, failed, total_bytes = [], [], 0
                for job_name in unique_jobs:
                    try:
                        res = trash_job(job_name)
                        moved.append({"name": res.get("name", job_name), "bytes": int(res.get("bytes", 0))})
                        total_bytes += int(res.get("bytes", 0))
                    except (KeyError, ValueError, OSError) as error:
                        msg = str(error.args[0] if isinstance(error, KeyError) and error.args else error)
                        failed.append({"name": job_name, "error": msg})
                if not moved and failed:
                    return self.reply(400, {"ok": False, "error": failed[0]["error"], "failed": failed})
                return self.reply(200, {"ok": True, "moved": moved, "failed": failed,
                                        "count": len(moved), "bytes": total_bytes, "trash": trash_summary()})
            if self.path == "/api/trash-empty":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "휴지통 비우기 요청 형식이 올바르지 않습니다."})
                try:
                    result = empty_trash()
                except OSError as error:
                    return self.reply(500, {"error": f"휴지통 비우기 실패: {error}"})
                return self.reply(200, result)
            if self.path == "/api/trash-restore":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "복구 요청 형식이 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("복구 요청 내용이 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    trash_id = body.get("id") if isinstance(body, dict) else None
                    result = restore_trash_item(trash_id)
                except KeyError as error:
                    return self.reply(404, {"error": str(error.args[0] if error.args else error)})
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except OSError as error:
                    return self.reply(500, {"error": f"휴지통 복구 실패: {error}"})
                return self.reply(200, result)
            if self.path == "/api/trash-delete":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "영구 삭제 요청 형식이 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("영구 삭제 요청 내용이 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    trash_id = body.get("id") if isinstance(body, dict) else None
                    result = delete_trash_item(trash_id)
                except KeyError as error:
                    return self.reply(404, {"error": str(error.args[0] if error.args else error)})
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except OSError as error:
                    return self.reply(500, {"error": f"영구 삭제 실패: {error}"})
                return self.reply(200, result)
            if self.path == "/api/replay-delete":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "리플레이 삭제 요청 형식이 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("리플레이 삭제 요청 내용이 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    ident = body.get("id") if isinstance(body, dict) else None
                    if not isinstance(ident, str) or not ident:
                        raise ValueError("삭제할 리플레이가 지정되지 않았습니다.")
                    library = replay_library()
                    path = library.files().get(ident)
                    if path is None:
                        return self.reply(404, {"error": "리플레이가 존재하지 않거나 이미 삭제되었습니다."})
                    merged = None
                    try:
                        replay = json.loads(path.read_text("utf-8"))
                        merged = ((replay.get("metadata") or {}).get("replay") or {}).get("mergedKsv")
                    except (OSError, ValueError, AttributeError):
                        pass
                    library.delete(ident)
                except KeyError:
                    return self.reply(404, {"error": "리플레이가 존재하지 않거나 이미 삭제되었습니다."})
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except OSError as error:
                    return self.reply(500, {"error": f"리플레이 삭제 실패: {error}"})
                try:
                    merged_deleted = spectate.delete_merged(merged) if isinstance(merged, str) else False
                except OSError:
                    merged_deleted = False
                return self.reply(200, {"ok": True, "name": path.stem,
                                        "mergedKsvDeleted": merged_deleted})
            if self.path == "/api/evolution-merge":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("학습 작업 요청이 올바르지 않습니다.")
                    if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                        return self.reply(400, {"error": "학습 작업을 선택해 주세요."})
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict):
                        raise ValueError("학습 작업 요청이 올바르지 않습니다.")
                    if not SPECTATE_LOCK.acquire(blocking=False):
                        return self.reply(409, {"error": "다른 KSV 경기를 병합하는 중입니다. 완료된 후 다시 시도해 주세요."})
                    try:
                        # count: how many of the newest records share the race, 1 to min(total, spectate.EVOLUTION_MAX).
                        raw_count = payload.get("count", spectate.EVOLUTION_LIMIT)
                        result = spectate.merge_evolution(payload.get("job", ""), hub_data(), raw_count)
                    finally:
                        SPECTATE_LOCK.release()
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except FileNotFoundError as error:
                    return self.reply(400, {"error": str(error)})
                except subprocess.TimeoutExpired:
                    return self.reply(504, {"error": "병합 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/ksv-library-upload":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 160 * 1024 * 1024:
                        raise ValueError("KSV 가져오기 내용이 비어 있거나 너무 큽니다.")
                    if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                        return self.reply(400, {"error": "KSV 파일을 선택해 주세요."})
                    if not SPECTATE_LOCK.acquire(blocking=False):
                        return self.reply(409, {"error": "다른 KSV 작업이 처리 중입니다. 잠시 후 다시 시도해 주세요."})
                    try:
                        result = ksv_library.upload_many(json.loads(self.rfile.read(size)))
                    finally:
                        SPECTATE_LOCK.release()
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/ksv-library-delete":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(400, {"error": "삭제 요청 형식이 올바르지 않습니다."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 4096:
                        raise ValueError("삭제 요청 내용이 올바르지 않습니다.")
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        raise ValueError("삭제 요청 내용이 올바르지 않습니다.")
                    if not SPECTATE_LOCK.acquire(blocking=False):
                        return self.reply(409, {"error": "다른 KSV 작업이 처리 중입니다. 잠시 후 다시 시도해 주세요."})
                    try:
                        result = ksv_library.delete(body.get("path", ""))
                    finally:
                        SPECTATE_LOCK.release()
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/ksv-library-dedupe":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                if not SPECTATE_LOCK.acquire(blocking=False):
                    return self.reply(409, {"error": "다른 KSV 작업이 처리 중입니다. 잠시 후 다시 시도해 주세요."})
                try:
                    result = ksv_library.dedupe()
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                finally:
                    SPECTATE_LOCK.release()
                return self.reply(200, result)
            if self.path == "/api/ksv-library-open":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    return self.reply(200, {"ok": True, "folder": ksv_library.open_folder()})
                except OSError as error:
                    return self.reply(500, {"error": str(error)})
            if self.path == "/api/ksv-library-merge":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 64 * 1024:
                        raise ValueError("KSV 병합 요청이 올바르지 않습니다.")
                    if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                        return self.reply(400, {"error": "병합할 KSV를 선택해 주세요."})
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict):
                        raise ValueError("KSV 병합 요청이 올바르지 않습니다.")
                    if not SPECTATE_LOCK.acquire(blocking=False):
                        return self.reply(409, {"error": "다른 KSV 경기를 병합하는 중입니다. 완료된 후 다시 시도해 주세요."})
                    try:
                        result = ksv_library.merge(paths=payload.get("paths"), track=payload.get("track"))
                    finally:
                        SPECTATE_LOCK.release()
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except subprocess.TimeoutExpired:
                    return self.reply(504, {"error": "병합 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/ksv-merge":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if size <= 0 or size > 96 * 1024 * 1024:
                        return self.reply(413, {"error": "KSV 전체 크기가 비어 있거나 너무 큽니다."})
                    if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                        return self.reply(400, {"error": "KSV 파일을 업로드해 주세요."})
                    payload = self.rfile.read(size)
                    if len(payload) != size:
                        return self.reply(400, {"error": "업로드된 내용이 불완전합니다. 다시 시도해 주세요."})
                    if not SPECTATE_LOCK.acquire(blocking=False):
                        return self.reply(409, {"error": "다른 KSV 경기를 병합하는 중입니다. 완료된 후 다시 시도해 주세요."})
                    try:
                        result = spectate.merge_payload(json.loads(payload))
                    finally:
                        SPECTATE_LOCK.release()
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                except FileNotFoundError as error:
                    return self.reply(400, {"error": str(error)})
                except subprocess.TimeoutExpired:
                    return self.reply(504, {"error": "병합 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."})
                except (OSError, RuntimeError) as error:
                    return self.reply(500, {"error": str(error)})
                return self.reply(200, result)
            if self.path == "/api/fingering":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if size <= 0 or size > 32 * 1024 * 1024:
                        return self.reply(413, {"error": "키 입력 파일이 비어 있거나 32MB를 초과합니다."})
                    payload = self.rfile.read(size)
                    if len(payload) != size:
                        return self.reply(400, {"error": "업로드된 내용이 불완전합니다. 다시 시도해 주세요."})
                    mode = self.headers.get("X-Fingering-Mode", "check")
                    if mode not in ("check", "standard", "core"):
                        return self.reply(400, {"error": "작업 유형이 올바르지 않습니다. 패널을 새로고침한 뒤 다시 시도해 주세요."})
                    result, filename, note = fingering_file(payload, mode)
                except ValueError as error:
                    return self.reply(400, {"error": str(error)})
                if filename is None:
                    return self.reply(200, result)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                if note:
                    self.send_header("X-Fingering-Note", quote(note, safe=""))
                self.send_header("Content-Length", str(len(result)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(result)
                return
            if self.path == "/api/ksv-convert":
                if not is_allowed_origin(origin, host_header, server_port):
                    return self.reply(403, {"error": "요청 출처가 올바르지 않습니다. 로컬 패널에서 다시 시도해 주세요."})
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if size <= 0 or size > 32 * 1024 * 1024:
                        return self.reply(413, {"error": "키 입력 파일이 비어 있거나 32MB를 초과합니다."})
                    if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                        return self.reply(400, {"error": "AI 키 입력 JSON 파일을 선택해 주세요."})
                    payload = self.rfile.read(size)
                    if len(payload) != size:
                        return self.reply(400, {"error": "업로드된 내용이 불완전합니다. 다시 시도해 주세요."})
                    mode = self.headers.get("X-KSV-Mode", "download")
                    if mode not in ("download", "install"):
                        return self.reply(400, {"error": "작업 유형이 올바르지 않습니다. 패널을 새로고침한 뒤 다시 시도해 주세요."})
                    if not KSV_LOCK.acquire(blocking=False):
                        return self.reply(409, {"error": "다른 KSV가 제작 중입니다. 완료된 후 다시 시도해 주세요."})
                    try:
                        data, filename, details = ksv_convert(payload, install=mode == "install")
                    finally:
                        KSV_LOCK.release()
                except (ValueError, FileNotFoundError) as error:
                    return self.reply(400, {"error": str(error)})
                except subprocess.TimeoutExpired:
                    return self.reply(504, {"error": "변환 시간이 30초를 초과해 플레이어 데이터를 변경하지 않았습니다. 잠시 후 다시 시도해 주세요."})
                except OSError as error:
                    return self.reply(500, {"error": f"파일 읽기 또는 쓰기 실패: {error}"})
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{quote(filename, safe="._-")}"')
                self.send_header("X-KSV-Result", quote(details, safe="=;,_-. "))
                self.send_header("X-KSV-Installed", "1" if mode == "install" else "0")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path != "/api/do" or not is_allowed_origin(origin, host_header, server_port) or "application/json" not in self.headers.get("Content-Type", ""):
                return self.reply(403, {"error": "forbidden"})
            result = act(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"))
            status = int(result.pop("_http_status", 200)) if isinstance(result, dict) else 200
            self.reply(status, result)
        self.guarded(answer)


def start_services():
    import panel_services
    try:
        text = panel_services.ensure_services(hub_data, lan_address)
        SERVICE_STARTUP.update(state="done", text=text)
    except Exception as error:
        text = f"자동 시작 미완료: {error}"
        SERVICE_STARTUP.update(state="failed", text=text)
    print(text, flush=True)


def main():
    global PORT, OWN_ORIGINS, AUTOPILOT_WATCHING
    try:
        process_lifetime.install()
    except OSError as error:
        print(f"프로세스 수명 주기 보호 비활성화: {error}", flush=True)
    if "--port" in sys.argv[1:-1]:  # a second panel beside the one in use, to try a change of the panel itself
        PORT = int(sys.argv[sys.argv.index("--port") + 1])
        OWN_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}
    address = f"http://127.0.0.1:{PORT}/"
    if listening(PORT):
        state = running_panel_state(PORT)
        if state == "ready":
            print("학습 패널이 이미 실행 중이어서 브라우저 페이지를 다시 열었습니다.")
            if "--no-browser" not in sys.argv:
                process_lifetime.open_url(address)
            return
        if state in ("legacy", "stale") and stop_stale_panel(PORT):
            print("구버전 패널이 감지되어 기존 프로세스를 종료하고 새 버전을 시작합니다…", flush=True)
        else:
            print("학습 패널 포트가 구버전 또는 알 수 없는 프로그램에서 사용 중입니다. 종료 후 start.bat을 다시 실행해 주세요.", flush=True)
            return
    try:
        node = replay_node()
        if not node:
            raise ValueError("Node.js를 찾을 수 없습니다. 먼저 초기 설치를 완료해 주세요")
        build_viewers(config.ROOT, config.CACHE / "workspace", node)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"리플레이·맵 리소스 준비 실패 ({error}). 학습 패널은 계속 시작합니다.", flush=True)
    try:
        server = PanelServer(("0.0.0.0", PORT), Handler)
    except OSError as error:
        print(f"학습 패널 시작 실패: {error}", flush=True)
        return
    if "--no-browser" not in sys.argv:
        process_lifetime.open_url(address)
    if (PORT == DEFAULT_PORT or "--start-services" in sys.argv) and "--no-services" not in sys.argv:
        # Local enrolment is now the normal panel workflow. Also allow existing loopback workers in this process.
        os.environ["KART_TRAIN_HERE"] = "1"
        AUTOPILOT_WATCHING = True
        threading.Thread(target=autopilot().run_forever, daemon=True).start()
        SERVICE_STARTUP.update(state="starting", text="작업 허브를 시작하고 로컬 학습 PC에 연결하는 중…")
        SERVICE_LOCK.acquire()
        def startup():
            try:
                start_services()
            finally:
                SERVICE_LOCK.release()
        threading.Thread(target=startup, daemon=True).start()
    lan_ip = lan_address()
    lan_line = f"\nLAN 원격 접속 (모바일/태블릿): http://{lan_ip}:{PORT}/" if lan_ip and lan_ip != "127.0.0.1" else ""
    print(f"학습 패널이 열렸습니다: {address}{lan_line}\n" + (
        "이 창을 닫으면 백그라운드 서비스, 학습 프로세스 및 관련 Node.js / Python 프로세스도 함께 종료됩니다." if os.name == "nt" else
        # macOS / Linux: the hub and worker run in their own sessions and outlive this window.
        "이 창을 닫아도 패널 웹만 닫히며 진행 중인 학습은 백그라운드에서 계속됩니다. start를 다시 실행하면 패널로 돌아올 수 있습니다.\n"
        "완전히 종료하려면 패널에서 학습을 중지하거나 '서비스 진단'에서 '백그라운드 서비스 중지'를 누르세요."), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()