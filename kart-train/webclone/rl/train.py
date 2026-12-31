"""PPO trainer for the headless KartSim race environment (webclone/bench/env-server.ts).

Train:   python -u train.py --map village_R01 --name r01 --hours 2
Resume:  python -u train.py --map village_R01 --name r01 --hours 2 --resume
Resume (last checkpoint, explicit): python -u train.py --map village_R01 --name r01 --hours 2 --resume --resume-last
Race:    python -u train.py --map village_R01 --name r01 --race            (times runs/r01/best.pt)
Stop:    create an empty file runs/<name>/STOP; the trainer saves and exits after the current round.

The map only needs to exist in the local resource mirror and pass the loader checks
(see webclone/bench/env-tracks.ts); no human driving data is used.
"""
import argparse
import copy
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

import flying_pet
import kart_build
import critic_viz
import model_store
import race_options
import shortcut_start
import virtual_walls
import warp_backend
from action_space import HEADS, checkpoint_heads, encode_actions, policy_weights, observation_weights
from pro_model import POPART_RESET_MODES, popart_diagnostics, resolve_popart_reset

HERE = Path(__file__).resolve().parent
# A packed copy (farm/pack) keeps the bundled env server, tracks and kart parameters next to this file
# and needs no game client sources.
PACKED = (HERE / "env-server.mjs").exists()
BENCH = HERE.parent / "bench"
CLIENT = HERE if PACKED else HERE.parent / "KartSim-src" / "client"
SOURCES = ["action-space.ts", "finish-context.ts", "kart-profile.ts", "kart-build.ts", "flying-pet.ts", "kartenv.ts", "kartrl.ts", "foundation-sensors.ts", "route-shortcuts.ts",
           "stationary-roads.ts", "rail-config.ts", "exceed-reward.ts", "ray-grid.ts", "reverse-guard.ts",
           "ksv.ts", "ksv-info.ts",
           "ksv-graft.ts", "ksv-reference.ts", "ksv-merge.ts", "env-server.ts", "export-warp-assets.ts",
           "rho-extract.ts", "track-info.ts",
           "obstacle-scene.ts",
           "virtual-walls.mjs"]
TICK_S = 0.016
EVAL_WALL_SECONDS = 30
OUTCOMES = ["running", "finished", "fell", "stuck", "noProgress", "truncated"]
RULES = 5
SIM_MAGIC = b"KSIM"
SIM_HELLO = b"KSIMHELO"


def system_cpu_times():
    """Windows machine-wide idle/total CPU counters across all logical processors."""
    if os.name != "nt":
        return None
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return idle.value, kernel.value + user.value


def run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def ensure_kart_profiles():
    """Export every usable kart from the game's resource owners; cache by source and resource revision."""
    digest = hashlib.sha256()
    files = [BENCH / "kart-profiles.ts", HERE.parent / "site" / "__p3553" / "resources",
             HERE.parent / "site" / "__p3553" / "archive-index"]
    for folder in ("resources", "physics", "codecs", "generated"):
        files += sorted(path for path in (CLIENT / "src" / folder).rglob("*")
                        if path.suffix in (".ts", ".js", ".json", ".csv") and ".test." not in path.name)
    for path in files:
        digest.update(str(path.relative_to(HERE.parent)).encode())
        digest.update(path.read_bytes())
    wanted = digest.hexdigest()
    output, stamp = CLIENT / "kart-profiles.json", CLIENT / "kart-profiles.sha256"
    if output.is_file() and stamp.is_file() and stamp.read_text("utf-8") == wanted:
        data = json.loads(output.read_text("utf-8"))
        if data.get("sourceDigest") != wanted:
            data["sourceDigest"] = wanted
            output.write_text(json.dumps(data, separators=(",", ":")), "utf-8")
        return
    print("게임 리소스에서 모든 카트의 실제 설정을 불러오는 중입니다(최초 1~2분 소요)…", flush=True)
    shutil.copyfile(BENCH / "kart-profiles.ts", CLIENT / "kart-profiles.ts")
    run(["node", "esbuild-bench.mjs", "kart-profiles.ts", "kart-profiles.mjs"], CLIENT)
    print(run(["node", "kart-profiles.mjs"], CLIENT).strip(), flush=True)
    data = json.loads(output.read_text("utf-8"))
    data["sourceDigest"] = wanted
    output.write_text(json.dumps(data, separators=(",", ":")), "utf-8")
    stamp.write_text(wanted, "utf-8")


def kart_profile_digest(kart):
    data = json.loads((CLIENT / "kart-profiles.json").read_text("utf-8"))
    if data.get("version") != 1:
        raise ValueError("차량 리소스 설정 버전이 올바르지 않습니다. 학습 환경을 다시 패키징해 주세요.")
    profile = data["profiles"].get(str(kart))
    if not profile:
        raise ValueError(f"카트 {kart}의 실제 차량 설정이 완전하지 않습니다: {data['errors'].get(str(kart), '해당 카트 없음')}")
    # CSV/spec/parser changes may leave the BodyParam unchanged while changing the resolved physics.
    return hashlib.sha256(json.dumps({"profile": profile, "sources": data.get("sourceDigest")}, sort_keys=True).encode()).hexdigest()


def resume_configuration_error(previous, current):
    """Never carry a best time/optimizer state into a different kart, kart build or resource configuration."""
    # A checkpoint from before a field existed was made with that field's default.
    fields = {"map": None, "kart": 0, "kart_build": "", "flying_pet": 0, "rules": None, "profile_digest": None, "critic_loss": "mse"}
    if any(previous.get(key, default) != current.get(key, default) for key, default in fields.items()):
        return "카트, 튜닝, 플라잉 펫, 트랙 또는 차량 리소스 설정이 변경되어 기존 기록으로 이어서 학습할 수 없습니다. --init과 새 작업 이름으로 계속 학습해 주세요."
    return None


BASE_REPEAT = 2


def repeat_defaults(repeat):
    """Defaults tuned at 32 ms decisions (repeat 2), rescaled so they cover the same game time at `repeat`."""
    scale = repeat / BASE_REPEAT
    return {"gamma": 0.997 ** scale, "lam": 0.95 ** scale,
            "episode_steps": max(1, round(1000 / scale)), "rollout": max(1, round(256 / scale))}


def apply_repeat_defaults(args):
    """Fill every time-based option the command line left out from the decision rhythm."""
    for key, value in repeat_defaults(args.repeat).items():
        if getattr(args, key) is None:
            setattr(args, key, value)


def eval_wall_seconds(repeat):
    """Wall-clock budget of one timed race: a race takes one policy step per decision, so faster rhythms need longer."""
    return float(os.environ.get("KART_EVAL_SECONDS", EVAL_WALL_SECONDS)) * max(1.0, BASE_REPEAT / repeat)


def materially_regressed(outcome, seconds, best, tolerance):
    """Ignore small timing noise; treat unfinished evaluations as regressions once a best exists."""
    return outcome != "finished" or seconds > best + max(2.0, best * tolerance)


def record_farthest(state, progress, save):
    """Keep the checkpoint from the evaluation that drove furthest, not merely the newest one."""
    if progress <= state.get("farthest_m", 0.0):
        return False
    state["farthest_m"] = progress
    save()
    return True


def write_json_best_effort(path: Path, payload: dict, attempts: int = 8) -> bool:
    """Publish a small status file without letting a Windows sharing race stop training.

    The farm panel reads load-status.json while the trainer replaces it.  Windows
    refuses the replace when the reader has the target open without delete
    sharing, so retry briefly and treat the update as best effort.
    """
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temporary.write_text(json.dumps(payload), encoding="utf-8")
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


DEFAULT_PROGRESS_INTERVAL_MS = 1000
MIN_PROGRESS_INTERVAL_MS = 100
MAX_PROGRESS_INTERVAL_MS = 60000
PANEL_SETTINGS_FILE = Path(os.environ["KART_PANEL_SETTINGS"]) if os.environ.get("KART_PANEL_SETTINGS") else (HERE.parent / "local" / "panel-settings.json")


def _clamp_progress_interval_ms(value, default: int = DEFAULT_PROGRESS_INTERVAL_MS) -> int:
    try:
        ms = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(MIN_PROGRESS_INTERVAL_MS, min(MAX_PROGRESS_INTERVAL_MS, ms))


def read_progress_interval_ms(settings_path: Path = PANEL_SETTINGS_FILE) -> int:
    try:
        data = json.loads(settings_path.read_text("utf-8"))
        if isinstance(data, dict) and "progressIntervalMs" in data:
            return _clamp_progress_interval_ms(data["progressIntervalMs"])
    except (OSError, ValueError, TypeError):
        pass
    return DEFAULT_PROGRESS_INTERVAL_MS


class LiveProgressReporter:
    """Throttled atomic publisher for live-progress.json consumed by the training panel."""

    def __init__(self, out_dir: Path, settings_path: Path = PANEL_SETTINGS_FILE):
        self.path = out_dir / "live-progress.json"
        self.settings_path = settings_path
        self._last_write = 0.0
        self._last_phase = None
        self._last_settings_check = 0.0
        self._settings_mtime = None
        self._interval_ms = read_progress_interval_ms(settings_path)

    def interval_ms(self, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        if now - self._last_settings_check >= 1.0:
            self._last_settings_check = now
            try:
                mtime = self.settings_path.stat().st_mtime_ns
            except OSError:
                mtime = None
            if mtime != self._settings_mtime:
                self._settings_mtime = mtime
                self._interval_ms = read_progress_interval_ms(self.settings_path)
        return self._interval_ms

    def update(
        self,
        *,
        phase: str,
        phase_label: str,
        batch_size: int,
        minibatch: int,
        envs: int,
        rollout_steps: int,
        epochs: int,
        round_num: int,
        done_ops: int,
        total_ops: int,
        unit: str = "step",
        force: bool = False,
    ) -> bool:
        now = time.monotonic()
        interval_s = self.interval_ms(now) / 1000.0
        phase_changed = phase != self._last_phase
        if not force and not phase_changed and (now - self._last_write) < interval_s:
            return False
        total = max(0, int(total_ops))
        done = max(0, min(total, int(done_ops))) if total > 0 else max(0, int(done_ops))
        pct = round((done / total) * 100.0, 1) if total > 0 else 0.0
        payload = {
            "phase": phase,
            "phaseLabel": phase_label,
            "batchSize": int(batch_size),
            "minibatch": int(minibatch),
            "envs": int(envs),
            "rolloutSteps": int(rollout_steps),
            "epochs": int(epochs),
            "round": int(round_num),
            "progressPct": pct,
            "doneOps": done,
            "totalOps": total,
            "unit": unit,
            "updatedAt": round(time.time(), 3),
        }
        wrote = write_json_best_effort(self.path, payload)
        if wrote or force or phase_changed:
            self._last_write = now
            self._last_phase = phase
        return wrote


def prepare(map_id):
    """Copy the env sources next to the game client, bundle them, and unpack the track if needed.

    Returns the track file and what the game's own track table says about the map (<map>-track.json: name, laps).
    """
    base_id = virtual_walls.base_track(map_id)
    track, about = f"{base_id}-track.1s", CLIENT / f"{base_id}-track.json"
    if PACKED:
        if not (CLIENT / track).exists() or not about.exists():
            raise SystemExit(f"this packed copy has no track {base_id}; pack it again with that map")
        return track, json.loads(about.read_text("utf-8"))
    ensure_kart_profiles()
    try:
        kart_build.ensure_catalog(CLIENT, BENCH)  # what each kart's garage allows, for the panel and the check below
    except (OSError, RuntimeError) as error:
        print(f"WARNING {error}", flush=True)
    for name in SOURCES:
        src, dst = BENCH / name, CLIENT / name
        if not dst.exists() or src.read_bytes() != dst.read_bytes():
            shutil.copyfile(src, dst)
    race_format = HERE.parent / "race" / "race-format.mjs"
    if not (CLIENT / "race-format.mjs").exists() or (CLIENT / "race-format.mjs").read_bytes() != race_format.read_bytes():
        shutil.copyfile(race_format, CLIENT / "race-format.mjs")
    # bench/fidelity.py and live/live.py copy some of these sources here too, so "this call copied nothing" does not
    # mean the bundles are current: each is redone whenever it is older than one of the sources.
    newest = max([(CLIENT / name).stat().st_mtime for name in SOURCES] + [(CLIENT / "race-format.mjs").stat().st_mtime])
    for entry in ("env-server", "export-warp-assets", "rho-extract", "ksv-info", "ksv-graft", "ksv-merge", "track-info"):
        out = CLIENT / f"{entry}.mjs"
        if not out.exists() or out.stat().st_mtime < newest:
            run(["node", "esbuild-bench.mjs", f"{entry}.ts", f"{entry}.mjs"], CLIENT)
    if not about.exists():
        # Exit code 1: the harness cannot drive this map as it is, and the RESULT line names what is in the way.
        check = subprocess.run(["node", "track-info.mjs", base_id, about.name], cwd=CLIENT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print(check.stdout.strip(), flush=True)
        if check.returncode != 0:
            about.unlink(missing_ok=True)
            raise SystemExit(f"{base_id} cannot be trained on as it is")
    if not (CLIENT / track).exists():
        print(run(["node", "rho-extract.mjs", base_id, "track.1s", track], CLIENT).strip(), flush=True)
    return track, json.loads(about.read_text("utf-8"))


class Worker:
    def __init__(self, track, n, seed, mode, repeat, max_steps, official, laps, gauge_reward=0.0, flying=False, wall_penalty=0.4,
                 start_section=-1, kart=0, local_wall_penalty=0.0, local_section_start=-1, local_section_end=-1, env=None,
                 equal_branch_progress=False, wall_speed_penalty=0.0, steer_choices=3, finish_aware=False, finish_drift_guard=True,
                 mini_boost_reward=0.0, low_speed_exceed_reward=0.0, reverse_start=False, shortcut_reward=0.0,
                 shortcut_penalty=0.0, shortcut_practice=0.0, shortcut_walls=False,
                 race=race_options.DEFAULT, ksv_reference="", ksv_time_reward=0.0, ksv_route_reward=0.0,
                 virtual_wall_file="", link_obs=False, link_tail=False, remote=None):
        # kart=0 is the practice kart (original path); a positive itemId selects an ordinary kart from the CSV catalog.
        # Position 14 of the argv is read by env-server.ts as kartArg; 0/absent keeps byte-for-byte old behaviour.
        argv = [track, "practiceV1-param.xml", str(n), str(seed), mode,
                str(repeat), str(max_steps), str(official), str(laps), str(gauge_reward), str(int(flying)), str(wall_penalty),
                str(start_section), str(kart), str(local_wall_penalty), str(local_section_start), str(local_section_end),
                str(int(equal_branch_progress)), str(wall_speed_penalty), str(int(finish_aware)), str(int(finish_drift_guard)),
                str(mini_boost_reward), str(low_speed_exceed_reward), str(int(reverse_start)), str(shortcut_reward),
                str(shortcut_penalty), str(shortcut_practice), str(int(shortcut_walls)),
                str(race_options.booster(race[0])), str(race_options.speed(*race)), str(race[1]),
                ksv_reference, str(ksv_time_reward), str(ksv_route_reward)]
        # The kart's garage build and flying pet travel with the race; stock + no pet adds nothing to the argv.
        build = race_options.build_of(race)
        pet = race_options.pet_of(race)
        if virtual_wall_file or build or pet:
            # Packs keep the wall JSON next to train.py, which is also the env
            # server's cwd; a relative path survives --sim-for.  The development
            # checkout runs env-server in the client folder, so it needs the
            # absolute path instead.
            argv.append((Path(virtual_wall_file).name if PACKED else str(virtual_wall_file)) if virtual_wall_file else "")
        if build or pet:
            argv.append(build)
        if pet:
            argv.append(str(pet))
        if link_obs:
            argv.append("--link-obs")
        use_link_tail = remote is None and (bool(link_tail) or bool(env and env.get("KART_LINK_TAIL") == "1"))
        if remote is None and link_tail and (env is None or env.get("KART_LINK_TAIL") != "1"):
            env = dict(os.environ if env is None else env)
            env["KART_LINK_TAIL"] = "1"
        self.tail_cols = 7 if use_link_tail else 6
        # A remote env process is the same env-server, started by `--sim-for` on another computer and reached over TCP.
        self.sock = remote
        if remote is None:
            configured = os.environ.get("KART_ENV_SERVER")
            command = (["node", "env-server.mjs"] if not configured else
                       [part.strip('"') for part in shlex.split(configured, posix=False)])
            self.proc = subprocess.Popen([*command, *argv],
                                         cwd=CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.proc = None
            payload = json.dumps(argv).encode()
            remote.sendall(SIM_MAGIC + struct.pack("<i", len(payload)) + payload)
        header = self.read_bytes(20)
        if len(header) != 20 or header[:4] != b"KRL1":
            self.close()
            raise SystemExit(f"env server did not start (track {track}); run it by hand with mode 'bench' to see why")
        self.n, self.obs_dim, self.n_actions, self.lap_length = struct.unpack("<iiif", header[4:])
        if self.obs_dim not in (82, 96, 137, 9464):
            self.close()
            raise SystemExit("env server observation version differs from this task; refresh the training package")
        if self.n_actions < steer_choices * 24:
            self.close()
            raise SystemExit(f"env server supports {self.n_actions} actions, but this policy needs {steer_choices * 24}; refresh the training package")

    def send(self, payload):
        if self.sock is not None:
            self.sock.sendall(payload)
            return
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def read_bytes(self, size):
        if self.sock is None:
            return self.proc.stdout.read(size)
        data = bytearray(size)
        view, got = memoryview(data), 0
        while got < size:
            count = self.sock.recv_into(view[got:])
            if not count:
                break
            got += count
        return bytes(data[:got]) if got < size else data

    def read(self, count):
        data = self.read_bytes(4 * count)
        if len(data) != 4 * count:
            raise SystemExit("env server exited unexpectedly")
        return np.frombuffer(data, dtype=np.float32)

    def close(self):
        try:
            self.send(b"Q")
        except OSError:
            pass
        if self.sock is not None:
            self.sock.close()
        else:
            self.proc.wait(timeout=10)


def accept_remote(port, count, wait_seconds, stop_file):
    """Connections from `--sim-for` helpers, one per remote env process."""
    server = socket.create_server(("0.0.0.0", port))
    server.settimeout(1)
    print(f"waiting for {count} remote env processes on port {port}", flush=True)
    connections, deadline = [], time.monotonic() + wait_seconds
    try:
        while len(connections) < count:
            if stop_file.exists():
                raise SystemExit("stopped while waiting for remote env processes")
            if time.monotonic() >= deadline:
                raise SystemExit(f"only {len(connections)} of {count} remote env processes connected within {wait_seconds} s; "
                                 f"start the helper job and check that this computer accepts TCP port {port}")
            try:
                connection, address = server.accept()
            except TimeoutError:
                continue
            # Anything that is not a helper (a port check, a scanner) must not take a remote env slot.
            try:
                connection.settimeout(5)
                if recv_exact(connection, len(SIM_HELLO)) != SIM_HELLO:
                    raise ConnectionError("wrong greeting")
            except (OSError, ConnectionError):
                print(f"ignored a connection from {address[0]} that is not an env helper", flush=True)
                connection.close()
                continue
            connection.settimeout(None)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connections.append(connection)
        print(f"remote env processes connected from {sorted({c.getpeername()[0] for c in connections})}", flush=True)
        return connections
    finally:
        server.close()


def recv_exact(connection, size):
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise ConnectionError("learner closed the connection")
        data += chunk
    return bytes(data)


def serve_sims(address, count, hours, stop_file):
    """Helper side of a two-computer run: open `count` env processes for the learner at `address` (host:port)."""
    host, port = address.rsplit(":", 1)
    # One Node event loop copies the bytes; Python relay threads contend for the GIL and slowed every decision.
    subprocess.run(["node", str(HERE / "sim-relay.mjs"), host, port, str(count), str(hours), str(CLIENT), str(stop_file)],
                   check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class VecEnv:
    def __init__(self, workers):
        self.workers = workers
        self.n = workers[0].n
        self.obs_dim = workers[0].obs_dim
        self.total = self.n * len(workers)
        self.lap_length = workers[0].lap_length

    def reset(self):
        for w in self.workers:
            w.send(b"R")
        return np.concatenate([w.read(self.n * self.obs_dim).reshape(self.n, self.obs_dim) for w in self.workers])

    def step(self, actions):
        self.send_actions(actions)
        return self.receive()

    def send_actions(self, actions, start=0, stop=None):
        """Start one decision on workers[start:stop]; `actions` covers only those workers' races."""
        n = self.n
        for offset, w in enumerate(self.workers[start:stop]):
            w.send(b"S" + actions[offset * n:(offset + 1) * n].tobytes())

    def receive(self, start=0, stop=None):
        n, d = self.n, self.obs_dim
        nxt, final, tail = [], [], []
        for w in self.workers[start:stop]:
            tc = int(getattr(w, "tail_cols", 6))
            data = w.read(n * (2 * d + tc))
            nxt.append(data[:n * d].reshape(n, d))
            final.append(data[n * d:2 * n * d].reshape(n, d))
            tail.append(data[2 * n * d:].reshape(n, tc))
        return np.concatenate(nxt), np.concatenate(final), np.concatenate(tail)

    def close(self):
        for w in self.workers:
            w.close()


def pipeline_groups(workers, groups):
    """Split env processes into contiguous groups that take turns: one simulates while the next gets its actions."""
    groups = max(1, min(groups, workers))
    bounds = [round(i * workers / groups) for i in range(groups + 1)]
    return list(zip(bounds, bounds[1:]))


class Background:
    """Run one call on a thread; join() returns its result or re-raises its error."""

    def __init__(self, function, *args):
        self.result = self.error = None
        self.thread = threading.Thread(target=self.run, args=(function, args), daemon=True)
        self.thread.start()

    def run(self, function, args):
        try:
            self.result = function(*args)
        except BaseException as error:
            self.error = error

    def join(self):
        self.thread.join()
        if self.error is not None:
            raise self.error
        return self.result


def average(values):
    return float(np.mean(values)) if values else 0.0


def to_cpu(value):
    """A copy of a state dict (or anything nested in one) with every tensor on the CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return type(value)((key, to_cpu(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(item) for item in value)
    return value


def choose_device(requested, racing=False, environ=None):
    """The device the network is updated on. `auto` is CUDA, else the Apple GPU (training only), else the CPU.

    KART_TRAIN_DEVICE=cpu|cuda|mps replaces `auto`, e.g. to keep the trainings the panel starts on the CPU.
    """
    environ = os.environ if environ is None else environ
    if requested == "auto" and environ.get("KART_TRAIN_DEVICE") in ("cpu", "cuda", "mps"):
        requested = environ["KART_TRAIN_DEVICE"]
    mps = getattr(torch.backends, "mps", None)
    mps_available = bool(mps and mps.is_available())
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is not available")
    if requested == "mps" and not mps_available:
        raise SystemExit("--device mps requested, but the Apple GPU (MPS) is not available")
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    # A timed race alone is only acting, which the CPU does faster than the Apple GPU.
    if requested == "mps" or (requested == "auto" and mps_available and not racing):
        return torch.device("mps")
    return torch.device("cpu")


def mlp(inp, hidden, out, out_gain):
    layers, last = [], inp
    for _ in range(2):
        linear = nn.Linear(last, hidden)
        nn.init.orthogonal_(linear.weight, 2 ** 0.5)
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        last = hidden
    head = nn.Linear(last, out)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


CRITIC_LOSS_MODES = ("mse", "hl_gauss", "hl_gauss_popart")
DEFAULT_CRITIC_POPART_BETA = 0.005


def is_hl_gauss_loss(mode):
    return str(mode or "") in ("hl_gauss", "hl_gauss_popart")


def is_popart_hl_gauss_loss(mode):
    return str(mode or "") == "hl_gauss_popart"


def default_hl_gauss_support(critic_loss):
    return (-5.0, 5.0) if is_popart_hl_gauss_loss(critic_loss) else (-10.0, 10.0)


def hl_gauss_probs(targets, edges, sigma):
    """Project scalar targets onto categorical bin probabilities via Gaussian CDF (HL-Gauss)."""
    y = targets.float().clamp(edges[0], edges[-1]).unsqueeze(-1)
    denom = math.sqrt(2.0) * float(sigma)
    cdf = 0.5 * (1.0 + torch.special.erf((edges - y) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def infer_checkpoint_critic_config(checkpoint, weights):
    """Read critic_loss and HL-Gauss support parameters from a saved checkpoint or its weight shapes."""
    saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    critic_loss = str(saved_args.get("critic_loss") or "mse")
    def_vmin, def_vmax = default_hl_gauss_support(critic_loss)
    critic_bins = int(saved_args.get("critic_bins") or 51)
    raw_vmin = saved_args.get("critic_vmin")
    raw_vmax = saved_args.get("critic_vmax")
    critic_vmin = float(def_vmin if raw_vmin is None else raw_vmin)
    critic_vmax = float(def_vmax if raw_vmax is None else raw_vmax)
    critic_sigma_ratio = float(saved_args.get("critic_sigma_ratio", 0.75))
    if isinstance(weights, dict):
        has_popart = "critic_popart_mean" in weights or critic_loss == "hl_gauss_popart"
        if "critic_edges" in weights and weights["critic_edges"].ndim == 1 and weights["critic_edges"].numel() >= 3:
            edges = weights["critic_edges"]
            critic_loss = "hl_gauss_popart" if has_popart else "hl_gauss"
            critic_bins = int(edges.numel() - 1)
            critic_vmin = float(edges[0].item())
            critic_vmax = float(edges[-1].item())
        elif "critic_centers" in weights and weights["critic_centers"].ndim == 1 and weights["critic_centers"].numel() >= 2:
            critic_loss = "hl_gauss_popart" if has_popart else "hl_gauss"
            critic_bins = int(weights["critic_centers"].numel())
    return {
        "critic_loss": critic_loss if critic_loss in CRITIC_LOSS_MODES else "mse",
        "critic_bins": critic_bins,
        "critic_vmin": critic_vmin,
        "critic_vmax": critic_vmax,
        "critic_sigma_ratio": critic_sigma_ratio,
    }


_POPART_BUF_KEYS = (
    "critic_popart_mean",
    "critic_popart_nu",
    "critic_popart_std",
    "critic_popart_updates",
    "critic_popart_initialized",
)


def _migrate_popart_weights(weights, target):
    """Upgrade legacy v1 PopArt buffers (initialized) to v2 (nu, updates) in-memory."""
    if (
        isinstance(weights, dict)
        and "critic_popart_mean" in target
        and "critic_popart_nu" in target
        and "critic_popart_updates" in target
        and "critic_popart_mean" in weights
        and "critic_popart_std" in weights
        and "critic_popart_nu" not in weights
    ):
        migrated = dict(weights)
        mu = migrated["critic_popart_mean"].detach().to(torch.float64)
        sd = migrated["critic_popart_std"].detach().to(torch.float64).clamp_min(1e-2)
        migrated["critic_popart_nu"] = (mu * mu + sd * sd).to(target["critic_popart_nu"].dtype)
        init_t = migrated.pop("critic_popart_initialized", None)
        if "critic_popart_updates" not in migrated:
            upd_val = 1.0 if (init_t is not None and float(init_t.detach().float().item()) > 0.5) else 0.0
            migrated["critic_popart_updates"] = torch.tensor(upd_val, dtype=target["critic_popart_updates"].dtype)
        return migrated
    return weights


def load_policy_weights(policy, weights, allow_critic_mismatch=False, popart_reset="keep"):
    """Load policy weights; when allow_critic_mismatch=True, re-init critic head if critic_loss, support, or PopArt reset requests it."""
    target = policy.state_dict()
    weights = _migrate_popart_weights(weights, target)
    if not allow_critic_mismatch:
        policy.load_state_dict(weights)
        return False
    reset_mode = str(popart_reset or "keep").strip() or "keep"
    effective_reset = reset_mode if (reset_mode in ("stats", "full") and "critic_popart_mean" in target) else "keep"
    popart_changed = ("critic_popart_mean" in weights) != ("critic_popart_mean" in target)
    support_changed = popart_changed or (
        is_hl_gauss_loss(getattr(policy, "critic_loss", "mse"))
        and "critic_edges" in weights
        and "critic_edges" in target
        and tuple(weights["critic_edges"].shape) == tuple(target["critic_edges"].shape)
        and not torch.allclose(weights["critic_edges"].float().cpu(), target["critic_edges"].float().cpu(), atol=1e-4)
    )
    mismatched = [
        k for k, v in weights.items()
        if k not in target or tuple(v.shape) != tuple(target[k].shape)
    ]
    missing = [k for k in target if k not in weights]
    if not mismatched and not missing and not support_changed and effective_reset == "keep":
        policy.load_state_dict(weights)
        return False
    non_critic_bad = [
        k for k in (mismatched + missing)
        if not (k.startswith("critic.") or k in ("critic_edges", "critic_centers") or k in _POPART_BUF_KEYS)
    ]
    if non_critic_bad:
        policy.load_state_dict(weights)
        return False
    drop_keys = set()
    if support_changed:
        drop_keys.update({"critic_edges", "critic_centers", *_POPART_BUF_KEYS})
        # Drop the final linear head of self.critic so it re-initializes cleanly for the new vmin/vmax bins.
        critic_head_idx = len(policy.critic) - 1
        drop_keys.update({f"critic.{critic_head_idx}.weight", f"critic.{critic_head_idx}.bias"})
    elif effective_reset in ("stats", "full"):
        drop_keys.update(_POPART_BUF_KEYS)
        if effective_reset == "full":
            critic_head_idx = len(policy.critic) - 1
            drop_keys.update({f"critic.{critic_head_idx}.weight", f"critic.{critic_head_idx}.bias"})
    filtered = {
        k: v for k, v in weights.items()
        if k not in drop_keys and k in target and tuple(v.shape) == tuple(target[k].shape)
    }
    policy.load_state_dict(filtered, strict=False)
    return bool(mismatched or missing or support_changed or effective_reset == "full")


class Policy(nn.Module):
    def __init__(self, obs_dim, hidden=256, heads=None, reverse_start=False,
                 critic_loss="mse", critic_bins=51, critic_vmin=None, critic_vmax=None, critic_sigma_ratio=0.75):
        super().__init__()
        if critic_loss not in CRITIC_LOSS_MODES:
            raise ValueError(f"unsupported critic_loss: {critic_loss}")
        self.heads = list(HEADS if heads is None else heads)
        self.critic_loss = critic_loss
        self.actor = mlp(obs_dim, hidden, sum(self.heads), 0.01)
        if is_hl_gauss_loss(self.critic_loss):
            bins = max(2, int(critic_bins))
            def_vmin, def_vmax = default_hl_gauss_support(self.critic_loss)
            vmin = float(def_vmin if critic_vmin is None else critic_vmin)
            vmax = float(def_vmax if critic_vmax is None else critic_vmax)
            if vmax <= vmin:
                raise ValueError(f"critic_vmax ({vmax}) must exceed critic_vmin ({vmin})")
            self.critic_bins = bins
            self.critic = mlp(obs_dim, hidden, bins, 0.01)
            edges = torch.linspace(vmin, vmax, bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("critic_edges", edges)
            self.register_buffer("critic_centers", centers)
            self.critic_sigma = max(1e-6, float(critic_sigma_ratio) * (vmax - vmin) / bins)
            if is_popart_hl_gauss_loss(self.critic_loss):
                self.register_buffer("critic_popart_mean", torch.tensor(0.0))
                self.register_buffer("critic_popart_nu", torch.tensor(1.0))
                self.register_buffer("critic_popart_std", torch.tensor(1.0))
                self.register_buffer("critic_popart_updates", torch.tensor(0.0))
                self._last_popart_clip_rate = None
        else:
            self.critic_bins = 1
            self.critic = mlp(obs_dim, hidden, 1, 1.0)
            self.critic_sigma = 0.0
        # Start out mostly holding forward, rarely drifting or boosting: a kart that never moves learns nothing.
        with torch.no_grad():
            steer_bias = [0, 0, 0] + ([-4.6] if self.heads[0] == 4 else [])
            # New reverse-specialist runs must discover the kart's unusually fast
            # backward drive before PPO collapses onto the usual forward action.
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0, 1.5, -0.5]
            self.actor[-1].bias.copy_(torch.tensor(steer_bias + accel_bias + [0.75, -0.75, 0.5, -0.5, 0.75, -0.75]))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

    def update_norm(self, obs):
        mean, var, count = obs.mean(0), obs.var(0), obs.shape[0]
        delta, total = mean - self.obs_mean, self.obs_count + count
        self.obs_var.copy_((self.obs_var * self.obs_count + var * count + delta ** 2 * self.obs_count * count / total) / total)
        self.obs_mean.add_(delta * count / total)
        self.obs_count.copy_(total)

    def norm(self, obs):
        return ((obs - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8, 8)

    def update_critic_popart(self, targets, beta=DEFAULT_CRITIC_POPART_BETA, min_std=1e-2):
        if not is_popart_hl_gauss_loss(self.critic_loss):
            return None
        with torch.no_grad():
            t = targets.detach().to(torch.float64).reshape(-1)
            valid = torch.isfinite(t)
            cnt = valid.sum().to(torch.float64).clamp_min(1.0)
            safe_t = torch.where(valid, t, torch.zeros_like(t))
            batch_mean = safe_t.sum() / cnt
            batch_nu = torch.where(valid, safe_t * safe_t, torch.zeros_like(t)).sum() / cnt
            has_valid = valid.any()

            b = float(max(1e-5, min(1.0, beta)))
            min_sd = float(min_std)
            min_var = min_sd * min_sd
            n_cur = self.critic_popart_updates.to(torch.float64).clamp_min(0.0)
            beta_eff = torch.clamp(1.0 / (n_cur + 1.0), min=b, max=1.0)

            prev_mean = self.critic_popart_mean.to(torch.float64)
            prev_nu = self.critic_popart_nu.to(torch.float64)
            next_mean = (1.0 - beta_eff) * prev_mean + beta_eff * batch_mean
            next_nu = (1.0 - beta_eff) * prev_nu + beta_eff * batch_nu
            next_std = (next_nu - next_mean * next_mean).clamp_min(min_var).sqrt().clamp_min(min_sd)

            mean_out = torch.where(has_valid, next_mean, prev_mean)
            nu_out = torch.where(has_valid, next_nu, prev_nu)
            std_out = torch.where(has_valid, next_std, self.critic_popart_std.to(torch.float64).clamp_min(min_sd))

            self.critic_popart_mean.copy_(mean_out.to(self.critic_popart_mean.dtype))
            self.critic_popart_nu.copy_(nu_out.to(self.critic_popart_nu.dtype))
            self.critic_popart_std.copy_(std_out.to(self.critic_popart_std.dtype))
            self.critic_popart_updates.copy_(torch.where(has_valid, (n_cur + 1.0).to(self.critic_popart_updates.dtype), self.critic_popart_updates))

            lo = self.critic_edges[0].to(torch.float64)
            hi = self.critic_edges[-1].to(torch.float64)
            z = (safe_t - mean_out) / std_out.clamp_min(min_sd)
            clipped = valid & ((z < lo) | (z > hi))
            clip_rate = clipped.sum().to(torch.float32) / cnt.to(torch.float32)
            clip_rate = torch.where(has_valid, clip_rate, torch.zeros_like(clip_rate))
            self._last_popart_clip_rate = clip_rate
            return clip_rate

    def critic_value_from_logits(self, logits):
        if is_hl_gauss_loss(self.critic_loss):
            val = (logits.float().softmax(-1) * self.critic_centers).sum(-1)
            if is_popart_hl_gauss_loss(self.critic_loss):
                return self.critic_popart_mean + self.critic_popart_std * val
            return val
        return logits.squeeze(-1).float()

    def critic_loss_from_logits(self, logits, targets):
        if is_hl_gauss_loss(self.critic_loss):
            t = targets.float()
            if is_popart_hl_gauss_loss(self.critic_loss):
                t = (t - self.critic_popart_mean) / self.critic_popart_std.clamp_min(1e-2)
            target_probs = hl_gauss_probs(t, self.critic_edges, self.critic_sigma)
            log_probs = logits.float().log_softmax(-1)
            return -(target_probs * log_probs).sum(-1).mean()
        return 0.5 * (logits.squeeze(-1).float() - targets.float()).pow(2).mean()

    def dists(self, x):
        # Argument validation forces a GPU sync per head on every call; the logits come straight from the network.
        return [torch.distributions.Categorical(logits=part, validate_args=False)
                for part in self.actor(x).split(self.heads, dim=-1)]

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        x = self.norm(obs)
        # Same distribution as Categorical(...).sample(), without per-head distribution objects:
        # Gumbel-max sampling over log-softmax logits. Acting runs once per decision, so its overhead matters.
        actions, logp = [], 0
        for part in self.actor(x).split(self.heads, dim=-1):
            log_probs = part.float().log_softmax(-1)
            if deterministic:
                choice = part.argmax(-1)
            else:
                choice = (log_probs - torch.empty_like(log_probs).exponential_().log()).argmax(-1)
            actions.append(choice)
            logp = logp + log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        return torch.stack(actions, -1), logp, self.critic_value_from_logits(self.critic(x))

    @torch.no_grad()
    def value(self, obs):
        return self.critic_value_from_logits(self.critic(self.norm(obs)))

    def log_prob(self, obs, action):
        """Actor-only log-prob (skips critic & entropy; used by ZeroSyncPpoLearner post-step KL)."""
        x = self.norm(obs)
        logp = 0
        for i, part in enumerate(self.actor(x).split(self.heads, dim=-1)):
            lp = part.float().log_softmax(-1)
            logp = logp + lp.gather(-1, action[:, i].unsqueeze(-1)).squeeze(-1)
        return logp

    def evaluate_with_critic_logits(self, obs, action):
        x = self.norm(obs)
        logp = 0
        entropy = 0
        for i, part in enumerate(self.actor(x).split(self.heads, dim=-1)):
            lp = part.float().log_softmax(-1)
            logp = logp + lp.gather(-1, action[:, i].unsqueeze(-1)).squeeze(-1)
            entropy = entropy - (lp.exp() * lp).sum(-1)
        return logp, entropy, self.critic(x)

    def evaluate(self, obs, action):
        logp, entropy, critic_out = self.evaluate_with_critic_logits(obs, action)
        return logp, entropy, self.critic_value_from_logits(critic_out)


def encode(action):
    return encode_actions(action.cpu().numpy())


# Positions in the observation (kartrl.ts observe()): what the kart is doing, for the race summary.
OBS_DRIFTING, OBS_WALL, OBS_MINI_BOOST, OBS_BOOSTER, OBS_EXCEEDING = 7, 15, 16, 17, 21


def race(policy, env, device, deterministic, repeat, stop_file=None, trace_steps=None, include_obs=False):
    """Interrupt the eval subprocess even if Python is blocked reading its pipe."""
    done = threading.Event()
    interrupted = []

    def watch():
        eval_seconds = eval_wall_seconds(repeat)
        deadline = time.monotonic() + eval_seconds
        while not done.wait(0.25):
            reason = ("stop requested" if stop_file is not None and stop_file.exists()
                      else f"evaluation wall-clock timeout (limit={eval_seconds:g} s)" if time.monotonic() >= deadline else None)
            if reason is None:
                continue
            interrupted.append(reason)
            for worker in env.workers:
                try:
                    worker.proc.kill()
                except ProcessLookupError:
                    pass
            return

    watchdog = threading.Thread(target=watch, daemon=True)
    watchdog.start()
    try:
        result = drive_race(policy, env, device, deterministic, repeat, trace_steps=trace_steps, include_obs=include_obs)
    except (SystemExit, OSError):
        if not interrupted:
            raise
        result = None
    finally:
        done.set()
        watchdog.join()
    if interrupted:
        raise InterruptedError(interrupted[0])
    return result


def drive_race(policy, env, device, deterministic, repeat, trace_steps=None, include_obs=False):
    """One full race from the official start. Returns (outcome, seconds, progress m, what the driver did)."""
    obs = env.reset()
    counts = {"boosters": 0, "mini_boosts": 0, "exceeds": 0}
    was = {"boosters": 0.0, "mini_boosts": 0.0, "exceeds": 0.0}
    collisions, touching = 0, False
    drifting = steps = 0
    previous = obs[0].copy()
    last_charge = last_use = final_500_at = None
    while True:
        obs_t = torch.from_numpy(obs).to(device)
        critic_step = critic_viz.extract_critic_step(policy, obs_t, include_obs=include_obs) if trace_steps is not None else None
        action, _, _ = policy.act(obs_t, deterministic)
        obs, final, tail = env.step(encode(action))
        # VecEnv resets finished karts before returning obs. The terminal decision's
        # contact flag survives only in final; count it before returning the result.
        result_obs = final if tail[0, 1] != 0 else obs
        contact = bool(result_obs[0, OBS_WALL] > 0.5)
        collisions += contact and not touching
        touching = contact
        current = result_obs[0]
        steps += 1
        drifting += current[OBS_DRIFTING] > 0.5
        for key, index in (("boosters", OBS_BOOSTER), ("mini_boosts", OBS_MINI_BOOST), ("exceeds", OBS_EXCEEDING)):
            counts[key] += current[index] > 0.5 and was[key] <= 0.5
            was[key] = current[index]
        elapsed = float(tail[0, 4]) * repeat * TICK_S
        if tail[0, 2] == 1:
            elapsed = float(tail[0, 5]) / 1000
        # Use the pre-action position for events within this decision (resolution repeat*16 ms).
        remaining = float(previous[81]) * 1000 if len(previous) == 82 else None
        if remaining is not None and remaining <= 500 and final_500_at is None:
            final_500_at = (steps - 1) * repeat * TICK_S
        if current[11] > previous[11] + 1e-5 or current[12] > previous[12] + 0.25:
            last_charge = remaining
        if current[12] < previous[12] - 0.25 or (current[OBS_BOOSTER] > 0.5 and previous[OBS_BOOSTER] <= 0.5):
            last_use = remaining
        if trace_steps is not None and critic_step is not None:
            critic_step["reward"] = float(tail[0, 0])
            critic_step["progress_m"] = float(tail[0, 3])
            critic_step["time_ms"] = float(elapsed * 1000.0)
            critic_step["speed_kmh"] = max(0.0, float(current[0]) * 60.0 * 3.6)
            critic_step["wall"] = int(contact)
            trace_steps.append(critic_step)
        previous = current.copy()
        if tail[0, 1] != 0:
            outcome = OUTCOMES[int(tail[0, 2])]
            seconds = tail[0, 5] / 1000 if outcome == "finished" else tail[0, 4] * repeat * TICK_S
            did = (f"boosters={counts['boosters']} mini_boosts={counts['mini_boosts']} exceeds={counts['exceeds']} "
                   f"drifting={drifting / max(steps, 1):.0%} collisions={collisions} "
                   f"end_nitro={round(float(current[12]) * 2)} end_gauge={float(current[11]):.3f}")
            if len(current) == 82:
                def metric(value):
                    return "na" if value is None else f"{value:.3f}"
                did += (f" last_charge_remaining_m={metric(last_charge)} last_use_remaining_m={metric(last_use)}"
                        f" final_500_s={metric(elapsed - final_500_at if outcome == 'finished' and final_500_at is not None else None)}")
            return outcome, float(seconds), float(tail[0, 3]), did


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="village_R01", help="track id in the resource mirror, e.g. village_R01")
    ap.add_argument("--name", default=None, help="run name (default: the map id)")
    ap.add_argument("--laps", type=int, default=0, help="laps of a race (default: what the game's track table says for the map)")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--rules", type=int, default=RULES,
                    help="environment rules version (must match this training package)")
    ap.add_argument("--workers", type=int, default=6, help="env processes (one CPU core each)")
    ap.add_argument("--auto-load", action="store_true",
                    help="accept worker load profiles between rounds without restarting the learner")
    ap.add_argument("--envs", type=int, default=32, help="races per env process")
    ap.add_argument("--pipeline", type=int, default=2,
                    help="env process groups stepped in turn, so simulation overlaps choosing actions (1 = old lock-step)")
    ap.add_argument("--async-update", action=argparse.BooleanOptionalAction, default=False,
                    help="update the network on a thread while a CPU copy drives the next round (one update of policy lag)")
    ap.add_argument("--remote-workers", type=int, default=0,
                    help="extra env processes run by another computer (`--sim-for` there); each has --envs races")
    ap.add_argument("--remote-port", type=int, default=8793, help="TCP port this learner opens for --remote-workers")
    ap.add_argument("--remote-wait", type=int, default=900, help="seconds to wait for every remote env process to connect")
    ap.add_argument("--sim-for", default="",
                    help="host:port of a learner started with --remote-workers: only run env processes for it, no training")
    ap.add_argument("--sim-workers", type=int, default=0, help="with --sim-for: env processes to open (the learner's --remote-workers)")
    ap.add_argument("--rollout", type=int, default=None,
                    help="decisions per env per round (default 256 at --repeat 2, scaled to the same game time)")
    ap.add_argument("--repeat", type=int, default=2, help="physics ticks (16 ms) per decision")
    ap.add_argument("--episode-steps", type=int, default=None,
                    help="longest practice episode in decisions (default 1000 at --repeat 2, scaled to the same game time)")
    ap.add_argument("--official", type=float, default=0.25, help="share of training episodes from the real start")
    ap.add_argument("--finish-aware", action=argparse.BooleanOptionalAction, default=True,
                    help="observe final lap and distance to finish; new runs default on, resume/race retain checkpoint inputs")
    ap.add_argument("--finish-drift-guard", action=argparse.BooleanOptionalAction, default=False,
                    help="disable drift near the finish on the final lap")
    ap.add_argument("--gauge-reward", type=float, default=0.0,
                    help="metres of progress credited for filling the drift gauge once (0 = off)")
    ap.add_argument("--mini-boost-reward", type=float, default=0.0,
                    help="metres of progress credited when a mini-boost starts (0 = off)")
    ap.add_argument("--low-speed-exceed-reward", type=float, default=0.0,
                    help="metres of progress per km/h gained above 8 km/h in the 0.4 s after a successful exceed start (gain capped at 80 km/h); at most once per second (0 = off)")
    ap.add_argument("--link-reward", type=float, default=0.0,
                    help="metres of progress credited for link-drift transitions on unified backbones (0 = off)")
    ap.add_argument("--link-reward-anneal", action="store_true",
                    help="linearly anneal --link-reward down to 0 over the run (unified backbones)")
    ap.add_argument("--link-min-kmh", type=float, default=180.0,
                    help="minimum speed in km/h required for link-drift reward (default: 180.0, unified backbones)")
    ap.add_argument("--flying-start", action="store_true",
                    help="practice starts begin mid-race: moving, with some gauge and boosters in stock")
    ap.add_argument("--wall-penalty", type=float, default=0.4,
                    help="metres of progress taken off for every decision that touches a wall")
    ap.add_argument("--start-section", type=int, default=-1,
                    help="pin practice starts to this track section (-1 = random, the default). Timed races still use the official start")
    ap.add_argument("--kart", type=int, default=0,
                    help="kart itemId to train with (0 = practice kart V1, the default). Ordinary karts use the bundled CSV physics")
    ap.add_argument("--mode", choices=race_options.MODES, default=race_options.DEFAULT_MODE,
                    help="race mode: 个人 (default) or 组队")
    ap.add_argument("--speed-version", choices=tuple(race_options.SPEEDS), default=race_options.DEFAULT_VERSION,
                    help="speed table version (default: 国服)")
    ap.add_argument("--speed-tier", default=race_options.DEFAULT_TIER,
                    help="speed tier for --speed-version (default: 标准)")
    ap.add_argument("--kart-build", default="",
                    help="the kart's garage build (튜닝) as a kart_build.py code, e.g. e1080h1080w1080b1080c132393 "
                         "(default: the stock kart). It changes the kart's physics like the game's garage does")
    ap.add_argument("--flying-pet", type=int, default=0,
                    help="flying pet itemId (category 52; 0 = no flying pet). Applies real flying-pet physics")
    ap.add_argument("--train-mode", choices=("single", "base", "lora"), default="single",
                    help="training mode: single (default), base (multi-target pretraining), or lora (adapter fine-tuning)")
    ap.add_argument("--arch", default="",
                    help="policy backbone architecture ID (default: mlp_82 for single; e.g. mlp_82_wide, pro_137, pro_137_xl)")
    ap.add_argument("--cohort-spec", default="",
                    help="JSON cohort specification file for base/multi-target LoRA training")
    ap.add_argument("--max-active-slots", type=int, default=4,
                    help="max simultaneous active cohort slots in base/multi-target training")
    ap.add_argument("--rotate-every", type=int, default=5,
                    help="rounds between cohort slot rotations when cohort entries exceed active slots")
    ap.add_argument("--eval-targets", type=int, default=4,
                    help="validation targets sampled per eval round in multi-target base training")
    ap.add_argument("--base-model", default="",
                    help="Base Model name or checkpoint path for --train-mode lora")
    ap.add_argument("--lora-rank", type=int, default=16, help="LoRA adapter rank r")
    ap.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA scaling alpha")
    ap.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout rate")
    ap.add_argument("--lora-scope", default="actor_only", help="LoRA target scope: actor_only | actor_and_heads | all")
    ap.add_argument("--lora-lr", type=float, default=5e-4, help="learning rate for LoRA adapter parameters")
    ap.add_argument("--lora-update-norm", action="store_true", help="also update running obs_mean/obs_var during LoRA")
    ap.add_argument("--max-rounds", type=int, default=0, help="stop cleanly after this many PPO rounds (0 = unlimited)")
    ap.add_argument("--models-dir", default="", help="override canonical models/ root directory for direct CLI runs")
    ap.add_argument("--trajectory", default="", help="with --race: save per-tick fingering JSON to this path")
    ap.add_argument("--borrow-kart", type=int,
                    help="RECORD ONLY: itemId of the kart whose network weights this run started from (0 = practice kart). "
                         "Does not affect physics or reward; best time always starts fresh and is earned by this kart")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=None,
                    help="discount per decision (default 0.997 at --repeat 2, scaled to the same horizon in seconds)")
    ap.add_argument("--lam", type=float, default=None,
                    help="GAE lambda per decision (default 0.95 at --repeat 2, scaled to the same horizon in seconds)")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--critic-loss", choices=CRITIC_LOSS_MODES, default="mse",
                    help="critic value loss: mse, hl_gauss, or hl_gauss_popart (PopArt-coupled adaptive HL-Gauss)")
    ap.add_argument("--critic-bins", type=int, default=51,
                    help="number of categorical bins for HL-Gauss critic (default: 51)")
    ap.add_argument("--critic-vmin", type=float, default=None,
                    help="minimum support bound (default: -5.0 for hl_gauss_popart, -10.0 for hl_gauss)")
    ap.add_argument("--critic-vmax", type=float, default=None,
                    help="maximum support bound (default: 5.0 for hl_gauss_popart, 10.0 for hl_gauss)")
    ap.add_argument("--critic-sigma-ratio", type=float, default=0.75,
                    help="Gaussian smoothing ratio (sigma / bin_width) for HL-Gauss critic (default: 0.75)")
    ap.add_argument("--critic-popart-beta", type=float, default=DEFAULT_CRITIC_POPART_BETA,
                    help="EMA rate for hl_gauss_popart return mean/std adaptation (default: 0.005)")
    ap.add_argument("--critic-popart-reset", choices=POPART_RESET_MODES, default="auto",
                    help="PopArt handling on --init continuation: auto, stats, full, or keep (default: auto)")
    ap.add_argument("--vf-coef", type=float, default=0.5,
                    help="value loss weight in PPO total loss (default: 0.5)")
    ap.add_argument("--split-grad-clip", action="store_true",
                    help="clip actor and critic gradient norms separately at 0.5 instead of combined norm")
    ap.add_argument("--min-repress-ticks", type=int, default=None,
                    help="minimum ticks between releasing and re-pressing a key on pro_137/foundation backbones (0 = unlimited like mlp_82)")
    ap.add_argument("--reverse-start", action="store_true",
                    help="new run: practice starts face backward, with reverse-biased initialization and warmup")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--eval-every", type=int, default=20, help="rounds between timed races")
    ap.add_argument("--max-kl", type=float, default=0.03,
                    help="stop PPO minibatch updates for the round when approximate KL exceeds this value; 0 disables")
    ap.add_argument("--rollback-patience", type=int, default=3,
                    help="consecutive materially worse evaluations before restoring best.pt; 0 disables")
    ap.add_argument("--rollback-regression", type=float, default=0.03,
                    help="relative slowdown from best time that counts as a regression (minimum 2 seconds)")
    ap.add_argument("--explore", action="store_true",
                    help="exploration preset: allow larger policy changes, disable automatic rollback, and raise entropy")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-last", action="store_true",
                    help="with --resume, explicitly continue last.pt instead of the safer best.pt")
    ap.add_argument("--steer-choices", type=int, choices=(3, 4), default=None,
                    help="steering choices: 4 allows left+right (default for new runs and --init); --resume/--race keep the saved model's heads")
    ap.add_argument("--init", default="",
                    help="start from the network in this file (another run's best.pt or last.pt); counters start at zero")
    ap.add_argument("--race", action="store_true", help="only time a saved model: this run's best, or the file given with --init")
    ap.add_argument("--races", type=int, default=3, help="with --race: how many races, the first deterministic and the rest sampled")
    ap.add_argument("--ksv", default="",
                    help="with --race: save the first race as a ghost file the web client can import (ghost menu, import .ksv)")
    ap.add_argument("--ksv-look", default="",
                    help="a ghost file of the game whose kart and character the saved ghost wears (default: result_r01.ksv)")
    ap.add_argument("--ksv-name", default="AI", help="driver name shown on the saved ghost")
    ap.add_argument("--critic-trace", default="",
                    help="optional JSON path to save per-step official eval critic/HL-Gauss trace and HTML heatmap")
    ap.add_argument("--critic-include-obs", action="store_true",
                    help="with --critic-trace: include per-step obs vector in saved critic trace JSON")
    ap.add_argument("--evolution", action=argparse.BooleanOptionalAction, default=True,
                    help="keep a KSV of every timed evaluation that beats this run's best (default: on)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="PyTorch CPU threads (0 = automatic; useful for throughput benchmarks)")
    ap.add_argument("--inference-threads", type=int, default=0,
                    help="CPU threads for choosing actions (0 = same as --torch-threads)")
    ap.add_argument("--benchmark-copies", type=int, default=0, choices=(0, 1, 2, 4),
                    help="diagnostic: measure this many independent trainings together")
    ap.add_argument("--local-wall-penalty", type=float, default=0.0)
    ap.add_argument("--local-section-start", type=int, default=-1)
    ap.add_argument("--local-section-end", type=int, default=-1)
    ap.add_argument("--wall-speed-penalty", type=float, default=0.0,
                    help="metres of progress taken off for every km/h of speed lost in a decision that touches a wall "
                         "(0 = off). Unlike --wall-penalty it charges a hit by how hard it is: a head-on hit at 260 km/h "
                         "touches the wall for one decision only")
    ap.add_argument("--shortcut-reward", type=float, default=0.0,
                    help="metres of progress credited once when a native fork takes its shortest remaining branch "
                         "(0 = off)")
    ap.add_argument("--shortcut-penalty", type=float, default=0.0,
                    help="metres of progress charged once when a native fork takes another branch "
                         "(0 = off)")
    ap.add_argument("--shortcut-practice", type=float, default=0.0,
                    help="share of practice resets that start on a shortcut fork or its precursor (0 = off)")
    ap.add_argument("--shortcut-walls", action="store_true",
                    help="training-only: put invisible collision walls on the non-shortcut branch")
    ap.add_argument("--shortcut-start", default="",
                    help="targeted shortcut-start JSON config (basename in shortcut-starts/ or path; Warp GPU only)")
    ap.add_argument("--shortcut-start-prob", type=float, default=0.0,
                    help="probability of practice resets using --shortcut-start (0..1; eval unaffected)")
    ap.add_argument("--equal-branch-progress", action="store_true",
                    help="experimental for village_I02 only: score parallel paths equally at their merge")
    ap.add_argument("--ksv-reference", default="",
                    help="compact reference JSON made from a real KSV of this map")
    ap.add_argument("--ksv-time-reward", type=float, default=0.0,
                    help="extra metres per metre gained against the KSV at the same race time (0 = off)")
    ap.add_argument("--ksv-route-reward", type=float, default=0.0,
                    help="extra metres per metre driven near the KSV line (0 = off)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                    help="compute device (default: CUDA when available, else the Apple GPU for the network update, else CPU)")
    ap.add_argument("--env-backend", choices=("auto", "warp", "node"), default="auto",
                    help="training physics backend: auto (GPU Warp when CUDA+warp available), warp, or node")
    ap.add_argument("--eval-backend", choices=("node", "warp"), default="node",
                    help="timed evaluation backend (default: authoritative node env-server.mjs)")
    ap.add_argument("--graph-steps", type=int, default=32,
                    help="decisions per CUDA Graph chunk when using --env-backend warp (0 = eager GPU stream)")
    ap.add_argument("--bf16", action="store_true",
                    help="enable BF16 autocast for Policy MLP on CUDA (loss/KL/Adam remain FP32)")
    ap.add_argument("--fast-lidar", action="store_true",
                    help="skip strict CSR fallback on off-road lidar ray misses when --warp-parity fast")
    ap.add_argument("--fast-physics-rays", action="store_true",
                    help="use LBVH wp.mesh_query_ray (physics_ray_mode=0) instead of strict CSR raycasts when --warp-parity fast")
    ap.add_argument("--warp-parity", choices=("fast", "strict"), default="fast",
                    help="Warp sensors: fast (LBVH floor probes) or strict (grid). Both use grid-based wheel contact.")
    args = ap.parse_args()
    try:
        race_setting = race_options.normalize(args.mode, args.speed_version, args.speed_tier, args.kart_build, args.flying_pet)
    except ValueError as error:
        ap.error(str(error))
    args.kart_build = race_options.build_of(race_setting)  # the canonical code is what checkpoints compare
    args.flying_pet = race_options.pet_of(race_setting)
    if args.kart_build and args.kart == 0:
        ap.error("연습 카트는 튜닝할 수 없습니다. --kart로 카트를 선택해 주세요.")

    if not (0.0 <= float(args.shortcut_start_prob) <= 1.0):
        ap.error(f"--shortcut-start-prob must be within [0, 1] (got {args.shortcut_start_prob})")

    # Delegate Base / LoRA / non-default-backbone runs to the unified multi-backbone trainer.
    _delegate_unified = args.train_mode in ("base", "lora") or (args.arch and args.arch != "mlp_82")
    if not _delegate_unified and args.race and args.init and Path(args.init).is_file():
        try:
            _probe_ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
            if isinstance(_probe_ckpt, dict) and (_probe_ckpt.get("arch", "mlp_82") != "mlp_82" or _probe_ckpt.get("pro_version")):
                _delegate_unified = True
            elif isinstance(_probe_ckpt, dict):
                import model_registry as _mr
                if _mr.infer_arch(_probe_ckpt) != "mlp_82":
                    _delegate_unified = True
        except Exception:
            pass
    if _delegate_unified:
        apply_repeat_defaults(args)
        import train_unified
        train_unified.main(args)
        return

    # Preserve the distinction between the default and an explicitly selected
    # option so resume/race can inherit the checkpoint's observation layout.
    if args.finish_aware and "--finish-aware" not in sys.argv and "--no-finish-aware" not in sys.argv:
        args.finish_aware = None

    if args.link_reward < 0.0:
        ap.error(f"--link-reward must be >= 0.0 (got {args.link_reward})")
    if args.link_min_kmh < 0.0:
        ap.error(f"--link-min-kmh must be >= 0.0 (got {args.link_min_kmh})")
    if args.link_reward > 0.0 or args.link_reward_anneal:
        ap.error("--link-reward / --link-reward-anneal requires the unified backend (e.g. --arch resmlp_96_link or --train-mode base/lora)")

    if args.resume_last and not args.resume:
        ap.error("--resume-last requires --resume")
    if args.repeat < 1:
        ap.error("--repeat must be at least 1")
    if args.pipeline < 1:
        ap.error("--pipeline must be at least 1")
    if args.auto_load and (args.remote_workers or args.sim_for or args.race or args.benchmark_copies):
        ap.error("--auto-load requires a local training task")
    if args.auto_load and args.workers * args.envs != 192:
        ap.error("--auto-load requires 192 environments")
    apply_repeat_defaults(args)
    if args.max_kl < 0 or args.rollback_patience < 0 or args.rollback_regression < 0:
        ap.error("training protection thresholds must be non-negative")

    if args.explore:
        args.max_kl = max(args.max_kl, 0.1)
        args.rollback_patience = 0
        args.entropy = max(args.entropy, 0.03)

    if args.rules != RULES:
        ap.error(f"this package uses rules {RULES}; start a new job with --rules {RULES} and --init to reuse old weights")

    if args.benchmark_copies:
        from farm_benchmark import benchmark
        benchmark(args, HERE)
        return

    if args.inference_threads < 0:
        ap.error("--inference-threads must be zero or positive")

    if args.equal_branch_progress and virtual_walls.base_track(args.map) != "village_I02":
        ap.error("--equal-branch-progress is currently supported only for village_I02")

    if args.ksv_time_reward < 0 or args.ksv_route_reward < 0:
        ap.error("KSV reward weights must be zero or positive")
    if not args.ksv_reference and (args.ksv_time_reward > 0 or args.ksv_route_reward > 0):
        ap.error("--ksv-time-reward / --ksv-route-reward need --ksv-reference")
    if args.ksv_reference:
        reference_path = Path(args.ksv_reference)
        if not reference_path.is_absolute():
            # The panel passes a 12-hex reference id; the file it stored is
            # either named after the id or prefixed with "ksv-ref-".
            added = HERE.parent / "farm"
            candidates = [CLIENT / reference_path, added / "pack" / reference_path,
                          added / "pack" / f"ksv-ref-{reference_path.name}.json",
                          added / "state" / "ksv-references" / f"{reference_path.name}.json"]
            reference_path = next((path for path in candidates if path.is_file()), None)
            if reference_path is None:
                ap.error("cannot find KSV reference, looked for: " +
                         ", ".join(str(path) for path in candidates))
        try:
            reference = json.loads(reference_path.read_text("utf-8"))
        except (OSError, ValueError) as error:
            ap.error(f"cannot read KSV reference {reference_path}: {error}")
        if (not isinstance(reference, dict)
                or str(reference.get("track", "")).lower() != virtual_walls.base_track(args.map).lower()):
            ap.error(f"KSV reference must be for {virtual_walls.base_track(args.map)}")
        # A packed worker runs beside the reference file; a direct local run
        # needs its absolute path because env-server starts in the client dir.
        if not PACKED:
            args.ksv_reference = str(reference_path.resolve())

    name = args.name or args.map
    if PACKED:
        weight_dir = HERE / "runs" / name
        out = weight_dir
    else:
        weight_dir = model_store.resolve_model_dir(name, vars(args), models_dir=args.models_dir or None, create=not args.race)
        out = model_store.output_dir(name, vars(args), models_dir=args.models_dir or None, create=not args.race)
    if args.sim_for:
        if args.sim_workers < 1:
            ap.error("--sim-for needs --sim-workers (the learner's --remote-workers)")
        out.mkdir(parents=True, exist_ok=True)
        prepare(args.map)
        serve_sims(args.sim_for, args.sim_workers, args.hours, out / "STOP")
        return
    if args.resume and args.init and not args.race:
        ap.error("use either --resume or --init, not both")
    # A stopped run's last update can be materially worse than its best timed race.
    # Resume from the best policy by default; using last.pt remains available as an explicit escape hatch.
    resume_checkpoint = (weight_dir / "last.pt" if args.resume_last or not (weight_dir / "best.pt").exists()
                        else weight_dir / "best.pt")
    checkpoint_path = (Path(args.init) if args.init else weight_dir / "best.pt") if args.race else (
        resume_checkpoint if args.resume and resume_checkpoint.exists() else Path(args.init) if args.init else None)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path else None
    saved_heads = checkpoint_heads(checkpoint) if checkpoint is not None else None
    saved_obs_dim = len(checkpoint["policy"]["obs_mean"]) if checkpoint is not None else None
    saved_finish = saved_obs_dim == 82
    if checkpoint is not None:
        if saved_obs_dim != 82:
            ap.error("checkpoint uses a retired observation layout; start a new 82-input run")
    if args.resume and checkpoint is not None and int(checkpoint.get("args", {}).get("repeat", BASE_REPEAT)) != args.repeat:
        ap.error("--resume must keep the checkpoint's --repeat; use --init and a new --name to change the decision rhythm")
    if args.resume and checkpoint is not None \
            and race_options.from_args(["--mode", checkpoint.get("args", {}).get("mode", race_options.DEFAULT_MODE),
                                        "--speed-version", checkpoint.get("args", {}).get(
                                            "speed_version", race_options.DEFAULT_VERSION),
                                        "--speed-tier", checkpoint.get("args", {}).get(
                                            "speed_tier", race_options.DEFAULT_TIER),
                                        "--kart-build", checkpoint.get("args", {}).get("kart_build", "")]) != race_setting:
        ap.error("--resume must keep the checkpoint's mode, speed and kart build; use --init and a new --name to change them")
    if checkpoint is not None and (args.resume or args.race):
        if args.resume and args.finish_aware is not None and args.finish_aware != saved_finish:
            ap.error("--resume must retain checkpoint observations; use --init and a new --name")
        args.finish_aware = True
    elif args.finish_aware is None:
        args.finish_aware = True
    args.steer_choices = args.steer_choices or (saved_heads[0] if saved_heads and (args.resume or args.race) else HEADS[0])
    heads = [args.steer_choices, *HEADS[1:]]
    if saved_heads and (args.resume or args.race) and saved_heads != heads:
        ap.error("--resume/--race must keep the saved action heads; expand with --init and a new --name")
    if not args.race and not args.resume and any((weight_dir / file).exists() for file in ("last.pt", "best.pt")):
        ap.error("this run already has a checkpoint; use --resume to keep it, or a new --name to start/expand a run")
    try:
        weights = policy_weights(checkpoint, heads, expand=not (args.resume or args.race)) if checkpoint is not None else None
    except ValueError as error:
        ap.error(str(error))
    if args.resume and (out / "config.json").is_file():
        previous = json.loads((out / "config.json").read_text())
        if previous.get("equal_branch_progress", False) != args.equal_branch_progress:
            ap.error("cannot change --equal-branch-progress on resume; use --init and a new --name")
    weight_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    track, about = prepare(args.map)
    if not PACKED:
        try:
            flying_pet.ensure_catalog(CLIENT, BENCH)
        except (OSError, RuntimeError):
            pass
    try:
        virtual_wall_file = virtual_walls.wall_file(args.map)
    except FileNotFoundError as error:
        ap.error(str(error))
    try:
        args.profile_digest = kart_profile_digest(args.kart)
        # A packed copy has no catalog: there the env server alone refuses a build the kart cannot have.
        if args.kart_build and kart_build.catalog(CLIENT):
            kart_build.check(args.kart_build, kart_build.kart_capability(CLIENT, args.kart), args.kart)
    except ValueError as error:
        ap.error(str(error))
    if args.resume and checkpoint is not None:
        error = resume_configuration_error(checkpoint.get("args", {}), vars(args))
        if error:
            ap.error(error)
    args.laps = args.laps or int(about["laps"])
    device = choose_device(args.device, racing=args.race)
    try:
        active_env_backend = warp_backend.resolve_env_backend(
            args.env_backend,
            device=device,
            racing=args.race,
            remote_workers=args.remote_workers,
            sim_for=args.sim_for,
            auto_load=args.auto_load,
            async_update=args.async_update,
        )
    except ValueError as error:
        ap.error(str(error))
    if active_env_backend == "warp":
        def _flag_given(flag):
            return any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:])
        if not _flag_given("--envs") and not _flag_given("--workers") and not os.environ.get("KART_FARM_WORKERS"):
            args.workers, args.envs = 1, 512
        elif _flag_given("--envs") and not _flag_given("--workers"):
            args.workers = 1
        try:
            effective_graph_steps = warp_backend.effective_graph_steps(
                args.rollout, args.graph_steps, explicit=_flag_given("--graph-steps")
            )
        except ValueError as error:
            ap.error(str(error))
    else:
        effective_graph_steps = 0
    if args.eval_backend == "warp" and (device.type != "cuda" or not warp_backend.warp_available()):
        ap.error("--eval-backend warp requires a CUDA device with warp-lang installed")
    # On the Apple GPU every call costs a fixed fraction of a millisecond whatever the batch: choosing
    # actions for a few dozen karts is about three times slower there than on the CPU, while the
    # 4096-sample update is faster. So the work is split: a CPU copy of the policy drives, the GPU copy learns.
    split = device.type == "mps"
    # The GPU does the maths when there is one; without it the learner needs the cores itself.
    # Several env-server processes already consume most CPU cores; more learner threads
    # only add contention. 5700X's CPU-only sweet spot was retested at 5 threads;
    # other CPU machines keep the conservative 4-thread ceiling.
    cpu_default = 4
    torch_threads = args.torch_threads or (2 if device.type in ("cuda", "mps") else max(2, min(cpu_default, (os.cpu_count() or 4) // 2)))
    inference_threads = args.inference_threads or torch_threads
    torch.set_num_threads(torch_threads)
    torch.manual_seed(args.seed)

    look = Path(args.ksv_look) if args.ksv_look else CLIENT / "result_r01.ksv"
    ghost = None
    if args.race and args.ksv:
        ghost = {**os.environ, "KART_KSV": str(Path(args.ksv).resolve()), "KART_KSV_LOOK": str(look.resolve()),
                 "KART_KSV_NAME": args.ksv_name, "KART_KSV_KART": str(args.kart)}
    if args.evolution and not args.race and not look.is_file():
        print(f"WARNING evolution recordings disabled: look file not found: {look}", flush=True)
        args.evolution = False
    def make_eval_env(record=None, record_name="AI", pose_path=None):
        record_env = dict(ghost) if ghost is not None else None
        if record is not None:
            record_env = {**(record_env or os.environ), "KART_KSV": str(Path(record).resolve()), "KART_KSV_LOOK": str(look.resolve()),
                          "KART_KSV_NAME": record_name, "KART_KSV_KART": str(args.kart)}
        if pose_path is not None:
            record_env = {**(record_env or os.environ), "KART_EVAL_POSE": str(Path(pose_path).resolve())}
        if args.eval_backend == "warp" and record is None and ghost is None and pose_path is None:
            WarpKartVecEnv, _, _ = warp_backend.load_warp_components()
            return WarpKartVecEnv(
                str(CLIENT / track), 1, seed=999, mode="eval",
                repeat=args.repeat, max_steps=int(300 / (args.repeat * TICK_S)),
                official_prob=1.0, laps=args.laps,
                local_wall_penalty=args.local_wall_penalty,
                local_section_start=args.local_section_start, local_section_end=args.local_section_end,
                kart=args.kart, kart_build=race_options.build_of(race_setting),
                flying_pet=race_options.pet_of(race_setting),
                equal_branch_progress=args.equal_branch_progress,
                finish_aware=args.finish_aware, finish_drift_guard=args.finish_drift_guard,
                shortcut_reward=args.shortcut_reward, shortcut_penalty=args.shortcut_penalty,
                shortcut_practice=args.shortcut_practice, shortcut_walls=False,
                race_booster=bool(race_options.booster(race_setting[0])),
                race_speed=int(race_options.speed(*race_setting)),
                race_version=str(race_setting[1]),
                virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "",
                parity=args.warp_parity, device=device,
            )
        return VecEnv([Worker(track, 1, 999, "eval", args.repeat, int(300 / (args.repeat * TICK_S)), 1, args.laps,
                              local_wall_penalty=args.local_wall_penalty,
                              local_section_start=args.local_section_start, local_section_end=args.local_section_end,
                              kart=args.kart, env=record_env,
                              equal_branch_progress=args.equal_branch_progress,
                              steer_choices=args.steer_choices, finish_aware=args.finish_aware,
                              finish_drift_guard=args.finish_drift_guard, shortcut_reward=args.shortcut_reward,
                              shortcut_penalty=args.shortcut_penalty, shortcut_practice=args.shortcut_practice,
                              shortcut_walls=args.shortcut_walls, race=race_setting,
                              virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "")])

    eval_env = make_eval_env()
    if args.race and weights is not None:
        ckpt_critic = infer_checkpoint_critic_config(checkpoint, weights)
        args.critic_loss = ckpt_critic["critic_loss"]
        args.critic_bins = ckpt_critic["critic_bins"]
        args.critic_vmin = ckpt_critic["critic_vmin"]
        args.critic_vmax = ckpt_critic["critic_vmax"]
        args.critic_sigma_ratio = ckpt_critic["critic_sigma_ratio"]
    _def_vmin, _def_vmax = default_hl_gauss_support(args.critic_loss)
    if args.critic_vmin is None:
        args.critic_vmin = _def_vmin
    if args.critic_vmax is None:
        args.critic_vmax = _def_vmax
    is_popart_hl = is_popart_hl_gauss_loss(args.critic_loss)
    policy = Policy(
        eval_env.obs_dim,
        heads=heads,
        reverse_start=args.reverse_start and checkpoint is None,
        critic_loss=args.critic_loss,
        critic_bins=args.critic_bins,
        critic_vmin=args.critic_vmin,
        critic_vmax=args.critic_vmax,
        critic_sigma_ratio=args.critic_sigma_ratio,
    ).to(device)
    if weights is not None:
        weights = observation_weights(weights, eval_env.obs_dim, expand=not args.resume)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    state = {"steps": 0, "rounds": 0, "best": None, "farthest_m": 0.0, "ret_var": 1.0, "ret_count": 1e-4}

    if args.race:
        if inference_threads != torch_threads:
            torch.set_num_threads(inference_threads)
        policy.load_state_dict(weights)
        if checkpoint is not None and isinstance(checkpoint.get("state"), dict):
            state.update({key: checkpoint["state"][key] for key in ("ret_var", "ret_count") if key in checkpoint["state"]})
        trace_out = Path(args.critic_trace) if args.critic_trace else (Path(args.ksv).with_name(Path(args.ksv).stem + "-critic-trace.json") if args.ksv else None)
        pose_tmp = None
        if trace_out is not None:
            pose_tmp = trace_out.with_suffix(".pose.tmp.json")
            pose_tmp.parent.mkdir(parents=True, exist_ok=True)
            pose_tmp.unlink(missing_ok=True)
            eval_env.close()
            eval_env = make_eval_env(pose_path=pose_tmp)
        include_obs = bool(getattr(args, "critic_include_obs", False))
        for race_idx, (label, det) in enumerate([("deterministic", True), *[("sampled", False)] * (args.races - 1)]):
            trace_steps = [] if (trace_out is not None and race_idx == 0) else None
            try:
                outcome, seconds, progress, did = race(policy, eval_env, device, det, args.repeat, trace_steps=trace_steps, include_obs=include_obs)
            except InterruptedError as error:
                print(f"RESULT map={args.map} laps={args.laps} {label}: outcome=truncated time=unknown progress=unknown {error}", flush=True)
                if pose_tmp is not None:
                    pose_tmp.unlink(missing_ok=True)
                eval_env.close()
                raise SystemExit(1)
            print(f"RESULT map={args.map} laps={args.laps} {label}: outcome={outcome} time={seconds:.2f} s progress={progress:.0f} m {did}", flush=True)
            if trace_steps is not None and trace_out is not None:
                try:
                    trace_meta = {"track": args.map, "kart": int(args.kart), "arch": "mlp_82", "outcome": outcome, "seconds": seconds, "progress_m": progress, **critic_viz.extract_policy_critic_meta(policy)}
                    j_path, h_path = critic_viz.save_critic_trace_and_report(trace_out, pose_tmp, trace_steps, trace_meta, gamma=args.gamma, ret_std=1.0 if is_popart_hl else math.sqrt(max(float(state.get("ret_var", 1.0)), 1e-8)), include_obs=include_obs)
                    print(f"RESULT critic_trace={j_path} critic_report={h_path}", flush=True)
                finally:
                    if pose_tmp is not None:
                        pose_tmp.unlink(missing_ok=True)
        eval_env.close()
        return

    if args.init:
        ckpt = checkpoint
        popart_reset = "keep"
        req_popart_reset = str(getattr(args, "critic_popart_reset", "auto") or "auto")
        if is_popart_hl_gauss_loss(args.critic_loss):
            popart_reset, popart_reasons = resolve_popart_reset(
                req_popart_reset, ckpt.get("args"), vars(args)
            )
            if popart_reset != "keep" or (req_popart_reset == "keep" and popart_reasons):
                if req_popart_reset == "auto":
                    reason_tag = f"auto: {', '.join(popart_reasons)}"
                elif popart_reasons:
                    reason_tag = f"manual ({req_popart_reset}), diff: {', '.join(popart_reasons)}"
                else:
                    reason_tag = "manual"
                print(f"PopArt reset (mode={popart_reset}, reason={reason_tag})", flush=True)
        critic_reinit = load_policy_weights(policy, weights, allow_critic_mismatch=True, popart_reset=popart_reset)
        # Keep the reward scale the network's value estimates were learned with.
        state.update({key: ckpt["state"][key] for key in ("ret_var", "ret_count")})
        print(f"started from {args.init}: {ckpt['state']['steps']} decisions, best race {ckpt['state']['best']} s", flush=True)
        if critic_reinit:
            print(f"critic head re-initialized for --critic-loss {args.critic_loss} (actor weights and obs norm preserved)", flush=True)
        if saved_heads != heads:
            print("expanded steering from 3 to 4 choices: original action IDs and deterministic choices preserved; left+right starts with low probability", flush=True)
    if args.resume and checkpoint is not None:
        ckpt = checkpoint
        policy.load_state_dict(weights)
        optim.load_state_dict(ckpt["optim"])
        state.update(ckpt["state"])
        print(f"resumed from {checkpoint_path.name} at {state['steps']} decisions, best={state['best']}", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))

    _orig_stdout, _orig_stderr, _tee_log = sys.stdout, sys.stderr, None
    if not PACKED:
        class _LogTee:
            def __init__(self, primary, handle):
                self._p, self._h = primary, handle
            def write(self, text):
                r = self._p.write(text)
                try:
                    self._h.write(text); self._h.flush()
                except OSError:
                    pass
                return r
            def flush(self):
                self._p.flush()
                try:
                    self._h.flush()
                except OSError:
                    pass
            def __getattr__(self, attr):
                return getattr(self._p, attr)
        _tee_log = (out / "log.txt").open("a", encoding="utf-8")
        sys.stdout = _LogTee(_orig_stdout, _tee_log)
        sys.stderr = _LogTee(_orig_stderr, _tee_log)

    def make_worker(i, remote=None):
        return Worker(track, args.envs, args.seed * 100 + i, "train", args.repeat, args.episode_steps, args.official, args.laps,
                      args.gauge_reward, args.flying_start, args.wall_penalty, args.start_section, kart=args.kart,
                      finish_aware=args.finish_aware,
                      finish_drift_guard=args.finish_drift_guard,
                      local_wall_penalty=args.local_wall_penalty, local_section_start=args.local_section_start,
                      local_section_end=args.local_section_end, equal_branch_progress=args.equal_branch_progress,
                      wall_speed_penalty=args.wall_speed_penalty, steer_choices=args.steer_choices,
                      mini_boost_reward=args.mini_boost_reward,
                      low_speed_exceed_reward=args.low_speed_exceed_reward,
                      reverse_start=args.reverse_start, shortcut_reward=args.shortcut_reward,
                      shortcut_penalty=args.shortcut_penalty, shortcut_practice=args.shortcut_practice,
                      shortcut_walls=args.shortcut_walls, race=race_setting,
                      ksv_reference=args.ksv_reference, ksv_time_reward=args.ksv_time_reward,
                      ksv_route_reward=args.ksv_route_reward,
                      virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "", remote=remote)

    use_warp = active_env_backend == "warp"
    shortcut_start_cfg = None
    shortcut_start_prob = 0.0
    if args.shortcut_start and float(args.shortcut_start_prob) > 0.0:
        if not use_warp:
            raise SystemExit("--shortcut-start requires Warp GPU backend")
        shortcut_start_cfg = shortcut_start.load_shortcut_start(args.shortcut_start, expected_track=args.map)
        shortcut_start_prob = float(args.shortcut_start_prob)
        print(shortcut_start.summary_line(shortcut_start_cfg, shortcut_start_prob), flush=True)
    if use_warp:
        WarpKartVecEnv, RolloutGraphRunner, ZeroSyncPpoLearner = warp_backend.load_warp_components()
        remote = []
        total_envs = args.workers * args.envs
        env = WarpKartVecEnv(
            str(CLIENT / track), total_envs, seed=args.seed * 100, mode="train",
            repeat=args.repeat, max_steps=args.episode_steps, official_prob=args.official, laps=args.laps,
            gauge_reward=args.gauge_reward, flying_start=args.flying_start, wall_penalty=args.wall_penalty,
            start_section=args.start_section, kart=args.kart, kart_build=race_options.build_of(race_setting),
            flying_pet=race_options.pet_of(race_setting),
            finish_aware=args.finish_aware, finish_drift_guard=args.finish_drift_guard,
            local_wall_penalty=args.local_wall_penalty, local_section_start=args.local_section_start,
            local_section_end=args.local_section_end, equal_branch_progress=args.equal_branch_progress,
            wall_speed_penalty=args.wall_speed_penalty, mini_boost_reward=args.mini_boost_reward,
            low_speed_exceed_reward=args.low_speed_exceed_reward, reverse_start=args.reverse_start,
            shortcut_reward=args.shortcut_reward, shortcut_penalty=args.shortcut_penalty,
            shortcut_practice=args.shortcut_practice, shortcut_walls=args.shortcut_walls,
            shortcut_start=shortcut_start_cfg, shortcut_start_prob=shortcut_start_prob,
            race_booster=bool(race_options.booster(race_setting[0])),
            race_speed=int(race_options.speed(*race_setting)),
            race_version=str(race_setting[1]),
            ksv_reference=args.ksv_reference, ksv_time_reward=args.ksv_time_reward,
            ksv_route_reward=args.ksv_route_reward,
            virtual_wall_file=str(virtual_wall_file) if virtual_wall_file else "",
            parity=args.warp_parity, fast_lidar=args.fast_lidar,
            physics_ray_mode=0 if args.fast_physics_rays else 1, device=device,
        )
        B, T, D = env.total, args.rollout, env.obs_dim
        groups, spans = [(0, 1)], [(0, B)]
        print(f"map={args.map} track={track} lapLength={env.lap_length:.0f} m envs={B} obsDim={D} device={device} "
              f"backend=warp graphSteps={effective_graph_steps} parity={args.warp_parity} bf16={int(bool(args.bf16 and device.type == 'cuda'))} fastLidar={int(bool(args.fast_lidar))} evalBackend={args.eval_backend} "
              f"decision={args.repeat * TICK_S * 1000:.0f} ms "
              f"race={race_options.label(*race_setting)} "
              f"actions={args.steer_choices * 24} heads={heads} criticLoss={args.critic_loss} vfCoef={args.vf_coef:g} splitClip={int(bool(args.split_grad_clip))} "
              f"threads={torch_threads} inferenceThreads={inference_threads}", flush=True)
    else:
        remote = accept_remote(args.remote_port, args.remote_workers, args.remote_wait, out / "STOP") if args.remote_workers else []
        env = VecEnv([make_worker(i) for i in range(args.workers)] +
                     [make_worker(args.workers + i, connection) for i, connection in enumerate(remote)])
        B, T, D = env.total, args.rollout, env.obs_dim
        groups = pipeline_groups(len(env.workers), args.pipeline)
        spans = [(lo * env.n, hi * env.n) for lo, hi in groups]
        print(f"map={args.map} track={track} lapLength={env.lap_length:.0f} m envs={B} obsDim={D} device={device} "
              f"backend=node evalBackend={args.eval_backend} "
              f"decision={args.repeat * TICK_S * 1000:.0f} ms "
              f"race={race_options.label(*race_setting)} "
              f"actions={args.steer_choices * 24} heads={heads} criticLoss={args.critic_loss} vfCoef={args.vf_coef:g} splitClip={int(bool(args.split_grad_clip))} "
              f"threads={torch_threads} inferenceThreads={inference_threads} pipeline={len(groups)} "
              f"remoteWorkers={len(remote)}", flush=True)

    def save(path):
        temporary = path.with_suffix(".tmp")
        policy_state, optim_state = policy.state_dict(), optim.state_dict()
        if split:  # keep checkpoints loadable on computers without an Apple GPU
            policy_state, optim_state = to_cpu(policy_state), to_cpu(optim_state)
        torch.save({"policy": policy_state, "optim": optim_state, "state": state, "args": vars(args), "heads": heads,
                    "arch": "mlp_82", "model_kind": "single"}, temporary)
        temporary.replace(path)
        if not PACKED:
            model_store.write_manifest(weight_dir, {
                "name": name, "kind": "single", "arch": "mlp_82", "map": args.map,
                "kart": args.kart, "build": args.kart_build, "pet": args.flying_pet,
                "bestSeconds": state.get("best"), "steps": state.get("steps"), "rounds": state.get("rounds"),
            })

    csv_path = out / "progress.csv"
    critic_history_path = out / "critic_history.jsonl"
    if not args.resume:
        try:
            critic_history_path.unlink(missing_ok=True)
        except OSError:
            pass
    run_source = "resume" if args.resume else ("init" if args.init else "fresh")
    init_name = Path(args.init).name if (not args.resume and args.init) else None
    new_csv = not csv_path.exists()
    csv_file = csv_path.open("a", newline="")
    log = csv.writer(csv_file)
    if new_csv:
        log.writerow(["round", "decisions", "hours", "fps", "episode_m_per_s", "episode_m", "fell", "stalled",
                      "entropy", "kl", "value_loss", "race_outcome", "race_s", "race_m", "best_s"])

    returns_acc = np.zeros(B, dtype=np.float64)
    live_progress = LiveProgressReporter(out)
    live_progress.update(
        phase="init", phase_label="환경 초기화", batch_size=T * B, minibatch=args.minibatch,
        envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"],
        done_ops=0, total_ops=1, unit="step", force=True,
    )
    # The random warm-up drive is acting too: with a split device it stays on the CPU.
    warm_device = torch.device("cpu") if split else device
    runner = ppo_learner = ev_upd_start = ev_upd_end = None
    if use_warp:
        obs_gpu = env.reset_gpu(force_mode=1)
        if state["steps"] == 0:
            warm = [obs_gpu.clone()]
            warm_accel = 2 if args.reverse_start else 1
            for _w in range(150):
                live_progress.update(phase="warmup", phase_label="초기 워밍업", batch_size=T * B, minibatch=args.minibatch, envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"], done_ops=_w + 1, total_ops=150, unit="step", force=(_w == 0 or _w == 149))
                action = torch.stack([torch.randint(0, h, (B,), device=device) for h in heads], -1)
                action[:, 1] = torch.where(torch.rand(B, device=device) < 0.8, warm_accel, action[:, 1])
                obs_gpu = env.step_gpu(action)[0]
                warm.append(obs_gpu.clone())
            policy.update_norm(torch.cat(warm, dim=0))
            env.reset_gpu(force_mode=1)
        torch.cuda.synchronize(device)
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        runner = RolloutGraphRunner(
            env, policy, T=T, gamma=args.gamma,
            graph_steps=effective_graph_steps,
            ret_var=1.0 if is_popart_hl else state["ret_var"], ret_count=state["ret_count"],
            use_bf16=use_bf16,
            disable_ret_norm=is_popart_hl,
        )
        ppo_learner = ZeroSyncPpoLearner(policy, optim, T=T, B=B, device=device, use_bf16=use_bf16)
        ev_upd_start = torch.cuda.Event(enable_timing=True)
        ev_upd_end = torch.cuda.Event(enable_timing=True)
        obs = env.obs_t
    else:
        obs = torch.from_numpy(env.reset()).to(warm_device)
        if state["steps"] == 0:
            # Standing starts alone make a useless normaliser (every speed is zero): drive a little first.
            warm = [obs]
            for _w in range(150):
                live_progress.update(phase="warmup", phase_label="초기 워밍업", batch_size=T * B, minibatch=args.minibatch, envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"], done_ops=_w + 1, total_ops=150, unit="step", force=(_w == 0 or _w == 149))
                action = torch.stack([torch.randint(0, h, (B,), device=warm_device) for h in heads], -1)
                warm_accel = 2 if args.reverse_start else 1
                action[:, 1] = torch.where(torch.rand(B, device=warm_device) < 0.8, warm_accel, action[:, 1])
                obs = torch.from_numpy(env.step(encode(action))[0]).to(warm_device)
                warm.append(obs)
            policy.update_norm(torch.cat(warm).to(device))
            obs = torch.from_numpy(env.reset()).to(warm_device)
    # With --async-update a CPU copy of the policy drives the next round while a thread updates the network.
    # A split device always drives with a CPU copy, refreshed after every update.
    separate_actor = args.async_update or split
    act_device = torch.device("cpu") if separate_actor else device
    actor = copy.deepcopy(policy).to(act_device) if separate_actor else policy
    obs = obs.to(act_device)
    if args.async_update:
        torch.set_num_threads(max(torch_threads, inference_threads))
    pending = None

    def learn(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value):
        """GAE and the PPO epochs for one round's samples, which may come from the CPU acting copy."""
        # The GAE recursion is T tiny steps: with a split device it stays where the samples are (the CPU)
        # and only its results travel to the GPU with the batch.
        gae_device = rew_buf.device if split else device
        rew_buf, done_buf, val_buf, last_value = (x.to(gae_device) for x in (rew_buf, done_buf, val_buf, last_value))
        adv = torch.zeros(T, B, device=gae_device)
        gae = torch.zeros(B, device=gae_device)
        for t in reversed(range(T)):
            next_value = last_value if t == T - 1 else val_buf[t + 1]
            alive = 1 - done_buf[t]
            delta = rew_buf[t] + args.gamma * next_value * alive - val_buf[t]
            gae = delta + args.gamma * args.lam * alive * gae
            adv[t] = gae
        ret = adv + val_buf
        obs_buf, act_buf, logp_buf, adv, ret = (x.to(device) for x in (obs_buf, act_buf, logp_buf, adv, ret))

        flat_obs, flat_act = obs_buf.reshape(T * B, D), act_buf.reshape(T * B, len(heads))
        flat_logp, flat_adv, flat_ret = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        if is_popart_hl and hasattr(policy, "update_critic_popart"):
            policy.update_critic_popart(flat_ret, beta=float(getattr(args, "critic_popart_beta", DEFAULT_CRITIC_POPART_BETA)))
        kls, v_losses, entropies = [], [], []
        kl_stopped = False
        # With a split device the minibatch order comes from the CPU generator, as in a CPU run with this seed.
        perm_device = torch.device("cpu") if split else device
        mb_per_epoch = max(1, (T * B + args.minibatch - 1) // args.minibatch)
        mb_total = max(1, args.epochs * mb_per_epoch)
        mb_done = 0
        if not args.async_update:
            live_progress.update(
                phase="update", phase_label="가중치 갱신 (PPO)", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                done_ops=0, total_ops=mb_total, unit="minibatch", force=True,
            )
        for _ in range(args.epochs):
            for idx in torch.randperm(T * B, device=perm_device).to(device).split(args.minibatch):
                logp, entropy, critic_out = policy.evaluate_with_critic_logits(flat_obs[idx], flat_act[idx])
                a = flat_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - flat_logp[idx]).exp()
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                v_loss = policy.critic_loss_from_logits(critic_out, flat_ret[idx])
                loss = pi_loss + args.vf_coef * v_loss - args.entropy * entropy.mean()
                optim.zero_grad()
                loss.backward()
                if args.split_grad_clip:
                    nn.utils.clip_grad_norm_(policy.actor.parameters(), 0.5)
                    nn.utils.clip_grad_norm_(policy.critic.parameters(), 0.5)
                else:
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optim.step()
                # Non-negative approximate KL catches policy drift in the direction PPO actually took.
                with torch.no_grad():
                    updated_logp = policy.evaluate(flat_obs[idx], flat_act[idx])[0]
                    log_ratio = updated_logp - flat_logp[idx]
                    approx_kl = (log_ratio.exp() - 1 - log_ratio).mean().item()
                kls.append(approx_kl); v_losses.append(v_loss.item()); entropies.append(entropy.mean().item())
                mb_done += 1
                if not args.async_update:
                    live_progress.update(
                        phase="update", phase_label="가중치 갱신 (PPO)", batch_size=T * B, minibatch=args.minibatch,
                        envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                        done_ops=mb_done, total_ops=mb_total, unit="minibatch", force=(mb_done >= mb_total),
                    )
                if args.max_kl and approx_kl > args.max_kl:
                    kl_stopped = True
                    break
            if kl_stopped:
                break
        policy.update_norm(flat_obs)
        return kls, v_losses, entropies

    started = time.time()
    barrier = os.environ.get("KART_BENCH_BARRIER")
    if barrier:
        (out / "READY").touch()
        while not Path(barrier).exists():
            if (out / "STOP").exists():
                env.close()
                eval_env.close()
                return
            time.sleep(0.1)
        started = time.time()
    deadline = started + args.hours * 3600

    def _effective_deadline():
        nonlocal deadline
        for candidate in (out / "extend-hours.json", weight_dir / "extend-hours.json"):
            if not candidate.exists():
                continue
            try:
                req = json.loads(candidate.read_text("utf-8"))
                target_h = float(req.get("hours", 0))
            except (OSError, ValueError, TypeError):
                continue
            if target_h > args.hours + 1e-6:
                args.hours = target_h
                deadline = started + args.hours * 3600
                print(f"EXTEND training duration updated to {args.hours:.2f} h", flush=True)
        return deadline
    load_generation = 0
    load_failed = False
    load_skip_sample = False
    load_publish_warned = False

    def publish_load(fps=None, evaluating=False):
        nonlocal load_publish_warned
        if args.auto_load:
            if not write_json_best_effort(out / "load-status.json", {"generation": load_generation,
                "workers": args.workers, "envs": args.envs, "round": state["rounds"],
                "sample": time.time(), "fps": fps, "evaluating": evaluating,
                "failed": load_failed}) and not load_publish_warned:
                print("WARNING load-status update skipped (file busy); training continues", flush=True)
                load_publish_warned = True

    while (time.time() < _effective_deadline() and not (out / "STOP").exists() and not (weight_dir / "STOP").exists()
           and (args.max_rounds <= 0 or state["rounds"] < args.max_rounds)):
        if args.auto_load:
            try:
                request = json.loads((out / "load-request.json").read_text("utf-8"))
            except (OSError, ValueError):
                request = {}
            generation, processes = request.get("generation"), request.get("workers")
            if (type(generation) is int and generation != load_generation
                    and type(processes) is int and processes in (1, 2, 3, 4, 6, 8, 12, 16, 24)
                    and request.get("envs") == 192 // processes):
                load_generation = generation
                load_skip_sample = True
                load_failed = False
                if processes != args.workers:
                    # Drain the asynchronous update before touching the pool. B,
                    # model, Adam state, round count and deadline stay unchanged.
                    if pending is not None:
                        pending.join()
                        pending = None
                        actor.load_state_dict(policy.state_dict())
                    old_workers, old_envs = args.workers, args.envs
                    env.close()
                    args.workers, args.envs = processes, 192 // processes

                    def rebuild():
                        workers = []
                        try:
                            for i in range(args.workers):
                                workers.append(make_worker(i))
                            pool = VecEnv(workers)
                            observations = torch.from_numpy(pool.reset()).to(act_device)
                            return pool, observations
                        except BaseException:
                            for worker in workers:
                                worker.close()
                            raise
                    try:
                        env, obs = rebuild()
                        load_failed = False
                    except (OSError, RuntimeError, ValueError, SystemExit) as error:
                        print(f"LOAD failed {processes} processes: {error}; restoring {old_workers}", flush=True)
                        args.workers, args.envs = old_workers, old_envs
                        env, obs = rebuild()
                        load_failed = True
                    returns_acc = np.zeros(B, dtype=np.float64)
                    groups = pipeline_groups(len(env.workers), args.pipeline)
                    spans = [(lo * env.n, hi * env.n) for lo, hi in groups]
                    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
                    print(f"LOAD generation={generation} workers={args.workers} envs={args.envs} "
                          f"tasks={request.get('tasks')} model/optimizer retained; simulations reset", flush=True)
                publish_load()
        round_start, sim_s = time.time(), 0.0
        cpu_start = system_cpu_times()
        if use_warp:
            live_progress.update(
                phase="rollout", phase_label="모델 훈련 (롤아웃 수집)", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                done_ops=(state["rounds"] % args.eval_every), total_ops=args.eval_every, unit="round",
            )
            samples = runner.run_round_async()
            live_progress.update(
                phase="update", phase_label="가중치 갱신 (PPO)", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                done_ops=(state["rounds"] % args.eval_every), total_ops=args.eval_every, unit="round",
            )
            ev_upd_start.record()
            ppo_learner.learn_async(
                *samples,
                gamma=args.gamma, lam=args.lam, epochs=args.epochs, minibatch=args.minibatch,
                clip=args.clip, entropy_coef=args.entropy, max_kl=args.max_kl,
                vf_coef=args.vf_coef, split_grad_clip=args.split_grad_clip,
                popart_beta=float(getattr(args, "critic_popart_beta", DEFAULT_CRITIC_POPART_BETA)),
            )
            ev_upd_end.record()
            torch.cuda.synchronize(device)
            live_progress.update(
                phase="rollout", phase_label="모델 훈련 (롤아웃 수집)", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                done_ops=((state["rounds"] % args.eval_every) + 1), total_ops=args.eval_every, unit="round",
            )
            rstats = runner.read_round_stats_after_sync()
            kl_m, vl_m, ent_m, mb_cnt = ppo_learner.read_metrics_after_sync()
            state["ret_var"] = rstats["ret_var"]
            state["ret_count"] = rstats["ret_count"]
            sim_s = rstats["sim_s"]
            update_s = float(ev_upd_start.elapsed_time(ev_upd_end)) / 1000.0
            kls = [kl_m] if mb_cnt > 0 else []
            v_losses = [vl_m] if mb_cnt > 0 else []
            entropies = [ent_m] if mb_cnt > 0 else []
            outcomes = rstats["outcomes"]
            ep_count = rstats["ep_count"]
            sc_episodes = int(rstats.get("sc_episodes", 0))
            sc_passed = int(rstats.get("sc_passed", 0))
            sc_early_fail = int(rstats.get("sc_early_fail", 0))
            speed = float(rstats["ep_m_sum"] / max(rstats["ep_s_sum"], 1e-6)) if ep_count > 0 else 0.0
            mean_ep_m = float(rstats["ep_m_sum"] / ep_count) if ep_count > 0 else 0.0
            episodes = max(1, ep_count)
        else:
            if not args.async_update and inference_threads != torch_threads:
                torch.set_num_threads(inference_threads)
            ep_m, ep_s, outcomes = [], [], np.zeros(len(OUTCOMES))
            obs_buf = torch.empty(T, B, D, device=act_device)
            act_buf = torch.empty(T, B, len(heads), dtype=torch.long, device=act_device)
            logp_buf, rew_buf, done_buf, val_buf = (torch.empty(T, B, device=act_device) for _ in range(4))

            def launch(group, t, current):
                # Choose and send one group's actions; the other groups keep simulating meanwhile.
                lo, hi = spans[group]
                action, logp, value = actor.act(current)
                obs_buf[t, lo:hi], act_buf[t, lo:hi], logp_buf[t, lo:hi], val_buf[t, lo:hi] = current, action, logp, value
                env.send_actions(encode(action), *groups[group])

            live_progress.update(
                phase="rollout", phase_label="모델 훈련 (롤아웃 수집)", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                done_ops=0, total_ops=T, unit="step", force=True,
            )
            for group, (lo, hi) in enumerate(spans):
                launch(group, 0, obs[lo:hi])
            for t in range(T):
                next_obs = torch.empty_like(obs)
                tail = np.empty((B, 6), dtype=np.float32)
                bootstrap = []
                for group, (lo, hi) in enumerate(spans):
                    tick = time.time()
                    part_nxt, part_final, tail[lo:hi] = env.receive(*groups[group])
                    sim_s += time.time() - tick
                    part_cut = np.nonzero(tail[lo:hi, 1] == 2)[0]
                    if len(part_cut):  # time limit: the race would have gone on, so bootstrap from the last state
                        bootstrap.append((lo + part_cut, actor.value(torch.from_numpy(part_final[part_cut]).to(act_device))))
                    current = torch.from_numpy(part_nxt).to(act_device)
                    next_obs[lo:hi] = current
                    if t + 1 < T:
                        launch(group, t + 1, current)
                reward, done = tail[:, 0].astype(np.float64), tail[:, 1]
                if is_popart_hl:
                    scaled = torch.from_numpy(reward).float().to(act_device)
                else:
                    # Scale rewards by the running spread of discounted returns so value targets stay O(1).
                    returns_acc = returns_acc * args.gamma + reward
                    batch_var, n = returns_acc.var(), B
                    total = state["ret_count"] + n
                    state["ret_var"] = (state["ret_var"] * state["ret_count"] + batch_var * n) / total
                    state["ret_count"] = total
                    scaled = torch.from_numpy(reward / (state["ret_var"] ** 0.5 + 1e-8)).float().to(act_device)
                ended = np.nonzero(done)[0]
                if len(ended):
                    returns_acc[ended] = 0
                    for i in ended:
                        seconds = tail[i, 4] * args.repeat * TICK_S
                        ep_m.append(tail[i, 3]); ep_s.append(seconds); outcomes[int(tail[i, 2])] += 1
                for cut, cut_value in bootstrap:
                    scaled[cut] += args.gamma * cut_value
                rew_buf[t] = scaled
                done_buf[t] = torch.from_numpy((done != 0).astype(np.float32)).to(act_device)
                obs = next_obs
                live_progress.update(
                    phase="rollout", phase_label="모델 훈련 (롤아웃 수집)", batch_size=T * B, minibatch=args.minibatch,
                    envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"] + 1,
                    done_ops=t + 1, total_ops=T, unit="step", force=(t + 1 == T),
                )

            last_value = actor.value(obs)
            samples = (obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, last_value)
            update_start = time.time()
            if args.async_update:
                # Collect the update that ran while this round drove; this round's starts after timing and evaluation.
                kls, v_losses, entropies = pending.join() if pending is not None else ([], [], [])
                pending = None
            else:
                if inference_threads != torch_threads:
                    torch.set_num_threads(torch_threads)
                # macOS frees what Apple GPU calls leave behind only when their thread ends: on the main thread
                # that piles up round after round (about 0.1 MB each), so the update runs on a thread of its own.
                kls, v_losses, entropies = Background(learn, *samples).join() if split else learn(*samples)
            if split:
                # The CPU copy drives the timed race below and, without --async-update, the next round.
                actor.load_state_dict(policy.state_dict())
            update_s = time.time() - update_start
            speed = float(np.sum(ep_m) / max(np.sum(ep_s), 1e-6)) if ep_m else 0.0
            mean_ep_m = float(np.mean(ep_m)) if ep_m else 0.0
            episodes = max(1, len(ep_m))
            sc_episodes = 0
            sc_passed = 0
            sc_early_fail = 0
        state["steps"] += T * B
        state["rounds"] += 1
        round_s = time.time() - round_start
        fps = T * B / round_s
        hours = (time.time() - started) / 3600
        row = [state["rounds"], state["steps"], f"{hours:.3f}", f"{fps:.0f}", f"{speed:.2f}", f"{mean_ep_m:.0f}",
               f"{outcomes[2] / episodes:.2f}", f"{(outcomes[3] + outcomes[4]) / episodes:.2f}",
               f"{average(entropies):.3f}", f"{average(kls):.4f}", f"{average(v_losses):.4f}"]
        line = (f"round {state['rounds']:4d} decisions={state['steps'] / 1e6:6.2f}M fps={fps:6.0f} speed={speed * 3.6:5.1f} km/h "
                f"episode={mean_ep_m:5.0f} m fell={outcomes[2] / episodes:.2f} stalled={(outcomes[3] + outcomes[4]) / episodes:.2f} "
                f"entropy={average(entropies):.2f} kl={average(kls):.4f} "
                # Where the round went: the kart simulation, the network update; the rest is choosing actions.
                f"| sim={sim_s / round_s:.0%} update={update_s / round_s:.0%}")
        if is_popart_hl and hasattr(policy, "critic_popart_mean") and hasattr(policy, "critic_popart_std"):
            _pmu = float(policy.critic_popart_mean.detach().float().cpu().item())
            _psd = float(policy.critic_popart_std.detach().float().cpu().item())
            _pcr = getattr(policy, "_last_popart_clip_rate", None)
            _pcr_str = f",zclip={float(_pcr.detach().float().cpu().item()) * 100:.2f}%" if isinstance(_pcr, torch.Tensor) else ""
            line += f" popart(mu={_pmu:.2f},std={_psd:.2f}{_pcr_str})"
        if sc_episodes > 0:
            line += f" sc={sc_passed}/{sc_episodes}({100.0 * sc_passed / sc_episodes:.1f}%) ef={sc_early_fail}"
        cpu_end = system_cpu_times()
        if cpu_start and cpu_end and cpu_end[1] > cpu_start[1]:
            load = 1 - (cpu_end[0] - cpu_start[0]) / (cpu_end[1] - cpu_start[1])
            line += f" machineCpu={max(0, min(1, load)):.0%}"
        if state["rounds"] % args.eval_every == 0:
            if inference_threads != torch_threads:
                torch.set_num_threads(inference_threads)
            save(weight_dir / "last.pt")
            # The replay command reruns the network from a checkpoint.  Keep the
            # exact weights this evaluation used so a replay of "the last race"
            # reproduces that race instead of whatever the network looks like now.
            snapshot = weight_dir / "eval.tmp"
            shutil.copyfile(weight_dir / "last.pt", snapshot)
            snapshot.replace(weight_dir / "eval.pt")
            publish_load(evaluating=True)
            live_progress.update(
                phase="eval", phase_label="모델 평가", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"],
                done_ops=0, total_ops=1, unit="eval", force=True,
            )
            print(f"EVAL round={state['rounds']} starting", flush=True)
            record = None
            pose_tmp = out / "records" / f".pending-{state['rounds']}-pose.json"
            pose_tmp.parent.mkdir(parents=True, exist_ok=True)
            pose_tmp.unlink(missing_ok=True)
            if args.evolution:
                record = out / "records" / f".pending-{state['rounds']}.ksv"
                record.unlink(missing_ok=True)
                eval_env.close()
                eval_env = make_eval_env(record, f"R{state['rounds']}", pose_path=pose_tmp)
            elif args.eval_backend != "warp":
                eval_env.close()
                eval_env = make_eval_env(pose_path=pose_tmp)
            trace_steps = []
            try:
                det = race(actor if split else policy, eval_env, act_device if split else device, True, args.repeat, out / "STOP", trace_steps=trace_steps)
            except InterruptedError as error:
                print(f"EVAL round={state['rounds']} interrupted: {error}", flush=True)
                if record is not None:
                    record.unlink(missing_ok=True)
                eval_env.close()
                if (out / "STOP").exists() or (weight_dir / "STOP").exists():
                    break
                eval_env = make_eval_env()
                det = ("truncated", 0.0, 0.0, str(error))
            improved = det[0] == "finished" and (state["best"] is None or det[1] < state["best"])
            if improved:
                state["best"] = det[1]
                state["regression_evals"] = 0
                save(weight_dir / "best.pt")
            if trace_steps:
                try:
                    eval_pol = actor if split else policy
                    trace_meta = {"track": args.map, "kart": int(args.kart), "arch": "mlp_82", "round": state["rounds"], "outcome": det[0], "seconds": det[1], "progress_m": det[2], **critic_viz.extract_policy_critic_meta(eval_pol)}
                    latest_json = out / "records" / "latest-critic-trace.json"
                    _popart_diag = popart_diagnostics(policy, clip_rate=getattr(policy, "_last_popart_clip_rate", None)) if is_popart_hl else None
                    _h_extra = {
                        "round": state["rounds"],
                        "hours": round(hours, 4),
                        "steps": state["steps"],
                        "source": run_source,
                        **({"init": init_name} if init_name else {}),
                        "outcome": det[0],
                        "seconds": round(det[1], 3),
                        "progress_m": round(det[2], 1),
                        "improved": improved,
                        "best": state["best"],
                        **({"popart_batch": _popart_diag} if _popart_diag else {}),
                    }
                    j_path, h_path = critic_viz.save_critic_trace_and_report(
                        latest_json,
                        pose_tmp if pose_tmp.is_file() else None,
                        trace_steps,
                        trace_meta,
                        gamma=args.gamma,
                        ret_std=1.0 if is_popart_hl else math.sqrt(max(float(state.get("ret_var", 1.0)), 1e-8)),
                        history_path=critic_history_path,
                        history_extra=_h_extra,
                    )
                    if improved:
                        best_stem = f"{state['rounds']:05d}-{det[1]:.3f}s-critic-trace"
                        shutil.copyfile(j_path, out / "records" / f"{best_stem}.json")
                        shutil.copyfile(h_path, out / "records" / f"{best_stem}.html")
                except Exception as error:
                    print(f"WARNING critic trace not saved: {error}", flush=True)
                finally:
                    pose_tmp.unlink(missing_ok=True)
            if record is not None:
                try:
                    if improved and record.is_file():
                        final = record.with_name(f"{state['rounds']:05d}-{det[1]:.3f}s.ksv")
                        record.replace(final)
                        final.with_suffix(".json").write_text(json.dumps({
                            "round": state["rounds"], "steps": state["steps"], "hours": round(hours, 3),
                            "seconds": det[1], "progress": det[2], "outcome": det[0], "driver": det[3],
                            "track": track, "kart": args.kart, "repeat": args.repeat, "rules": RULES,
                            "race": race_options.label(*race_setting), "model": "best.pt",
                            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }, ensure_ascii=False, indent=2), "utf-8")
                        line += f"\nEVOLUTION saved {final.name} ({det[1]:.3f} s)"
                    else:
                        record.unlink(missing_ok=True)
                except OSError as error:
                    print(f"WARNING evolution record not saved: {error}", flush=True)
            record_farthest(state, det[2], lambda: save(weight_dir / "farthest.pt"))
            if not improved and state["best"] is not None and args.rollback_patience:
                regressed = materially_regressed(det[0], det[1], state["best"], args.rollback_regression)
                state["regression_evals"] = state.get("regression_evals", 0) + 1 if regressed else 0
                if state["regression_evals"] >= args.rollback_patience and (weight_dir / "best.pt").is_file():
                    best_ckpt = torch.load(weight_dir / "best.pt", map_location="cpu", weights_only=False)
                    policy.load_state_dict(best_ckpt["policy"])
                    if split:
                        actor.load_state_dict(policy.state_dict())
                    # Discard Adam's momentum from the degraded policy and reduce the update size.
                    reduced_lr = min(group["lr"] for group in optim.param_groups) * 0.5
                    optim = ppo_learner.reset_optimizer(reduced_lr) if use_warp else torch.optim.Adam(policy.parameters(), lr=reduced_lr, eps=1e-5)
                    state["ret_var"] = best_ckpt["state"].get("ret_var", state["ret_var"])
                    state["ret_count"] = best_ckpt["state"].get("ret_count", state["ret_count"])
                    if use_warp:
                        runner.set_return_stats(state["ret_var"], state["ret_count"], reset_acc=True)
                    state["regression_evals"] = 0
                    line += (f"\nROLLBACK restored best.pt after {args.rollback_patience} regressed evaluations; "
                             f"next learning rate={reduced_lr:g}")
            save(weight_dir / "last.pt")
            live_progress.update(
                phase="eval", phase_label="모델 평가 완료", batch_size=T * B, minibatch=args.minibatch,
                envs=B, rollout_steps=T, epochs=args.epochs, round_num=state["rounds"],
                done_ops=1, total_ops=1, unit="eval", force=True,
            )
            row += [det[0], f"{det[1]:.2f}", f"{det[2]:.0f}", state["best"] or ""]
            line += (f"\nRACE round={state['rounds']} hours={hours:.2f} {det[0]} {det[1]:.2f} s ({det[2]:.0f} m) {det[3]} | best={state['best']}")
        else:
            row += ["", "", "", state["best"] or ""]
        log.writerow(row)
        csv_file.flush()
        print(line, flush=True)
        # A completed evaluation isn't a throughput sample. Its restart can
        # perturb the next round, which is handled by the controller's warm-up.
        if state["rounds"] % args.eval_every == 0:
            load_skip_sample = True
        elif load_skip_sample:
            load_skip_sample = False
        else:
            publish_load(fps)
        if args.async_update:
            actor.load_state_dict(policy.state_dict())
            pending = Background(learn, *samples)

    if pending is not None:
        pending.join()
    save(weight_dir / "last.pt")
    csv_file.close()
    print(f"RESULT stopped after {state['steps']} decisions, {state['rounds']} rounds, best race {state['best']} s", flush=True)
    if _tee_log is not None:
        sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
        try:
            _tee_log.close()
        except OSError:
            pass
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
