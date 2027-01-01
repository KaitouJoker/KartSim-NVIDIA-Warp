"""NVIDIA Warp GPU RL loop kernels:
  - 5-head action decoding + exact ``applyFinishDriftDistanceGuard``
  - Per-frame coordinator route pass (outgoing + lookahead + incoming + rail tags
    + rail contact landing), KartEnv lap/fall/rail/stall rescues, backward route
    jump repair, RlEnv ``follow()``, and frame-0 early exit inside ``repeat=2``
  - Decision-end reward shaping (equalBranches, KsvReference, ExceedRewardTracker,
    wall/localWall/wallSpeed penalties, gauge/miniBoost/shortcut rewards), 6-outcome
    termination, 82-dim observation assembly, atomic GPU round stats, and branchless
    GPU ``auto_reset`` (official template vs practice/shortcut + floorY + flyingStart).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp

from .asset_cache import load_ksv_reference_arrays
from .kernels_obstacles_rail import (
    enter_rail_mode_gpu,
    phys_dot,
    project_section_distance_gpu,
    render_obstacles_for_env,
    request_motion_mode_gpu,
    reset_events_for_env,
    route_gate_crossing_gpu,
    sample_route_gpu,
    step_events_post_kart,
    step_moving_roads,
    step_obstacles_post_kart,
)
from .lidar import FALL_PROBE_M, N_RAY_STEPS, WarpRayGridLidar
from .spatial import (
    PHYSICS_OPTIONS,
    k_cross,
    k_dot,
    k_len,
    query_static_ray,
    query_static_ray_fast,
    query_static_ray_floor_vertical_strict,
    query_static_ray_strict_yb,
)
from .state import (
    DONE_FELL,
    DONE_FINISHED,
    DONE_NONE,
    DONE_STUCK,
    F_AUTO_RESET_INTERACT,
    F_AUTO_RESET_REQ,
    F_CHARGER_ACTIVE,
    F_CHARGER_ENABLED,
    F_FULL_PHYSICS_BYPASS,
    F_INSTANT_ACCEL_ACTIVE,
    F_INTERACTION_ACTIVE,
    F_PRESS_PROTECTED,
    F_RAIL_RESET_REQ,
    I_ANIMATION_SLOT,
    I_CHARGER_EXPIRY_MS,
    I_CHARGER_PENDING,
    I_CURRENT_UPDATE_MS,
    I_DUAL_STATE,
    I_MOTION_MODE,
    I_PHYSICS_STATE,
    I_STATE_REM_MS,
    KEY_BOOST,
    KEY_DOWN,
    KEY_DRIFT,
    KEY_EXCEED,
    KEY_LEFT,
    KEY_RIGHT,
    KEY_UP,
    NUM_F32_SLOTS,
    NUM_FLAG_SLOTS,
    NUM_I32_SLOTS,
    N_CACHED_DISPLAY_KMH,
    N_COMMITTED_GAUGE,
    N_DRIFT_B44,
    N_DRIFT_B50,
    N_INSTANT_GAUGE,
    N_LOCAL_FWD_SPEED,
    N_LOCAL_RIGHT_SPEED,
    N_PENDING_GAUGE,
    N_STEERING_ANGLE,
    N_TIRE_ENVELOPE,
    RouteGpuData,
    VehicleTuning,
    WarpSimState,
)

wp.set_module_options(PHYSICS_OPTIONS)

# RL constants bit-exact with webclone/bench/kartrl.ts
REWARD_PER_M = wp.constant(0.05)
FALL_PENALTY = wp.constant(5.0)
STALL_PENALTY = wp.constant(3.0)
RESCUE_PENALTY_M = wp.constant(2.5)
RESCUE_LIMIT = wp.constant(3)
REVERSE_LIMIT_M = wp.constant(40.0)
STALL_TICKS = wp.constant(300)
CREEP_TICKS = wp.constant(600)
CREEP_MIN_M = wp.constant(20.0)
MISSING_GROUND_GRACE_TICKS = wp.constant(120)
PENALTY_TICKS = wp.constant(2.0)
ROUTE_REWIND_M = wp.constant(20.0)
OBS_DIM_FULL = 82
RL_OBS_DIM = 82
LINK_OBS_DIM_FULL = 96
PRO_OBS_DIM_FULL = 137

# Outcome codes matching kartrl.ts OUTCOME
OUT_RUNNING = wp.constant(0)
OUT_FINISHED = wp.constant(1)
OUT_FELL = wp.constant(2)
OUT_STUCK = wp.constant(3)
OUT_NO_PROGRESS = wp.constant(4)
OUT_TRUNCATED = wp.constant(5)

KSV_NAN_SENTINEL = wp.constant(-1.0e29)
KSV_INF_SENTINEL = wp.constant(1.0e29)


@wp.struct
class RlConfig:
    repeat: int
    tick_ms: int
    max_steps: int
    laps: int
    official_prob: float
    flying_start: int
    finish_aware: int
    finish_drift_guard: int
    reverse_start: int
    start_section: int
    wall_penalty: float
    local_wall_penalty: float
    local_sec_start: int
    local_sec_end: int
    wall_speed_penalty: float
    gauge_reward: float
    mini_boost_reward: float
    link_min_kmh: float
    low_speed_exceed_reward: float
    shortcut_reward: float
    shortcut_penalty: float
    shortcut_practice: float
    pro_obs: int
    link_obs: int
    min_repress_ticks: int
    shaping_gamma: float
    has_ksv_ref: int
    ksv_time_reward: float
    ksv_route_reward: float
    ksv_time_ms: float
    ksv_finish_progress: float
    ksv_finish_speed: float
    ksv_n_samples: int
    ksv_n_line: int
    ksv_n_gaps: int
    equal_branches: int
    num_sections: int
    num_shortcuts: int
    first_section: int
    last_section: int
    finish_first: int
    lap_length: float
    lap_distance: float
    num_starts: int
    num_sc_starts: int
    num_custom_sc: int
    shortcut_start_prob: float
    shortcut_target_progress: int
    stall_decisions: int
    creep_decisions: int
    missing_ground_decisions: int
    official_max_steps: int
    exc_window_steps: int
    exc_cooldown_steps: int


def _decisions_for(ticks: int, repeat: int) -> int:
    return int(math.ceil(ticks / max(1, repeat)))


def build_rl_config(route: RouteGpuData, opts: dict[str, Any], ksv_data: dict[str, Any] | None = None) -> RlConfig:
    repeat = int(opts.get("repeat", 2))
    tick_ms = int(opts.get("tick_ms", 16))
    max_steps = int(opts.get("max_steps", opts.get("episode_steps", 1000)))
    dec_s = max(0.016, repeat * 0.016)
    finish_aware = 1 if opts.get("finish_aware", True) else 0
    off_max = max(max_steps, int(300.0 / (repeat * 0.016))) if finish_aware else max_steps

    c = RlConfig()
    c.repeat = repeat
    c.tick_ms = tick_ms
    c.max_steps = max_steps
    c.laps = int(opts.get("laps", route.lap_target))
    c.official_prob = float(opts.get("official_prob", opts.get("official", 0.25)))
    c.flying_start = 1 if opts.get("flying_start", False) else 0
    c.finish_aware = finish_aware
    c.finish_drift_guard = 1 if opts.get("finish_drift_guard", False) else 0
    c.reverse_start = 1 if opts.get("reverse_start", False) else 0
    c.start_section = int(opts.get("start_section", -1))
    c.wall_penalty = float(opts.get("wall_penalty", 0.4))
    c.local_wall_penalty = float(opts.get("local_wall_penalty", 0.0))
    c.local_sec_start = int(opts.get("local_section_start", -1))
    c.local_sec_end = int(opts.get("local_section_end", -1))
    c.wall_speed_penalty = float(opts.get("wall_speed_penalty", 0.0))
    c.gauge_reward = float(opts.get("gauge_reward", 0.0))
    c.mini_boost_reward = float(opts.get("mini_boost_reward", 0.0))
    c.link_min_kmh = float(opts.get("link_min_kmh", 180.0))
    c.low_speed_exceed_reward = float(opts.get("low_speed_exceed_reward", 0.0))
    c.shortcut_reward = float(opts.get("shortcut_reward", 0.0))
    c.shortcut_penalty = float(opts.get("shortcut_penalty", 0.0))
    c.shortcut_practice = float(opts.get("shortcut_practice", 0.0))
    pro_obs = bool(opts.get("pro_obs", False))
    link_obs = bool(opts.get("link_obs", False))
    if pro_obs and link_obs:
        raise ValueError("link_obs and pro_obs are mutually exclusive")
    c.pro_obs = 1 if pro_obs else 0
    c.link_obs = 1 if link_obs else 0
    c.min_repress_ticks = max(0, int(opts.get("min_repress_ticks", 0)))
    c.shaping_gamma = float(opts.get("shaping_gamma", 0.9992))

    if ksv_data is not None:
        c.has_ksv_ref = 1
        c.ksv_time_reward = float(opts.get("ksv_time_reward", 0.0))
        c.ksv_route_reward = float(opts.get("ksv_route_reward", 0.0))
        c.ksv_time_ms = float(ksv_data["time_ms"])
        c.ksv_finish_progress = float(ksv_data["finish_progress"])
        c.ksv_finish_speed = float(ksv_data["finish_speed"])
        c.ksv_n_samples = int(len(ksv_data["times"]))
        c.ksv_n_line = int(len(ksv_data["line_progress"]))
        c.ksv_n_gaps = int(len(ksv_data["gap_lo"]))
    else:
        c.has_ksv_ref = 0
        c.ksv_time_reward = 0.0
        c.ksv_route_reward = 0.0
        c.ksv_time_ms = 1.0
        c.ksv_finish_progress = 1.0
        c.ksv_finish_speed = 0.0
        c.ksv_n_samples = 0
        c.ksv_n_line = 0
        c.ksv_n_gaps = 0

    c.equal_branches = route.equal_branches
    c.num_sections = route.num_sections
    c.num_shortcuts = int(np.count_nonzero(route.shortcut_pref.numpy() >= 0))
    c.first_section = route.first_section
    c.last_section = route.last_section
    c.finish_first = route.finish_first
    c.lap_length = route.lap_length
    c.lap_distance = route.lap_distance
    c.num_starts = route.num_starts
    c.num_sc_starts = route.num_sc_starts
    c.num_custom_sc = int(route.sc_count)
    sc_prob = float(opts.get("shortcut_start_prob", 0.0))
    if sc_prob < 0.0 or sc_prob > 1.0:
        raise ValueError(f"shortcut_start_prob must be in [0.0, 1.0], got {sc_prob}")
    c.shortcut_start_prob = sc_prob if c.num_custom_sc > 0 else 0.0
    c.shortcut_target_progress = 1 if (opts.get("shortcut_target_progress", False) and c.num_custom_sc > 0) else 0
    c.stall_decisions = _decisions_for(300, repeat)
    c.creep_decisions = _decisions_for(600, repeat)
    c.missing_ground_decisions = _decisions_for(120, repeat)
    c.official_max_steps = off_max
    c.exc_window_steps = max(1, int(math.ceil(0.4 / dec_s)))
    c.exc_cooldown_steps = int(math.ceil(1.0 / dec_s))
    return c


class WarpRlState:
    """Persistent GPU buffers for the RL wrapper around ``WarpSimState``."""

    def __init__(self, sim: WarpSimState, opts: dict[str, Any]):
        self.sim = sim
        dev = sim.device
        B = sim.B
        S = max(1, sim.route.num_sections)

        ksv_path = str(opts.get("ksv_reference") or "").strip()
        ksv_data = load_ksv_reference_arrays(ksv_path) if ksv_path else None
        self.cfg = build_rl_config(sim.route, opts, ksv_data)

        # Live CUDA-Graph-safe curriculum weights: [gauge_reward, time_penalty, kinetic_shaping, nitro_shaping, link_reward]
        init_dyn = np.array([
            float(opts.get("gauge_reward", 0.0)),
            float(opts.get("time_penalty", 0.0)),
            float(opts.get("kinetic_shaping", 0.0)),
            float(opts.get("nitro_shaping", 0.0)),
            float(opts.get("link_reward", 0.0)),
        ], dtype=np.float32)
        self.dyn_weights = wp.array(init_dyn, dtype=wp.float32, device=dev)
        self.rl_shaping_pot = wp.zeros(B, dtype=wp.float32, device=dev)

        def _f32_arr(data, fallback=1):
            a = np.ascontiguousarray(data, dtype=np.float32) if data is not None and len(data) > 0 else np.zeros(fallback, dtype=np.float32)
            return wp.array(a, dtype=wp.float32, device=dev)

        self.ksv_times = _f32_arr(ksv_data["times"] if ksv_data else None)
        self.ksv_progress = _f32_arr(ksv_data["progress"] if ksv_data else None)
        self.ksv_line_prog = _f32_arr(ksv_data["line_progress"] if ksv_data else None)
        self.ksv_line_x = _f32_arr(ksv_data["line_x"] if ksv_data else None)
        self.ksv_line_z = _f32_arr(ksv_data["line_z"] if ksv_data else None)
        self.ksv_gap_lo = _f32_arr(ksv_data["gap_lo"] if ksv_data else None)
        self.ksv_gap_hi = _f32_arr(ksv_data["gap_hi"] if ksv_data else None)

        # Decoded action scratch for current decision
        self.keys_mask = wp.zeros(B, dtype=wp.int32, device=dev)
        self.dec_steer = wp.zeros(B, dtype=wp.int32, device=dev)
        self.dec_accel = wp.zeros(B, dtype=wp.int32, device=dev)
        self.dec_drift = wp.zeros(B, dtype=wp.int32, device=dev)
        self.dec_boost = wp.zeros(B, dtype=wp.int32, device=dev)
        self.dec_exceed = wp.zeros(B, dtype=wp.int32, device=dev)

        # Per-env RL episode state
        self.rl_section = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_section_before = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_steps = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_outcome = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_official = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_wall = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_ended = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_race_ms = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_best_step = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_missing_ground = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_rescues_seen = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_rescues = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_rescue_grace = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_guard_lap = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_creep_step = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_last_race_ms = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_boosters = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_mini_boost_act = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_exceeding = wp.zeros(B, dtype=wp.int32, device=dev)

        # Custom shortcut spawn & practice-only early-fail per-env state
        self.rl_is_custom_sc = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_sc_entry = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_sc_steps = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_sc_passed = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rl_sc_dist = wp.zeros(B, dtype=wp.float32, device=dev)

        self.rl_prev_steer = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_prev_accel = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_prev_drift = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_prev_boost = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_prev_exceed = wp.zeros(B, dtype=wp.float32, device=dev)

        self.rl_base = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_potential = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_start = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_best = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_progress = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_speed_kmh = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_last_route_dist = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_best_dist = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_creep_progress = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_gauge = wp.zeros(B, dtype=wp.float32, device=dev)
        self.rl_shortcut_bonus = wp.zeros(B, dtype=wp.float32, device=dev)

        # ExceedRewardTracker state
        self.exc_active = wp.zeros(B, dtype=wp.int32, device=dev)
        self.exc_win = wp.zeros(B, dtype=wp.int32, device=dev)
        self.exc_cd = wp.zeros(B, dtype=wp.int32, device=dev)
        self.exc_start_kmh = wp.zeros(B, dtype=wp.float32, device=dev)
        self.exc_peak_kmh = wp.zeros(B, dtype=wp.float32, device=dev)

        # Practice KSV anchor clock
        self.ksv_anchor_ms = wp.full(B, float(-1.0e29), dtype=wp.float32, device=dev)
        self.ksv_anchor_race_ms = wp.full(B, float(-1.0e29), dtype=wp.float32, device=dev)

        # Shortcut per-lap dedup table: last awarded lap per (env, section)
        self.sc_awarded_lap = wp.full((B, S), -999, dtype=wp.int32, device=dev)

        # Reset mask & obs mode (+ sparse reset queue for CUDA-Graph-safe auto-reset)
        self.reset_mask = wp.zeros(B, dtype=wp.int32, device=dev)
        self.reset_is_official = wp.zeros(B, dtype=wp.int32, device=dev)
        self.rescued_this_frame = wp.zeros(B, dtype=wp.int32, device=dev)
        self.reset_queue_cap = 4096
        self.reset_ids = wp.zeros(self.reset_queue_cap, dtype=wp.int32, device=dev)
        self.reset_count = wp.zeros(1, dtype=wp.int32, device=dev)

        # Per-round GPU stats accumulators (single D2H at round end!)
        self.stat_ep_count = wp.zeros(1, dtype=wp.int32, device=dev)
        self.stat_outcomes = wp.zeros(6, dtype=wp.int32, device=dev)
        self.stat_ep_m_sum = wp.zeros(1, dtype=wp.float32, device=dev)
        self.stat_ep_s_sum = wp.zeros(1, dtype=wp.float32, device=dev)
        self.stat_ep_links_sum = wp.zeros(1, dtype=wp.float32, device=dev)
        self.stat_sc_episodes = wp.zeros(1, dtype=wp.int32, device=dev)
        self.stat_sc_passed = wp.zeros(1, dtype=wp.int32, device=dev)
        self.stat_sc_early_fail = wp.zeros(1, dtype=wp.int32, device=dev)

    def zero_round_stats(self, stream=None) -> None:
        self.stat_ep_count.zero_()
        self.stat_outcomes.zero_()
        self.stat_ep_m_sum.zero_()
        self.stat_ep_s_sum.zero_()
        self.stat_ep_links_sum.zero_()
        self.stat_sc_episodes.zero_()
        self.stat_sc_passed.zero_()
        self.stat_sc_early_fail.zero_()


# ---------------------------------------------------------------------------
# Device helpers: PCG32 PRNG, local potential, finishContext, KsvReference, reset
# ---------------------------------------------------------------------------

@wp.func
def _pcg_next_u32(rng_state: wp.array(dtype=wp.uint32), e: int) -> wp.uint32:
    s = rng_state[e] * wp.uint32(747796405) + wp.uint32(2891336453)
    rng_state[e] = s
    w = ((s >> ((s >> wp.uint32(28)) + wp.uint32(4))) ^ s) * wp.uint32(277803737)
    return (w >> wp.uint32(22)) ^ w


@wp.func
def _pcg_uniform(rng_state: wp.array(dtype=wp.uint32), e: int) -> float:
    u = _pcg_next_u32(rng_state, e)
    return float(u >> wp.uint32(8)) * 5.960464477539063e-8  # 1 / 2^24


@wp.func
def _local_potential(
    sec: int,
    p: wp.vec3,
    equal_branches: int,
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_in_n: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    chord: wp.array(dtype=float),
    branch_metres: wp.array(dtype=float),
) -> float:
    gic = gate_in_c[sec]
    gin = gate_in_n[sec]
    goc = gate_out_c[sec]
    gon = gate_out_n[sec]
    a = wp.max(0.0, (p[0] - gic[0]) * gin[0] + (p[1] - gic[1]) * gin[1] + (p[2] - gic[2]) * gin[2])
    b = wp.max(0.0, (goc[0] - p[0]) * gon[0] + (goc[1] - p[1]) * gon[1] + (goc[2] - p[2]) * gon[2])
    if (a + b) > 1.0e-6:
        m = branch_metres[sec] if equal_branches != 0 else chord[sec]
        return m * (a / (a + b))
    return 0.0


@wp.func
def _path_metres_gpu(
    src: int,
    dst: int,
    offsets: wp.array(dtype=int),
    targets: wp.array(dtype=int),
    metres: wp.array(dtype=float),
) -> float:
    o0 = offsets[src]
    o1 = offsets[src + 1]
    for i0 in range(o0, o1):
        if targets[i0] == dst:
            return metres[src]
    for i0 in range(o0, o1):
        m1 = targets[i0]
        if m1 == src:
            continue
        a0 = offsets[m1]
        a1 = offsets[m1 + 1]
        for i1 in range(a0, a1):
            if targets[i1] == dst:
                return metres[src] + metres[m1]
    for i0 in range(o0, o1):
        m1 = targets[i0]
        if m1 == src:
            continue
        a0 = offsets[m1]
        a1 = offsets[m1 + 1]
        for i1 in range(a0, a1):
            m2 = targets[i1]
            if m2 == src or m2 == m1:
                continue
            b0 = offsets[m2]
            b1 = offsets[m2 + 1]
            for i2 in range(b0, b1):
                if targets[i2] == dst:
                    return metres[src] + metres[m1] + metres[m2]
    for i0 in range(o0, o1):
        m1 = targets[i0]
        if m1 == src:
            continue
        a0 = offsets[m1]
        a1 = offsets[m1 + 1]
        for i1 in range(a0, a1):
            m2 = targets[i1]
            if m2 == src or m2 == m1:
                continue
            b0 = offsets[m2]
            b1 = offsets[m2 + 1]
            for i2 in range(b0, b1):
                m3 = targets[i2]
                if m3 == src or m3 == m1 or m3 == m2:
                    continue
                c0 = offsets[m3]
                c1 = offsets[m3 + 1]
                for i3 in range(c0, c1):
                    if targets[i3] == dst:
                        return metres[src] + metres[m1] + metres[m2] + metres[m3]
    return -1.0


@wp.func
def _finish_context(
    sec: int,
    lap: int,
    local_d: float,
    laps: int,
    finish_first: int,
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
) -> wp.vec2:
    if lap > laps:
        return wp.vec2(0.0, 0.0)
    last = 1 if lap == laps else 0
    cur = (finish_fin[sec] if last != 0 else finish_reg[sec]) - local_d
    rem = cur
    if last == 0:
        rem = cur + float(wp.max(0, laps - lap - 1)) * finish_reg[finish_first] + finish_fin[finish_first]
    if wp.isfinite(rem):
        return wp.vec2(float(last), wp.max(0.0, rem))
    fb = finish_reg[finish_first]
    if not wp.isfinite(fb):
        fb = 0.0
    return wp.vec2(float(last), wp.max(0.0, fb) * float(wp.max(1, laps - lap + 1)))


@wp.func
def _along_track_speed_ms(
    sec: int,
    vel_v: wp.vec3,
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
) -> float:
    gi = gate_in_c[sec]
    go = gate_out_c[sec]
    dx = go[0] - gi[0]
    dy = go[1] - gi[1]
    dz = go[2] - gi[2]
    ln = wp.sqrt(dx * dx + dy * dy + dz * dz)
    if ln < 1.0e-3:
        gn = gate_out_n[sec]
        dx = gn[0]
        dy = gn[1]
        dz = gn[2]
        ln = wp.sqrt(dx * dx + dy * dy + dz * dz)
        if ln == 0.0:
            ln = 1.0
    va = (vel_v[0] * dx + vel_v[1] * dy + vel_v[2] * dz) / ln
    if not wp.isfinite(va):
        va = 0.0
    return wp.clamp(va, -20.0, 100.0)


@wp.func
def _compute_shaping_potential(
    e: int,
    kin_w: float,
    nit_w: float,
    cfg: RlConfig,
    tuning: VehicleTuning,
    rl_sec: int,
    vel_v: wp.vec3,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    route_sec: int,
    route_lap: int,
    route_local_d: float,
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
) -> float:
    if kin_w == 0.0 and nit_w == 0.0:
        return 0.0
    va = _along_track_speed_ms(rl_sec, vel_v, gate_in_c, gate_out_c, gate_out_n)
    kin = kin_w * (va * wp.abs(va)) / 50.0
    if nit_w == 0.0:
        return kin
    fc = _finish_context(route_sec, route_lap, route_local_d, cfg.laps, cfg.finish_first, finish_reg, finish_fin)
    last = fc[0]
    rem_m = fc[1]
    nb_ms = float(tuning.normal_booster_time) if tuning.normal_booster_time > 0 else 3000.0
    b_dur_s = wp.max(0.5, nb_ms / 1000.0)
    ps = i32[I_PHYSICS_STATE, e]
    act_frac = wp.clamp(boost_time[e] / b_dur_s, 0.0, 1.2) if (ps == 3 or ps == 4 or ps == 10) else 0.0
    gmax = wp.max(tuning.drift_max_gauge, 1.0)
    bgauge = wp.min(gmax, num[N_COMMITTED_GAUGE, e] + num[N_PENDING_GAUGE, e]) / gmax
    raw_units = float(nitro[e]) + 0.85 * wp.min(bgauge, 1.0) + 0.75 * act_frac
    usable_cap = wp.max(0.0, rem_m / 215.0) if last > 0.5 else 4.0
    res = nit_w * wp.min(raw_units, usable_cap)
    return kin + res


@wp.func
def _ksv_progress_at(
    ms: float,
    time_ms: float,
    fin_prog: float,
    fin_spd: float,
    n: int,
    times: wp.array(dtype=float),
    prog: wp.array(dtype=float),
) -> float:
    if ms <= 0.0:
        return 0.0
    if ms >= time_ms:
        return fin_prog + fin_spd * ((ms - time_ms) * 0.001)
    lo = int(0)
    hi = n - 1
    while (hi - lo) > 1:
        mid = (lo + hi) >> 1
        if times[mid] <= ms:
            lo = mid
        else:
            hi = mid
    t0 = times[lo]
    t1 = times[hi]
    p0 = prog[lo]
    p1 = prog[hi]
    if t1 <= t0:
        return p1
    return p0 + (p1 - p0) * ((ms - t0) / (t1 - t0))


@wp.func
def _ksv_first_time_at(
    progress_val: float,
    fin_prog: float,
    n: int,
    times: wp.array(dtype=float),
    prog: wp.array(dtype=float),
) -> float:
    """Returns KSV_INF_SENTINEL if outside range."""
    if progress_val < 0.0 or progress_val > fin_prog:
        return KSV_INF_SENTINEL
    if progress_val <= prog[0]:
        return times[0]
    lo = int(0)
    hi = n - 1
    while (hi - lo) > 1:
        mid = (lo + hi) >> 1
        if prog[mid] < progress_val:
            lo = mid
        else:
            hi = mid
    p0 = prog[lo]
    p1 = prog[hi]
    t0 = times[lo]
    t1 = times[hi]
    if p1 <= p0:
        return t1
    return t0 + (t1 - t0) * ((progress_val - p0) / (p1 - p0))


@wp.func
def _ksv_distance_near(
    progress_val: float,
    px: float,
    pz: float,
    window: float,
    fin_prog: float,
    n_line: int,
    n_gaps: int,
    line_prog: wp.array(dtype=float),
    line_x: wp.array(dtype=float),
    line_z: wp.array(dtype=float),
    gap_lo: wp.array(dtype=float),
    gap_hi: wp.array(dtype=float),
) -> float:
    for gi in range(n_gaps):
        if progress_val >= gap_lo[gi] and progress_val <= gap_hi[gi]:
            return KSV_INF_SENTINEL
    lo_p = progress_val - window
    hi_p = progress_val + window
    low = int(0)
    high = n_line
    while low < high:
        mid = (low + high) >> 1
        if line_prog[mid] < lo_p:
            low = mid + 1
        else:
            high = mid
    best = float(1.0e30)
    seen = int(0)
    i = low
    while i < n_line and line_prog[i] <= hi_p:
        seen = 1
        dx = px - line_x[i]
        dz = pz - line_z[i]
        d = wp.sqrt(dx * dx + dz * dz)
        if d < best:
            best = d
        i += 1
    if best < 1.0e25:
        return best
    if seen != 0 or progress_val < 0.0 or progress_val > fin_prog:
        return KSV_INF_SENTINEL
    # Fallback pointAt
    if progress_val <= line_prog[0]:
        dx = px - line_x[0]
        dz = pz - line_z[0]
        return wp.sqrt(dx * dx + dz * dz)
    if progress_val >= line_prog[n_line - 1]:
        dx = px - line_x[n_line - 1]
        dz = pz - line_z[n_line - 1]
        return wp.sqrt(dx * dx + dz * dz)
    l0 = int(0)
    h0 = n_line - 1
    while (h0 - l0) > 1:
        m0 = (l0 + h0) >> 1
        if line_prog[m0] <= progress_val:
            l0 = m0
        else:
            h0 = m0
    p0 = line_prog[l0]
    p1 = line_prog[h0]
    rx = line_x[h0]
    rz = line_z[h0]
    if p1 > p0:
        fr = (progress_val - p0) / (p1 - p0)
        rx = line_x[l0] + (line_x[h0] - line_x[l0]) * fr
        rz = line_z[l0] + (line_z[h0] - line_z[l0]) * fr
    dx = px - rx
    dz = pz - rz
    return wp.sqrt(dx * dx + dz * dz)


@wp.func
def _reset_vehicle_basis_from_forward(
    e: int,
    p: wp.vec3,
    f_in: wp.vec3,
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
):
    """Exact reset-runtime.ts resetVehicleFromRoute basis calculation."""
    pos[e] = p
    prev_pos[e] = p
    # forward_r = (fx, -fz, fy); reverse = -forward_r
    rev = wp.vec3(-f_in[0], f_in[2], -f_in[1])
    c_r = k_cross(rev, wp.vec3(0.0, 0.0, 1.0))
    lr = wp.sqrt((c_r[0] * c_r[0] + c_r[1] * c_r[1]) + c_r[2] * c_r[2])
    rv = wp.vec3(c_r[0] / lr, c_r[1] / lr, c_r[2] / lr) if lr > 0.0 else wp.vec3(1.0, 1.0, 1.0)
    c_u = k_cross(rv, rev)
    lu = wp.sqrt((c_u[0] * c_u[0] + c_u[1] * c_u[1]) + c_u[2] * c_u[2])
    uv = wp.vec3(c_u[0] / lu, c_u[1] / lu, c_u[2] / lu) if lu > 0.0 else wp.vec3(1.0, 1.0, 1.0)
    # setBodyBasis([ {rv.x, rev.x, uv.x}, {rv.y, rev.y, uv.y}, {rv.z, rev.z, uv.z} ])
    right[e] = wp.vec3(rv[0], rv[2], -rv[1])
    fwd[e] = wp.vec3(-rev[0], -rev[2], rev[1])
    up[e] = wp.vec3(uv[0], uv[2], -uv[1])


@wp.func
def _clear_input_and_anim(
    e: int,
    held_mask: wp.array(dtype=int),
    acc_left: wp.array(dtype=int),
    acc_right: wp.array(dtype=int),
    acc_raw_drift: wp.array(dtype=int),
    acc_derived_drift: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    acc_fwd_src: wp.array(dtype=int),
    acc_rev_src: wp.array(dtype=int),
    acc_raw_steer: wp.array(dtype=int),
    anim_state: wp.array(dtype=int),
    anim_entered_at: wp.array(dtype=int),
    anim_override: wp.array(dtype=int),
    last_phys_state: wp.array(dtype=int),
    low_speed_reset_at: wp.array(dtype=int),
    team_q_len: wp.array(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    nitro: wp.array(dtype=int),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
):
    held_mask[e] = 0
    acc_left[e] = 0
    acc_right[e] = 0
    acc_raw_drift[e] = 0
    acc_derived_drift[e] = 0
    acc_drift_started[e] = 0
    acc_fwd_src[e] = 0
    acc_rev_src[e] = 0
    acc_raw_steer[e] = 0
    anim_state[e] = 0
    anim_entered_at[e] = 0
    anim_override[e] = 0
    last_phys_state[e] = 0
    low_speed_reset_at[e] = 0
    team_q_len[e] = 0
    state_drifting[e] = 0
    drift_time[e] = 0.0
    drift_dir[e] = 0
    boost_time[e] = 0.0
    nitro[e] = 0
    rail_has_frame[e] = 0
    active_rail_id[e] = 0
    rail_rel_0[e] = wp.vec3(1.0, 0.0, 0.0)
    rail_rel_1[e] = wp.vec3(0.0, 1.0, 0.0)
    rail_rel_2[e] = wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _reset_vehicle_to_practice_base(
    e: int,
    p: wp.vec3,
    f_in: wp.vec3,
    pra_gravity: wp.vec3,
    tpl_pra_num: wp.array(dtype=float),
    tpl_pra_i32: wp.array(dtype=int),
    tpl_pra_flg: wp.array(dtype=int),
    pra_speed_slots: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    special_n: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    staged_t: wp.array(dtype=wp.vec3),
    extra_f: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    ev_scale_pri: wp.array(dtype=wp.vec3),
    ev_scale_sec: wp.array(dtype=wp.vec3),
    wheel_hit: wp.array2d(dtype=int),
    wheel_comp: wp.array2d(dtype=float),
    wheel_delta: wp.array2d(dtype=float),
    wheel_norm: wp.array2d(dtype=wp.vec3),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_surf_vel: wp.array(dtype=wp.vec3),
    wheel_aux: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_rail_id: wp.array(dtype=int),
    wheel_cmd_kind: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    held_mask: wp.array(dtype=int),
    acc_left: wp.array(dtype=int),
    acc_right: wp.array(dtype=int),
    acc_raw_drift: wp.array(dtype=int),
    acc_derived_drift: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    acc_fwd_src: wp.array(dtype=int),
    acc_rev_src: wp.array(dtype=int),
    acc_raw_steer: wp.array(dtype=int),
    anim_state: wp.array(dtype=int),
    anim_entered_at: wp.array(dtype=int),
    anim_override: wp.array(dtype=int),
    last_phys_state: wp.array(dtype=int),
    low_speed_reset_at: wp.array(dtype=int),
    team_q_len: wp.array(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    nitro: wp.array(dtype=int),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
):
    _reset_vehicle_basis_from_forward(e, p, f_in, pos, prev_pos, right, fwd, up)
    vel[e] = wp.vec3(0.0, 0.0, 0.0)
    ang[e] = wp.vec3(0.0, 0.0, 0.0)
    gravity[e] = pra_gravity
    special_n[e] = wp.vec3(0.0, 0.0, 0.0)
    staged_f[e] = wp.vec3(0.0, 0.0, 0.0)
    staged_t[e] = wp.vec3(0.0, 0.0, 0.0)
    extra_f[e] = wp.vec3(0.0, 0.0, 0.0)
    vis_scale_a[e] = wp.vec3(1.0, 1.0, 1.0)
    ev_scale_pri[e] = wp.vec3(1.0, 1.0, 1.0)
    ev_scale_sec[e] = wp.vec3(1.0, 1.0, 1.0)
    for w in range(4):
        wheel_hit[w, e] = 0
        wheel_comp[w, e] = 0.5
        wheel_delta[w, e] = 0.0
        wheel_norm[w, e] = wp.vec3(0.0, 0.0, 0.0)
    wheel_avg_norm[e] = wp.vec3(0.0, 0.0, 0.0)
    wheel_surf_vel[e] = wp.vec3(0.0, 0.0, 0.0)
    wheel_aux[e] = wp.vec3(0.0, 1.0, 0.0)
    wheel_grounded[e] = 0
    wheel_obs_hit[e] = 0
    wheel_surf_code[e] = 0
    wheel_road_factor[e] = 1.0
    wheel_rail_id[e] = 0
    wheel_cmd_kind[e] = 0
    for k in range(NUM_F32_SLOTS):
        num[k, e] = tpl_pra_num[k]
    for k in range(NUM_I32_SLOTS):
        i32[k, e] = tpl_pra_i32[k]
    for k in range(NUM_FLAG_SLOTS):
        flg[k, e] = tpl_pra_flg[k]
    for k in range(4):
        speed_slots[k, e] = pra_speed_slots[k]
        speed_slot_disabled[k, e] = 0
    _clear_input_and_anim(
        e, held_mask, acc_left, acc_right, acc_raw_drift, acc_derived_drift, acc_drift_started,
        acc_fwd_src, acc_rev_src, acc_raw_steer, anim_state, anim_entered_at, anim_override,
        last_phys_state, low_speed_reset_at, team_q_len, state_drifting, drift_time, drift_dir,
        boost_time, nitro, rail_has_frame, active_rail_id, rail_rel_0, rail_rel_1, rail_rel_2,
    )


@wp.func
def _write_obs_non_lidar(
    e: int,
    cfg: RlConfig,
    tuning: VehicleTuning,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    ground_y: wp.array(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    clock_now_ms: wp.array(dtype=int),
    start_at_ms: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    rl_section: wp.array(dtype=int),
    rl_official: wp.array(dtype=int),
    rl_wall: wp.array(dtype=int),
    rl_prev_steer: wp.array(dtype=float),
    rl_prev_accel: wp.array(dtype=float),
    rl_prev_drift: wp.array(dtype=float),
    rl_prev_boost: wp.array(dtype=float),
    rl_prev_exceed: wp.array(dtype=float),
    rl_speed_kmh: wp.array(dtype=float),
    next_sec: wp.array(dtype=int),
    shortcut_pref: wp.array(dtype=int),
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    jump_hint: wp.array(dtype=float),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
    held_mask: wp.array(dtype=int),
    repress_cd: wp.array2d(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    p = pos[e]
    fv = fwd[e]
    rv = right[e]
    fh = wp.sqrt(fv[0] * fv[0] + fv[2] * fv[2])
    if fh == 0.0:
        fh = 1.0
    fx = fv[0] / fh
    fz = fv[2] / fh
    rh = wp.sqrt(rv[0] * rv[0] + rv[2] * rv[2])
    if rh == 0.0:
        rh = 1.0
    rx = rv[0] / rh
    rz = rv[2] / rh

    rl_speed_kmh[e] = num[N_CACHED_DISPLAY_KMH, e]
    lfs = num[N_LOCAL_FWD_SPEED, e]
    lrs = num[N_LOCAL_RIGHT_SPEED, e]
    gmax = wp.max(tuning.drift_max_gauge, 1.0)
    bgauge = wp.min(gmax, num[N_COMMITTED_GAUGE, e] + num[N_PENDING_GAUGE, e]) / gmax

    obs_out[e, 0] = lfs / 60.0
    obs_out[e, 1] = lrs / 20.0
    obs_out[e, 2] = vel[e][1] / 20.0
    obs_out[e, 3] = wp.clamp(ang[e][1] / 3.0, -2.0, 2.0)
    obs_out[e, 4] = fv[1] * 2.0
    obs_out[e, 5] = rv[1] * 2.0
    obs_out[e, 6] = num[N_STEERING_ANGLE, e] * 5.0
    obs_out[e, 7] = 1.0 if state_drifting[e] != 0 else 0.0
    obs_out[e, 8] = float(drift_dir[e])
    obs_out[e, 9] = wp.min(drift_time[e], 2.0) * 0.5
    obs_out[e, 10] = wp.clamp(wp.atan2(lrs, wp.abs(lfs) + 1.0e-4), -1.5, 1.5)
    obs_out[e, 11] = wp.min(bgauge, 1.5)
    obs_out[e, 12] = float(nitro[e]) * 0.5
    obs_out[e, 13] = wp.min(boost_time[e], 3.0) / 3.0

    ps = i32[I_PHYSICS_STATE, e]
    icap = tuning.inst_accel_gauge_length
    slot = i32[I_ANIMATION_SLOT, e]
    obs_out[e, 14] = 1.0 if ps == 1 else 0.0
    obs_out[e, 15] = 1.0 if rl_wall[e] != 0 else 0.0
    obs_out[e, 16] = 1.0 if ps == 2 else 0.0
    obs_out[e, 17] = 1.0 if (ps == 3 or ps == 4) else 0.0
    obs_out[e, 18] = 1.0 if ps == 10 else 0.0
    obs_out[e, 19] = 1.0 if (slot == 2 or slot == 4 or slot == 5 or slot == 6) else 0.0
    obs_out[e, 20] = (num[N_INSTANT_GAUGE, e] / icap) if icap > 0.0 else 0.0
    obs_out[e, 21] = 1.0 if flg[F_INSTANT_ACCEL_ACTIVE, e] != 0 else 0.0

    ccap = tuning.charger_use_count
    cen = 1 if (flg[F_CHARGER_ENABLED, e] != 0 and ccap > 0) else 0
    cact = 1 if (cen != 0 and flg[F_CHARGER_ACTIVE, e] != 0) else 0
    obs_out[e, 22] = 1.0 if cen != 0 else 0.0
    obs_out[e, 23] = wp.min(1.0, float(i32[I_CHARGER_PENDING, e]) / float(ccap)) if cen != 0 else 0.0
    obs_out[e, 24] = 1.0 if cact != 0 else 0.0
    cdur = float(tuning.charger_use_time) if tuning.charger_use_time > 1 else 1.0
    crem = wp.clamp(float(i32[I_CHARGER_EXPIRY_MS, e] - i32[I_CURRENT_UPDATE_MS, e]) / cdur, 0.0, 1.0) if cact != 0 else 0.0
    obs_out[e, 25] = crem
    obs_out[e, 26] = 1.0 if (rl_official[e] != 0 and (clock_now_ms[e] - start_at_ms[e]) < 100) else 0.0
    obs_out[e, 27] = rl_prev_steer[e]
    obs_out[e, 28] = rl_prev_accel[e]
    obs_out[e, 29] = rl_prev_drift[e]
    obs_out[e, 30] = rl_prev_boost[e]
    obs_out[e, 31] = rl_prev_exceed[e]

    sec = rl_section[e]
    airborne = wp.clamp((p[1] - ground_y[e]) / 5.0, 0.0, 1.0)
    obs_out[e, 32] = wp.max(airborne, jump_hint[sec])

    s = sec
    for g in range(5):
        gc = gate_out_c[s]
        gn = gate_out_n[s]
        dx = gc[0] - p[0]
        dz = gc[2] - p[2]
        base_i = 33 + g * 5
        obs_out[e, base_i + 0] = wp.clamp((dx * fx + dz * fz) / 100.0, -4.0, 4.0)
        obs_out[e, base_i + 1] = wp.clamp((dx * rx + dz * rz) / 100.0, -4.0, 4.0)
        obs_out[e, base_i + 2] = wp.clamp((gc[1] - p[1]) / 30.0, -2.0, 2.0)
        obs_out[e, base_i + 3] = gn[0] * fx + gn[2] * fz
        obs_out[e, base_i + 4] = gn[0] * rx + gn[2] * rz
        sp = shortcut_pref[s] if cfg.pro_obs != 0 else -1
        s = sp if sp >= 0 else next_sec[s]

    fc = _finish_context(
        route_sec[e], route_lap[e], route_local_d[e], cfg.laps, cfg.finish_first, finish_reg, finish_fin,
    )
    obs_out[e, 80] = fc[0]
    obs_out[e, 81] = fc[1] / 1000.0

    if cfg.pro_obs != 0:
        hm_cur = held_mask[e]
        cd_denom = float(cfg.min_repress_ticks if cfg.min_repress_ticks > 1 else 1)
        for k in range(7):
            obs_out[e, 82 + k] = 1.0 if (hm_cur & (1 << k)) != 0 else 0.0
            obs_out[e, 89 + k] = wp.min(1.0, float(repress_cd[k, e]) / cd_denom) if cfg.min_repress_ticks > 0 else 0.0
        obs_out[e, 96] = wp.clamp(num[N_DRIFT_B50, e] / 0.5, 0.0, 1.0)
        obs_out[e, 97] = wp.clamp(num[N_DRIFT_B44, e] / 0.5, 0.0, 1.0) if ps == 2 else 0.0
        obs_out[e, 98] = 1.0 if ((ps == 3 or ps == 4) and i32[I_DUAL_STATE, e] == 8) else 0.0
        nb_ms = float(tuning.normal_booster_time) if tuning.normal_booster_time > 0 else 3000.0
        if nb_ms < 1.0:
            nb_ms = 1.0
        obs_out[e, 99] = wp.clamp(1.0 - float(i32[I_STATE_REM_MS, e]) / nb_ms, 0.0, 1.0) if (ps == 3 or ps == 4) else 0.0
        obs_out[e, 100] = _along_track_speed_ms(sec, vel[e], gate_in_c, gate_out_c, gate_out_n) / 80.0
        obs_out[e, 101] = wp.clamp(num[N_TIRE_ENVELOPE, e], -2.0, 2.0)

        # Far-field gates PRO_FAR_GATE_STEPS = [6, 8, 10, 13, 16, 20, 25]
        # Note: after the 5-gate loop above, `s` is already at step 5 from `sec`!
        sf = s
        walked = int(5)
        for fg in range(7):
            target_step = 6
            if fg == 1:
                target_step = 8
            elif fg == 2:
                target_step = 10
            elif fg == 3:
                target_step = 13
            elif fg == 4:
                target_step = 16
            elif fg == 5:
                target_step = 20
            elif fg == 6:
                target_step = 25
            while walked < target_step:
                sp2 = shortcut_pref[sf]
                sf = sp2 if sp2 >= 0 else next_sec[sf]
                walked += 1
            gc2 = gate_out_c[sf]
            gn2 = gate_out_n[sf]
            dx2 = gc2[0] - p[0]
            dz2 = gc2[2] - p[2]
            bi2 = 102 + fg * 5
            obs_out[e, bi2 + 0] = wp.clamp((dx2 * fx + dz2 * fz) / 250.0, -4.0, 4.0)
            obs_out[e, bi2 + 1] = wp.clamp((dx2 * rx + dz2 * rz) / 250.0, -4.0, 4.0)
            obs_out[e, bi2 + 2] = wp.clamp((gc2[1] - p[1]) / 50.0, -2.0, 2.0)
            obs_out[e, bi2 + 3] = gn2[0] * fx + gn2[2] * fz
            obs_out[e, bi2 + 4] = gn2[0] * rx + gn2[2] * rz


@wp.func
def _write_link_obs(
    e: int,
    tuning: VehicleTuning,
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    held_mask: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    hm_cur = held_mask[e]
    for k in range(7):
        obs_out[e, 82 + k] = 1.0 if (hm_cur & (1 << k)) != 0 else 0.0
    ps = i32[I_PHYSICS_STATE, e]
    obs_out[e, 89] = wp.clamp(num[N_DRIFT_B50, e] / 0.5, 0.0, 1.0)
    obs_out[e, 90] = wp.clamp(num[N_DRIFT_B44, e] / 0.5, 0.0, 1.0) if ps == 2 else 0.0
    obs_out[e, 91] = 1.0 if ((ps == 3 or ps == 4) and i32[I_DUAL_STATE, e] == 8) else 0.0
    nb_ms = float(tuning.normal_booster_time) if tuning.normal_booster_time > 0 else 3000.0
    if nb_ms < 1.0:
        nb_ms = 1.0
    obs_out[e, 92] = wp.clamp(1.0 - float(i32[I_STATE_REM_MS, e]) / nb_ms, 0.0, 1.0) if (ps == 3 or ps == 4) else 0.0
    obs_out[e, 93] = 1.0 if acc_drift_started[e] != 0 else 0.0
    obs_out[e, 94] = 0.0
    obs_out[e, 95] = 0.0


# ---------------------------------------------------------------------------
# Kernel 1: Decode 5-head policy action + applyFinishDriftDistanceGuard
# ---------------------------------------------------------------------------

@wp.kernel
def rl_decode_actions_kernel(
    cfg: RlConfig,
    tuning: VehicleTuning,
    act_5h: wp.array2d(dtype=wp.int64),
    obs_in: wp.array2d(dtype=float),
    num: wp.array2d(dtype=float),
    rl_section: wp.array(dtype=int),
    rl_section_before: wp.array(dtype=int),
    rl_wall: wp.array(dtype=int),
    rl_ended: wp.array(dtype=int),
    active_in_decision: wp.array(dtype=int),
    keys_mask: wp.array(dtype=int),
    dec_steer: wp.array(dtype=int),
    dec_accel: wp.array(dtype=int),
    dec_drift: wp.array(dtype=int),
    dec_boost: wp.array(dtype=int),
    dec_exceed: wp.array(dtype=int),
):
    e = wp.tid()
    steer = int(act_5h[e, 0])
    accel = int(act_5h[e, 1])
    drift = int(act_5h[e, 2])
    boost = int(act_5h[e, 3])
    exceed = int(act_5h[e, 4])

    # applyFinishDriftDistanceGuard (finish-context.ts:8-19)
    if cfg.finish_drift_guard != 0 and cfg.finish_aware != 0 and obs_in[e, 80] == 1.0 and drift != 0:
        rem = wp.max(0.0, obs_in[e, 81] * 1000.0)
        kmh = wp.max(0.0, num[N_CACHED_DISPLAY_KMH, e])
        bms = float(tuning.normal_booster_time) if tuning.normal_booster_time > 0 else 0.0
        rng = (kmh / 3.6) * (bms / 1000.0)
        if rem <= rng * 0.9:
            drift = 0

    km = int(0)
    if accel == 1:
        km = km | KEY_UP
    elif accel == 2:
        km = km | KEY_DOWN
    if steer == 1 or steer == 3:
        km = km | KEY_LEFT
    if steer == 2 or steer == 3:
        km = km | KEY_RIGHT
    if drift == 1:
        km = km | KEY_DRIFT
    if boost == 1:
        km = km | KEY_BOOST
    if exceed == 1:
        km = km | KEY_EXCEED

    keys_mask[e] = km
    dec_steer[e] = steer
    dec_accel[e] = accel
    dec_drift[e] = drift
    dec_boost[e] = boost
    dec_exceed[e] = exceed
    rl_section_before[e] = rl_section[e]
    rl_wall[e] = 0
    rl_ended[e] = DONE_NONE
    active_in_decision[e] = 1


# ---------------------------------------------------------------------------
# Kernel 2a: Post-frame Coordinator Route Pass, Rescues, Repair & Follow
# ---------------------------------------------------------------------------

@wp.func
def _complete_warp_rail_landing_gpu(
    e: int,
    cfg: RlConfig,
    dest_hint: int,
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    sec_is_warpnext: wp.array(dtype=wp.uint8),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
    out_gate_final: wp.array(dtype=wp.uint8),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
) -> int:
    """Exact route-state.ts completeWarpNextRailLanding."""
    cur_s = route_sec[e]
    if int(sec_is_warpnext[cur_s]) == 0:
        return 0
    o0 = out_offsets[cur_s]
    o1 = out_offsets[cur_s + 1]
    if o1 <= o0:
        return 0
    dest = dest_hint if dest_hint >= 0 else out_target[o0]
    if int(sec_is_rail[dest]) == 0:
        return 0
    new_comp = route_comp_d[e] + sec_length[cur_s]
    cur_lap = route_lap[e]
    is_final = int(out_gate_final[o0])
    if dest == cfg.first_section or (is_final != 0 and cur_lap == cfg.laps):
        cur_lap = cur_lap + 1
    route_sec[e] = dest
    route_lap[e] = cur_lap
    route_local_d[e] = 0.0
    route_comp_d[e] = new_comp
    route_dist[e] = new_comp
    enter_rail_mode_gpu(e, num, i32, rail_rel_0, rail_rel_1, rail_rel_2)
    return 1


@wp.func
def _apply_warp_teleport_gpu(
    e: int,
    cfg: RlConfig,
    clear_motion: int,
    dest_sec: int,
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    sec_is_warpnext: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
    out_gate_final: wp.array(dtype=wp.uint8),
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    flg: wp.array2d(dtype=int),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
    warp_pending_rail: wp.array(dtype=int),
):
    """Exact warpNextDestination (route-state.ts:240-252) + placeVehicleAtCheckpoint (reset-runtime.ts:135-150)."""
    df0 = frame_offsets[dest_sec]
    df1 = frame_offsets[dest_sec + 1]
    if df1 <= df0:
        return
    rail_step = wp.float32(0.20000000298023224)
    fp = frame_pos[df0]
    ff = frame_fwd[df0]
    fu = frame_up[df0]
    px = wp.float32(fp[0] - wp.float32(ff[0] * rail_step))
    py = wp.float32(fp[1] - wp.float32(ff[1] * rail_step))
    pz = wp.float32(-wp.float32(wp.float32(-fp[2]) - wp.float32(wp.float32(-ff[2]) * rail_step)))
    dest_p = wp.vec3(px, py, pz)
    pos[e] = dest_p
    fwd[e] = ff
    up[e] = fu
    # Z-swap cross product: {x: -s.x, y: -s.z, z: s.y}
    fw_s = wp.vec3(ff[0], wp.float32(-ff[2]), ff[1])
    up_s = wp.vec3(fu[0], wp.float32(-fu[2]), fu[1])
    side = k_cross(fw_s, up_s)
    rsx = wp.float32(-side[0])
    rsy = wp.float32(-side[1])
    rsz = wp.float32(-side[2])
    right[e] = wp.vec3(rsx, rsz, wp.float32(-rsy))
    if clear_motion != 0:
        vel[e] = wp.vec3(0.0, 0.0, 0.0)
        ang[e] = wp.vec3(0.0, 0.0, 0.0)
    flg[F_PRESS_PROTECTED, e] = 0
    prev_pos[e] = dest_p
    warp_pending_rail[e] = 0
    _complete_warp_rail_landing_gpu(
        e, cfg, dest_sec, sec_length, sec_is_rail, sec_is_warpnext,
        out_offsets, out_target, out_gate_final,
        route_sec, route_lap, route_local_d, route_comp_d, route_dist,
        num, i32, rail_rel_0, rail_rel_1, rail_rel_2,
    )


@wp.kernel
def rl_post_frame_kernel(
    cfg: RlConfig,
    rail_capture_dist: float,
    warp_is_fairy: int,
    warp_out_time: int,
    pra_gravity: wp.vec3,
    tpl_pra_num: wp.array(dtype=float),
    tpl_pra_i32: wp.array(dtype=int),
    tpl_pra_flg: wp.array(dtype=int),
    pra_speed_slots: wp.array(dtype=int),
    # Route CSR
    sec_length: wp.array(dtype=float),
    sec_is_rail: wp.array(dtype=wp.uint8),
    sec_is_warpnext: wp.array(dtype=wp.uint8),
    frame_offsets: wp.array(dtype=int),
    frame_pos: wp.array(dtype=wp.vec3),
    frame_fwd: wp.array(dtype=wp.vec3),
    frame_up: wp.array(dtype=wp.vec3),
    out_offsets: wp.array(dtype=int),
    out_target: wp.array(dtype=int),
    out_gate_tris: wp.array(dtype=wp.vec3),
    out_gate_norm: wp.array(dtype=wp.vec3),
    out_gate_final: wp.array(dtype=wp.uint8),
    in_offsets: wp.array(dtype=int),
    in_target: wp.array(dtype=int),
    in_gate_tris: wp.array(dtype=wp.vec3),
    in_gate_norm: wp.array(dtype=wp.vec3),
    next_sec: wp.array(dtype=int),
    chord: wp.array(dtype=float),
    branch_metres: wp.array(dtype=float),
    branch_exit_offsets: wp.array(dtype=int),
    branch_exit_targets: wp.array(dtype=int),
    shortcut_pref: wp.array(dtype=int),
    # Sim state
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    start_at_ms: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    special_n: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    staged_t: wp.array(dtype=wp.vec3),
    extra_f: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    ev_scale_pri: wp.array(dtype=wp.vec3),
    ev_scale_sec: wp.array(dtype=wp.vec3),
    wheel_hit: wp.array2d(dtype=int),
    wheel_comp: wp.array2d(dtype=float),
    wheel_delta: wp.array2d(dtype=float),
    wheel_norm: wp.array2d(dtype=wp.vec3),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_surf_vel: wp.array(dtype=wp.vec3),
    wheel_aux: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_rail_id: wp.array(dtype=int),
    wheel_cmd_kind: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    held_mask: wp.array(dtype=int),
    repress_cd: wp.array2d(dtype=int),
    acc_left: wp.array(dtype=int),
    acc_right: wp.array(dtype=int),
    acc_raw_drift: wp.array(dtype=int),
    acc_derived_drift: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    acc_fwd_src: wp.array(dtype=int),
    acc_rev_src: wp.array(dtype=int),
    acc_raw_steer: wp.array(dtype=int),
    anim_state: wp.array(dtype=int),
    anim_entered_at: wp.array(dtype=int),
    anim_override: wp.array(dtype=int),
    last_phys_state: wp.array(dtype=int),
    low_speed_reset_at: wp.array(dtype=int),
    team_q_len: wp.array(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    nitro: wp.array(dtype=int),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    last_lap: wp.array(dtype=int),
    last_lap_at_ms: wp.array(dtype=int),
    race_ms: wp.array(dtype=int),
    rescues: wp.array(dtype=int),
    wall_hit_frame: wp.array(dtype=int),
    # RL per-frame fields
    rl_section: wp.array(dtype=int),
    rl_base: wp.array(dtype=float),
    rl_shortcut_bonus: wp.array(dtype=float),
    rl_wall: wp.array(dtype=int),
    rl_ended: wp.array(dtype=int),
    rl_race_ms: wp.array(dtype=int),
    sc_awarded_lap: wp.array2d(dtype=int),
    rescued_this_frame: wp.array(dtype=int),
    warp_phase: wp.array(dtype=int),
    warp_start_ms: wp.array(dtype=int),
    warp_dest_sec: wp.array(dtype=int),
    warp_pending_rail: wp.array(dtype=int),
    run_rl_follow: int,
):
    e = wp.tid()
    rescued_this_frame[e] = 0
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE:
        return

    # Save route & position before this frame's route pass (for repairBackwardRouteJump)
    sec_before = route_sec[e]
    lap_before = route_lap[e]
    local_before = route_local_d[e]
    comp_before = route_comp_d[e]
    dist_before = route_dist[e]
    pos_before = prev_pos[e]
    rescues_before = rescues[e]
    cur_p = pos[e]

    # 1. NormalRaceCoordinator outer route pass (route-state.ts updateRoute)
    sec = sec_before
    lap = lap_before
    comp_d = comp_before
    moved_fwd = int(0)
    trans = int(0)
    self_loop = int(0)
    warp_enter_sec = int(-1)
    max_trans = cfg.num_sections * 2

    while trans <= max_trans:
        crossed = int(0)
        o0 = out_offsets[sec]
        o1 = out_offsets[sec + 1]
        for ei in range(o0, o1):
            c_dir = route_gate_crossing_gpu(out_gate_tris, out_gate_norm, ei, pos_before, cur_p)
            hit = 1 if c_dir > 0 else 0
            tgt = out_target[ei]
            if hit == 0:
                f0 = out_offsets[tgt]
                f1 = out_offsets[tgt + 1]
                for fi in range(f0, f1):
                    if out_target[fi] == sec:
                        continue
                    if route_gate_crossing_gpu(out_gate_tris, out_gate_norm, fi, pos_before, cur_p) > 0:
                        hit = 1
                        break
            if hit == 0:
                continue
            comp_d = comp_d + sec_length[sec]
            old_rail = int(sec_is_rail[sec])
            new_rail = int(sec_is_rail[tgt])
            old_wn = int(sec_is_warpnext[sec])
            new_wn = int(sec_is_warpnext[tgt])
            if old_rail != new_rail and old_rail != 0:
                request_motion_mode_gpu(e, 1, 6, up, staged_f, num, i32)
            if tgt == cfg.first_section or (int(out_gate_final[ei]) != 0 and lap_before == cfg.laps):
                lap = lap + 1
            if old_rail != new_rail and new_rail != 0:
                enter_rail_mode_gpu(e, num, i32, rail_rel_0, rail_rel_1, rail_rel_2)
            if old_wn != new_wn and new_wn != 0 and warp_enter_sec < 0:
                warp_enter_sec = tgt
            if sec == tgt:
                self_loop = 1
            sec = tgt
            moved_fwd = 1
            crossed = 1
            break
        if crossed == 0 or self_loop != 0:
            break
        trans += 1

    if moved_fwd == 0:
        while trans <= max_trans:
            crossed = int(0)
            i0 = in_offsets[sec]
            i1 = in_offsets[sec + 1]
            for ei in range(i0, i1):
                if route_gate_crossing_gpu(in_gate_tris, in_gate_norm, ei, pos_before, cur_p) >= 0:
                    continue
                tgt = in_target[ei]
                comp_d = comp_d - sec_length[tgt]
                if sec == cfg.first_section and lap > 0:
                    lap = lap - 1
                if sec == tgt:
                    self_loop = 1
                sec = tgt
                crossed = 1
                break
            if crossed == 0 or self_loop != 0:
                break
            trans += 1

    local_d = project_section_distance_gpu(cur_p, sec, sec_length, frame_offsets, frame_pos, frame_fwd)
    dist = comp_d + local_d

    # 1b. Consume deferred fairy warpnext rail landing (normal-race-coordinator.ts:95-99)
    if warp_pending_rail[e] != 0:
        warp_pending_rail[e] = 0
        route_sec[e] = sec
        route_lap[e] = lap
        route_local_d[e] = local_d
        route_comp_d[e] = comp_d
        route_dist[e] = dist
        if _complete_warp_rail_landing_gpu(
            e, cfg, warp_dest_sec[e], sec_length, sec_is_rail, sec_is_warpnext,
            out_offsets, out_target, out_gate_final,
            route_sec, route_lap, route_local_d, route_comp_d, route_dist,
            num, i32, rail_rel_0, rail_rel_1, rail_rel_2,
        ) != 0:
            sec = route_sec[e]
            lap = route_lap[e]
            local_d = route_local_d[e]
            comp_d = route_comp_d[e]
            dist = route_dist[e]

    # 2. completeRailContactLanding when wheel touches a rail and section is non-rail
    if wheel_rail_id[e] != 0 and int(sec_is_rail[sec]) == 0:
        o0 = out_offsets[sec]
        o1 = out_offsets[sec + 1]
        best_sq = rail_capture_dist * rail_capture_dist
        sel_edge = int(-1)
        for ei in range(o0, o1):
            tgt = out_target[ei]
            if int(sec_is_rail[tgt]) == 0:
                continue
            ff0 = frame_offsets[tgt]
            ff1 = frame_offsets[tgt + 1]
            for k in range(ff0, ff1 - 1):
                st = frame_pos[k]
                sg = frame_pos[k + 1] - st
                lsq = phys_dot(sg, sg)
                fr = wp.clamp(phys_dot(cur_p - st, sg) / lsq, 0.0, 1.0) if lsq > 0.0 else 0.0
                off = cur_p - (st + sg * fr)
                dsq = phys_dot(off, off)
                if dsq < best_sq:
                    best_sq = dsq
                    sel_edge = ei
        if sel_edge >= 0:
            tgt = out_target[sel_edge]
            comp_d = comp_d + sec_length[sec]
            local_d = project_section_distance_gpu(cur_p, tgt, sec_length, frame_offsets, frame_pos, frame_fwd)
            if tgt == cfg.first_section or (int(out_gate_final[sel_edge]) != 0 and lap == cfg.laps):
                lap = lap + 1
            sec = tgt
            dist = comp_d + local_d
            enter_rail_mode_gpu(e, num, i32, rail_rel_0, rail_rel_1, rail_rel_2)

    route_sec[e] = sec
    route_lap[e] = lap
    route_local_d[e] = local_d
    route_comp_d[e] = comp_d
    route_dist[e] = dist
    prev_pos[e] = cur_p

    # 3. KartEnv.advance() checks (kartenv.ts:566-592)
    now = clock_now_ms[e]
    done = DONE_NONE
    if lap != last_lap[e]:
        if lap > last_lap[e] and last_lap[e] >= 1:
            last_lap_at_ms[e] = now
        last_lap[e] = lap
        if lap > cfg.laps:
            done = DONE_FINISHED
            race_ms[e] = now - start_at_ms[e]

    need_rescue = int(0)
    if done == DONE_NONE and cur_p[1] < -5.0:
        need_rescue = 1
    if flg[F_RAIL_RESET_REQ, e] != 0:
        flg[F_RAIL_RESET_REQ, e] = 0
        if done == DONE_NONE:
            need_rescue = 1
    if done == DONE_NONE and need_rescue == 0 and not (
        wp.isfinite(cur_p[0]) and wp.isfinite(cur_p[1]) and wp.isfinite(cur_p[2])
    ):
        done = DONE_FELL
    if flg[F_AUTO_RESET_REQ, e] != 0:
        flg[F_AUTO_RESET_REQ, e] = 0
        if done == DONE_NONE and need_rescue == 0:
            done = DONE_STUCK
    if done == DONE_NONE and need_rescue == 0:
        if flg[F_AUTO_RESET_INTERACT, e] != 0 and flg[F_FULL_PHYSICS_BYPASS, e] == 0:
            hm = held_mask[e]
            v = vel[e]
            spd_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
            if ((hm & (KEY_UP | KEY_DOWN)) != 0) and spd_sq <= 1.0:
                if low_speed_reset_at[e] == 0:
                    low_speed_reset_at[e] = now
                elif (now - low_speed_reset_at[e]) > 2000:
                    low_speed_reset_at[e] = 0
                    need_rescue = 1
            else:
                low_speed_reset_at[e] = 0
        else:
            low_speed_reset_at[e] = 0

    if need_rescue != 0 and done == DONE_NONE:
        f0 = frame_offsets[sec]
        f1 = frame_offsets[sec + 1]
        if f1 <= f0:
            done = DONE_FELL
        else:
            rp = frame_pos[f0]
            rf = frame_fwd[f0]
            was_hm = held_mask[e]
            _reset_vehicle_to_practice_base(
                e, rp, rf, pra_gravity, tpl_pra_num, tpl_pra_i32, tpl_pra_flg, pra_speed_slots,
                pos, prev_pos, vel, ang, right, fwd, up, gravity, special_n, staged_f, staged_t,
                extra_f, vis_scale_a, ev_scale_pri, ev_scale_sec,
                wheel_hit, wheel_comp, wheel_delta, wheel_norm, wheel_avg_norm, wheel_surf_vel,
                wheel_aux, wheel_grounded, wheel_obs_hit, wheel_surf_code, wheel_road_factor,
                wheel_rail_id, wheel_cmd_kind, num, i32, flg, speed_slots, speed_slot_disabled,
                held_mask, acc_left, acc_right, acc_raw_drift, acc_derived_drift, acc_drift_started,
                acc_fwd_src, acc_rev_src, acc_raw_steer, anim_state, anim_entered_at, anim_override,
                last_phys_state, low_speed_reset_at, team_q_len, state_drifting, drift_time, drift_dir,
                boost_time, nitro, rail_has_frame, active_rail_id, rail_rel_0, rail_rel_1, rail_rel_2,
            )
            warp_phase[e] = 0
            warp_start_ms[e] = 0
            warp_dest_sec[e] = -1
            warp_pending_rail[e] = 0
            if cfg.min_repress_ticks > 0:
                cd_floor = wp.max(0, cfg.min_repress_ticks - 1)
                for k in range(7):
                    if (was_hm & (1 << k)) != 0 and repress_cd[k, e] < cd_floor:
                        repress_cd[k, e] = cd_floor
            # Restore route lap/comp_d/dist (localDistance becomes 0 from warpRouteToSection, distance restored!)
            route_sec[e] = sec
            route_lap[e] = lap
            route_local_d[e] = 0.0
            route_comp_d[e] = comp_d
            route_dist[e] = dist
            i32[I_CURRENT_UPDATE_MS, e] = now
            rescues[e] = rescues[e] + 1
            rescued_this_frame[e] = 1

    # 4. repairBackwardRouteJump (kartenv.ts:596-619)
    if done == DONE_NONE and rescues[e] == rescues_before:
        if lap == lap_before and (dist_before - dist) > ROUTE_REWIND_M:
            samp = sample_route_gpu(
                sec_before, local_before, 0.0, sec_length, sec_is_rail, frame_offsets,
                frame_pos, frame_fwd, frame_up, out_offsets, out_target,
            )
            if samp.sampled != 0:
                dx = cur_p[0] - pos_before[0]
                dy = cur_p[1] - pos_before[1]
                dz = cur_p[2] - pos_before[2]
                moved = wp.sqrt(dx * dx + dy * dy + dz * dz)
                along = dx * samp.direction[0] + dy * samp.direction[1] + dz * samp.direction[2]
                lost = dist_before - dist
                if lost > ROUTE_REWIND_M and lost > (moved + 5.0) and along > 0.0:
                    ld_fix = wp.min(sec_length[sec_before], local_before + along)
                    route_sec[e] = sec_before
                    route_lap[e] = lap_before
                    route_local_d[e] = ld_fix
                    route_comp_d[e] = comp_before
                    route_dist[e] = comp_before + ld_fix
                    sec = sec_before

    # 5. WarpNextController entry & tick (driving-loop.ts:179, warp-next-controller.ts:46-144)
    if warp_enter_sec >= 0 and warp_phase[e] == 0 and done == DONE_NONE:
        wo0 = out_offsets[warp_enter_sec]
        wo1 = out_offsets[warp_enter_sec + 1]
        if wo1 > wo0:
            out0 = out_target[wo0]
            warp_start_ms[e] = now
            warp_dest_sec[e] = out0
            if warp_is_fairy != 0:
                warp_phase[e] = 6
                _apply_warp_teleport_gpu(
                    e, cfg, 0, out0,
                    sec_length, sec_is_rail, sec_is_warpnext,
                    frame_offsets, frame_pos, frame_fwd, frame_up,
                    out_offsets, out_target, out_gate_final,
                    pos, prev_pos, vel, ang, right, fwd, up, flg,
                    route_sec, route_lap, route_local_d, route_comp_d, route_dist,
                    num, i32, rail_rel_0, rail_rel_1, rail_rel_2,
                    warp_pending_rail,
                )
                # NormalRaceCoordinator consumes pendingWarpNextRailLanding on the same tick
                sec = route_sec[e]
                lap = route_lap[e]
                local_d = route_local_d[e]
                comp_d = route_comp_d[e]
                dist = route_dist[e]
            else:
                warp_phase[e] = 1
                flg[F_AUTO_RESET_INTERACT, e] = 0
                flg[F_INTERACTION_ACTIVE, e] = 0
                flg[F_PRESS_PROTECTED, e] = 1

    wp_phase = warp_phase[e]
    if wp_phase != 0 and done == DONE_NONE:
        wp_elapsed = now - warp_start_ms[e]
        if wp_phase == 6:
            if wp_elapsed > warp_out_time:
                warp_phase[e] = 0
                warp_start_ms[e] = 0
                warp_dest_sec[e] = -1
        elif wp_phase == 1:
            if wp_elapsed >= 500:
                warp_phase[e] = 2
        elif wp_phase == 2:
            if wp_elapsed >= 2500:
                warp_phase[e] = 3
        elif wp_phase == 3:
            if wp_elapsed >= 3000:
                warp_phase[e] = 4
                w_dest = warp_dest_sec[e]
                if w_dest < 0:
                    wo0 = out_offsets[sec]
                    wo1 = out_offsets[sec + 1]
                    if wo1 > wo0:
                        w_dest = out_target[wo0]
                if w_dest >= 0:
                    _apply_warp_teleport_gpu(
                        e, cfg, 1, w_dest,
                        sec_length, sec_is_rail, sec_is_warpnext,
                        frame_offsets, frame_pos, frame_fwd, frame_up,
                        out_offsets, out_target, out_gate_final,
                        pos, prev_pos, vel, ang, right, fwd, up, flg,
                        route_sec, route_lap, route_local_d, route_comp_d, route_dist,
                        num, i32, rail_rel_0, rail_rel_1, rail_rel_2,
                        warp_pending_rail,
                    )
                    sec = route_sec[e]
                    lap = route_lap[e]
                    local_d = route_local_d[e]
                    comp_d = route_comp_d[e]
                    dist = route_dist[e]
        elif wp_phase == 4:
            if wp_elapsed >= 4000:
                warp_phase[e] = 5
                flg[F_AUTO_RESET_INTERACT, e] = 1
                flg[F_INTERACTION_ACTIVE, e] = 1
                flg[F_FULL_PHYSICS_BYPASS, e] = 0
        elif wp_phase == 5:
            if wp_elapsed >= 4375:
                warp_phase[e] = 0
                warp_start_ms[e] = 0
                warp_dest_sec[e] = -1

    done_code[e] = done
    if run_rl_follow != 0:
        if wall_hit_frame[e] != 0:
            rl_wall[e] = 1
        # RlEnv.follow() (kartrl.ts:372-400)
        from_s = rl_section[e]
        if sec != from_s:
            if cfg.equal_branches != 0:
                dm = _path_metres_gpu(from_s, sec, branch_exit_offsets, branch_exit_targets, branch_metres)
                if dm >= 0.0:
                    rl_base[e] = rl_base[e] + dm
                else:
                    dm_rev = _path_metres_gpu(sec, from_s, branch_exit_offsets, branch_exit_targets, branch_metres)
                    if dm_rev >= 0.0:
                        rl_base[e] = rl_base[e] - dm_rev
            else:
                dm = _path_metres_gpu(from_s, sec, out_offsets, out_target, chord)
                if dm >= 0.0:
                    rl_base[e] = rl_base[e] + dm
                else:
                    dm_rev = _path_metres_gpu(sec, from_s, out_offsets, out_target, chord)
                    if dm_rev >= 0.0:
                        rl_base[e] = rl_base[e] - dm_rev

            pref = shortcut_pref[from_s]
            if pref >= 0 and sc_awarded_lap[e, from_s] != lap:
                sc_awarded_lap[e, from_s] = lap
                if pref == sec:
                    if cfg.shortcut_reward != 0.0:
                        rl_shortcut_bonus[e] = rl_shortcut_bonus[e] + REWARD_PER_M * cfg.shortcut_reward
                elif cfg.shortcut_penalty != 0.0:
                    rl_shortcut_bonus[e] = rl_shortcut_bonus[e] - REWARD_PER_M * cfg.shortcut_penalty
            rl_section[e] = sec

        if done != DONE_NONE:
            rl_ended[e] = done
            rl_race_ms[e] = race_ms[e]
            active_in_decision[e] = 0


# ---------------------------------------------------------------------------
# Kernel 2b: Moving Obstacles Post-Frame Step & Render (only when n_anim > 0)
# ---------------------------------------------------------------------------

@wp.kernel
def rl_obstacles_post_frame_kernel(
    num_anim: int,
    num_nodes: int,
    n_obs_tris: int,
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    rescued_this_frame: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    anim_node_offset: wp.array(dtype=int),
    anim_node_count: wp.array(dtype=int),
    anim_mesh_start: wp.array(dtype=int),
    anim_mesh_count: wp.array(dtype=int),
    obs_mesh_tri_off: wp.array(dtype=int),
    obs_mesh_tri_cnt: wp.array(dtype=int),
    obs_mesh_node_idx: wp.array(dtype=int),
    obs_local_verts: wp.array(dtype=wp.vec3),
    node_parent: wp.array(dtype=int),
    node_base_pos: wp.array(dtype=wp.vec3),
    node_base_scale: wp.array(dtype=wp.vec3),
    node_base_basis: wp.array2d(dtype=float),
    node_has_prs: wp.array(dtype=int),
    node_prs_phase: wp.array(dtype=wp.uint32),
    node_prs_freq: wp.array(dtype=float),
    node_prs_cycle: wp.array(dtype=int),
    prs_pos_desc: wp.array2d(dtype=int),
    prs_scl_desc: wp.array2d(dtype=int),
    prs_rot_kind: wp.array(dtype=int),
    prs_rot_range: wp.array2d(dtype=int),
    prs_rot_q_desc: wp.array2d(dtype=int),
    prs_rot_e_desc: wp.array2d(dtype=int),
    prs_vec3_times: wp.array(dtype=int),
    prs_vec3_vals: wp.array(dtype=wp.vec3),
    prs_quat_times: wp.array(dtype=int),
    prs_quat_vals: wp.array(dtype=wp.vec4),
    prs_sc_times: wp.array(dtype=int),
    prs_sc_vals: wp.array(dtype=float),
    prs_sc_in: wp.array(dtype=float),
    prs_sc_out: wp.array(dtype=float),
    obs_node_mat: wp.array3d(dtype=float),
    obs_prs_anchor: wp.array2d(dtype=int),
    obs_prs_prev_cycle: wp.array2d(dtype=int),
    obs_prs_rev_half: wp.array2d(dtype=int),
    obs_anim_paired: wp.array2d(dtype=int),
    obs_anim_last_ms: wp.array2d(dtype=int),
    obs_anim_reg_center: wp.array2d(dtype=wp.vec3),
    obs_anim_radius: wp.array2d(dtype=float),
    obs_has_prev: wp.array2d(dtype=int),
    obs_cur_mat: wp.array3d(dtype=float),
    obs_prev_center: wp.array2d(dtype=wp.vec3),
    obs_cur_norm: wp.array2d(dtype=wp.vec3),
    obs_cur_motion: wp.array2d(dtype=wp.vec3),
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    obs_snap_mat: wp.array3d(dtype=float),
    obs_snap_inv_mat: wp.array3d(dtype=float),
    obs_snap_norm: wp.array2d(dtype=wp.vec3),
    obs_snap_motion: wp.array2d(dtype=wp.vec3),
    tpl_pra_obs_node_mat: wp.array2d(dtype=float),
    tpl_pra_obs_prs_anchor: wp.array(dtype=int),
    tpl_pra_obs_prs_prev_cycle: wp.array(dtype=int),
    tpl_pra_obs_prs_rev_half: wp.array(dtype=int),
    n_mr_tris: int,
    mr_tri_node_idx: wp.array(dtype=int),
    mr_local_verts: wp.array2d(dtype=wp.vec3),
    mr_cur_verts: wp.array3d(dtype=wp.vec3),
    mr_cur_norm: wp.array2d(dtype=wp.vec3),
    mr_cur_vel: wp.array2d(dtype=wp.vec3),
    mr_prev_ctr: wp.array2d(dtype=wp.vec3),
    mr_last_ms: wp.array(dtype=int),
    tpl_pra_mr_cur_verts: wp.array2d(dtype=wp.vec3),
    tpl_pra_mr_cur_norm: wp.array(dtype=wp.vec3),
    tpl_pra_mr_cur_vel: wp.array(dtype=wp.vec3),
    tpl_pra_mr_prev_ctr: wp.array(dtype=wp.vec3),
    tpl_pra_mr_last_ms: wp.array(dtype=int),
    n_events: int,
    ev_tri_offset: wp.array(dtype=int),
    ev_tri_count: wp.array(dtype=int),
    ev_mpt_offset: wp.array(dtype=int),
    ev_mpt_count: wp.array(dtype=int),
    ev_tri_node_idx: wp.array(dtype=int),
    ev_tri_local: wp.array2d(dtype=wp.vec3),
    ev_mpt_node_idx: wp.array(dtype=int),
    ev_mpt_local: wp.array(dtype=wp.vec3),
    ev_armed: wp.array2d(dtype=int),
    ev_rearm_anchor: wp.array2d(dtype=int),
    ev_residue_since: wp.array2d(dtype=int),
    ev_last_ms: wp.array2d(dtype=int),
    ev_center: wp.array2d(dtype=wp.vec3),
    ev_radius: wp.array2d(dtype=float),
    ev_active_cnt: wp.array(dtype=int),
    ev_active_ids: wp.array2d(dtype=int),
    ev_cached_pos: wp.array(dtype=wp.vec3),
    ev_has_cached: wp.array(dtype=int),
    ev_tri_verts: wp.array3d(dtype=wp.vec3),
):
    e = wp.tid()
    if active_in_decision[e] == 0:
        return
    if rescued_this_frame[e] != 0:
        # resetFromCurrentSection calls resetAt -> obstacles.reset(10016), movingSurface.rebase()
        for nd in range(num_nodes):
            obs_prs_anchor[e, nd] = tpl_pra_obs_prs_anchor[nd]
            obs_prs_prev_cycle[e, nd] = tpl_pra_obs_prs_prev_cycle[nd]
            obs_prs_rev_half[e, nd] = tpl_pra_obs_prs_rev_half[nd]
            for k in range(16):
                obs_node_mat[e, nd, k] = tpl_pra_obs_node_mat[nd, k]
        if num_anim > 0:
            for a in range(num_anim):
                obs_anim_paired[e, a] = 0
                obs_anim_last_ms[e, a] = 0
                obs_has_prev[e, a] = 0
            obs_active_count[e] = 0
        if n_mr_tris > 0:
            for t in range(n_mr_tris):
                mr_cur_verts[e, t, 0] = tpl_pra_mr_cur_verts[t, 0]
                mr_cur_verts[e, t, 1] = tpl_pra_mr_cur_verts[t, 1]
                mr_cur_verts[e, t, 2] = tpl_pra_mr_cur_verts[t, 2]
                mr_cur_norm[e, t] = tpl_pra_mr_cur_norm[t]
                mr_cur_vel[e, t] = tpl_pra_mr_cur_vel[t]
                mr_prev_ctr[e, t] = tpl_pra_mr_prev_ctr[t]
            mr_last_ms[e] = tpl_pra_mr_last_ms[0]
        if n_events > 0:
            reset_events_for_env(
                e, n_events, ev_armed, ev_rearm_anchor, ev_residue_since,
                ev_last_ms, ev_center, ev_radius, ev_active_cnt, ev_has_cached,
            )
        return
    if done_code[e] != DONE_NONE:
        return

    now = clock_now_ms[e]
    if num_anim > 0:
        step_obstacles_post_kart(
            e, now, pos[e], num_anim,
            anim_node_offset, anim_node_count, anim_mesh_start, anim_mesh_count,
            obs_mesh_tri_off, obs_mesh_tri_cnt, obs_mesh_node_idx, obs_local_verts,
            obs_node_mat, obs_anim_paired, obs_anim_last_ms, obs_anim_reg_center, obs_anim_radius,
            obs_has_prev, obs_cur_mat, obs_prev_center, obs_cur_norm, obs_cur_motion,
            obs_active_count, obs_active_anim, obs_snap_mat, obs_snap_inv_mat,
            obs_snap_norm, obs_snap_motion,
        )
    if n_events > 0:
        step_events_post_kart(
            e, now, pos[e], n_events,
            ev_tri_offset, ev_tri_count, ev_mpt_offset, ev_mpt_count,
            ev_tri_node_idx, ev_tri_local, ev_mpt_node_idx, ev_mpt_local,
            obs_node_mat, ev_armed, ev_rearm_anchor, ev_residue_since,
            ev_last_ms, ev_center, ev_radius, ev_active_cnt, ev_active_ids,
            ev_cached_pos, ev_has_cached, ev_tri_verts,
        )
    # MovingTrackSurface.update(now) runs pre-substep via rl_mr_pre_step_kernel
    # (matching Node kartenv.ts:1055-1059); only render_obstacles_for_env runs post-frame.
    render_obstacles_for_env(
        e, now, num_nodes,
        node_parent, node_base_pos, node_base_scale, node_base_basis,
        node_has_prs, node_prs_phase, node_prs_freq, node_prs_cycle,
        prs_pos_desc, prs_scl_desc, prs_rot_kind, prs_rot_range, prs_rot_q_desc, prs_rot_e_desc,
        prs_vec3_times, prs_vec3_vals, prs_quat_times, prs_quat_vals,
        prs_sc_times, prs_sc_vals, prs_sc_in, prs_sc_out,
        obs_prs_anchor, obs_prs_prev_cycle, obs_prs_rev_half, obs_node_mat,
    )


# ---------------------------------------------------------------------------
# Kernel 3: Decision End — Reward, Termination, 82-dim Obs, Stats & Reset Mask
# ---------------------------------------------------------------------------

@wp.kernel
def _zero_reset_count_kernel(reset_count: wp.array(dtype=int)):
    if wp.tid() == 0:
        reset_count[0] = 0


@wp.kernel
def rl_decision_end_and_obs_kernel(
    write_tail: int,
    reset_queue_cap: int,
    cfg: RlConfig,
    tuning: VehicleTuning,
    # Route tables
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_in_n: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    next_sec: wp.array(dtype=int),
    shortcut_pref: wp.array(dtype=int),
    chord: wp.array(dtype=float),
    branch_metres: wp.array(dtype=float),
    sec_dist: wp.array(dtype=float),
    jump_hint: wp.array(dtype=float),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
    # KSV ref tables
    ksv_times: wp.array(dtype=float),
    ksv_progress: wp.array(dtype=float),
    ksv_line_prog: wp.array(dtype=float),
    ksv_line_x: wp.array(dtype=float),
    ksv_line_z: wp.array(dtype=float),
    ksv_gap_lo: wp.array(dtype=float),
    ksv_gap_hi: wp.array(dtype=float),
    # Sim state
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    below_frac: wp.array(dtype=float),
    ground_y: wp.array(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    clock_now_ms: wp.array(dtype=int),
    start_at_ms: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    rescues: wp.array(dtype=int),
    held_mask: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    repress_cd: wp.array2d(dtype=int),
    # RL state
    dec_steer: wp.array(dtype=int),
    dec_accel: wp.array(dtype=int),
    dec_drift: wp.array(dtype=int),
    dec_boost: wp.array(dtype=int),
    dec_exceed: wp.array(dtype=int),
    rl_section: wp.array(dtype=int),
    rl_section_before: wp.array(dtype=int),
    rl_steps: wp.array(dtype=int),
    rl_outcome: wp.array(dtype=int),
    rl_official: wp.array(dtype=int),
    rl_wall: wp.array(dtype=int),
    rl_ended: wp.array(dtype=int),
    rl_race_ms: wp.array(dtype=int),
    rl_best_step: wp.array(dtype=int),
    rl_missing_ground: wp.array(dtype=int),
    rl_rescues_seen: wp.array(dtype=int),
    rl_rescues: wp.array(dtype=int),
    rl_rescue_grace: wp.array(dtype=int),
    rl_guard_lap: wp.array(dtype=int),
    rl_creep_step: wp.array(dtype=int),
    rl_last_race_ms: wp.array(dtype=int),
    rl_boosters: wp.array(dtype=int),
    rl_mini_boost_act: wp.array(dtype=int),
    rl_exceeding: wp.array(dtype=int),
    rl_prev_steer: wp.array(dtype=float),
    rl_prev_accel: wp.array(dtype=float),
    rl_prev_drift: wp.array(dtype=float),
    rl_prev_boost: wp.array(dtype=float),
    rl_prev_exceed: wp.array(dtype=float),
    rl_base: wp.array(dtype=float),
    rl_potential: wp.array(dtype=float),
    rl_start: wp.array(dtype=float),
    rl_best: wp.array(dtype=float),
    rl_progress: wp.array(dtype=float),
    rl_speed_kmh: wp.array(dtype=float),
    rl_last_route_dist: wp.array(dtype=float),
    rl_best_dist: wp.array(dtype=float),
    rl_creep_progress: wp.array(dtype=float),
    rl_gauge: wp.array(dtype=float),
    rl_shortcut_bonus: wp.array(dtype=float),
    exc_active: wp.array(dtype=int),
    exc_win: wp.array(dtype=int),
    exc_cd: wp.array(dtype=int),
    exc_start_kmh: wp.array(dtype=float),
    exc_peak_kmh: wp.array(dtype=float),
    ksv_anchor_ms: wp.array(dtype=float),
    ksv_anchor_race_ms: wp.array(dtype=float),
    dyn_weights: wp.array(dtype=float),
    rl_shaping_pot: wp.array(dtype=float),
    rl_link_step: wp.array(dtype=int),
    rl_link_count: wp.array(dtype=int),
    # Custom shortcut spawn & early-fail arrays (1-elem sentinels when disabled)
    sc_target_sec: wp.array(dtype=int),
    sc_target_pos: wp.array(dtype=wp.vec3),
    sc_target_radius_sq: wp.array(dtype=float),
    sc_deadline_dec: wp.array(dtype=int),
    sc_early_fail: wp.array(dtype=int),
    rl_is_custom_sc: wp.array(dtype=int),
    rl_sc_entry: wp.array(dtype=int),
    rl_sc_steps: wp.array(dtype=int),
    rl_sc_passed: wp.array(dtype=int),
    rl_sc_dist: wp.array(dtype=float),
    # Outputs
    obs_out: wp.array2d(dtype=float),
    final_obs_out: wp.array2d(dtype=float),
    rew_out: wp.array(dtype=float),
    done_out: wp.array(dtype=int),
    tail_out: wp.array2d(dtype=float),
    reset_mask: wp.array(dtype=int),
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    stat_ep_count: wp.array(dtype=int),
    stat_outcomes: wp.array(dtype=int),
    stat_ep_m_sum: wp.array(dtype=float),
    stat_ep_s_sum: wp.array(dtype=float),
    stat_ep_links_sum: wp.array(dtype=float),
    stat_sc_episodes: wp.array(dtype=int),
    stat_sc_passed: wp.array(dtype=int),
    stat_sc_early_fail: wp.array(dtype=int),
):
    e = wp.tid()
    steps = rl_steps[e] + 1
    rl_steps[e] = steps

    # Update prev action observations (action-space.ts steerObservation)
    st = dec_steer[e]
    pst = rl_prev_steer[e]
    nst = float(0.0)
    if st != 3:
        nst = -1.0 if st == 1 else (1.0 if st == 2 else 0.0)
    else:
        nst = -2.0 if pst == 1.0 else (pst if wp.abs(pst) == 2.0 else 2.0)
    rl_prev_steer[e] = nst
    ac = dec_accel[e]
    rl_prev_accel[e] = 1.0 if ac == 1 else (-1.0 if ac == 2 else 0.0)
    rl_prev_drift[e] = float(dec_drift[e])
    rl_prev_boost[e] = float(dec_boost[e])
    rl_prev_exceed[e] = float(dec_exceed[e])

    sec = rl_section[e]
    p = pos[e]
    pot = rl_base[e] + _local_potential(
        sec, p, cfg.equal_branches, gate_in_c, gate_in_n, gate_out_c, gate_out_n, chord, branch_metres,
    )

    rescued = int(0)
    r_tot = rescues[e]
    if r_tot > rl_rescues_seen[e]:
        rescued = r_tot - rl_rescues_seen[e]
        rl_rescues_seen[e] = r_tot
        rl_rescues[e] = rl_rescues[e] + rescued

    rdist = route_dist[e]
    rlap = route_lap[e]
    rprog = rdist
    if rl_official[e] == 0:
        sb = sec_dist[sec]
        if wp.isfinite(sb):
            rprog = sb + route_local_d[e] + float(wp.max(0, rlap - 1)) * cfg.lap_distance
        else:
            rprog = KSV_NAN_SENTINEL

    rms = clock_now_ms[e] - start_at_ms[e]
    wall = rl_wall[e]
    sec_b = rl_section_before[e]
    local_wall = 0
    if wall != 0 and cfg.local_sec_start >= 0 and cfg.local_sec_end >= cfg.local_sec_start:
        if (sec_b >= cfg.local_sec_start and sec_b <= cfg.local_sec_end) or (sec >= cfg.local_sec_start and sec <= cfg.local_sec_end):
            local_wall = 1
    wpen = (cfg.wall_penalty + (cfg.local_wall_penalty if local_wall != 0 else 0.0)) * (float(cfg.repeat) / PENALTY_TICKS)
    prog_delta = pot - rl_potential[e]
    if (
        cfg.shortcut_target_progress != 0
        and rl_official[e] == 0
        and rl_is_custom_sc[e] != 0
        and rl_sc_passed[e] == 0
    ):
        sc_idx_p = rl_sc_entry[e]
        if sc_target_radius_sq[sc_idx_p] > 0.0:
            tp_p = sc_target_pos[sc_idx_p]
            pdx = p[0] - tp_p[0]
            pdy = p[1] - tp_p[1]
            pdz = p[2] - tp_p[2]
            d_now = wp.sqrt(pdx * pdx + pdy * pdy + pdz * pdz)
            prog_delta = rl_sc_dist[e] - d_now
            rl_sc_dist[e] = d_now
    reward = REWARD_PER_M * prog_delta - (REWARD_PER_M * wpen if wall != 0 else 0.0)

    if rescued != 0:
        reward = reward - REWARD_PER_M * RESCUE_PENALTY_M * float(rescued)
        rl_best[e] = pot
        rl_best_step[e] = steps
        rl_best_dist[e] = rdist
        rl_rescue_grace[e] = 3
        rl_creep_step[e] = steps

    # advanceReverseGuard (reverse-guard.ts)
    bdist = rl_best_dist[e]
    rgrace = rl_rescue_grace[e]
    glap = rl_guard_lap[e]
    if rescued != 0:
        bdist = rdist
        rgrace = 3
    lap_chg = 1 if rlap != glap else 0
    if lap_chg != 0:
        bdist = rdist
    if rgrace > 0:
        rgrace -= 1
        bdist = rdist
    elif lap_chg == 0 and rdist > bdist:
        bdist = rdist
    reversed_flag = 1 if (lap_chg == 0 and rgrace == 0 and rdist < (bdist - REVERSE_LIMIT_M)) else 0
    rl_best_dist[e] = bdist
    rl_rescue_grace[e] = rgrace
    if lap_chg != 0:
        rl_guard_lap[e] = rlap

    kmh_before = rl_speed_kmh[e]
    kmh_after = num[N_CACHED_DISPLAY_KMH, e]
    if wall != 0 and cfg.wall_speed_penalty != 0.0:
        reward = reward - REWARD_PER_M * cfg.wall_speed_penalty * wp.max(0.0, kmh_before - kmh_after)

    # Optional KSV reference pace & line rewards (kartrl.ts:473-524)
    if cfg.has_ksv_ref != 0:
        cap = float(cfg.repeat) * 0.016 * 120.0
        ai_delta = wp.clamp(rdist - rl_last_route_dist[e], -cap, cap)
        if cfg.ksv_time_reward != 0.0 and rl_official[e] == 0 and ksv_anchor_ms[e] <= KSV_NAN_SENTINEL * 0.5:
            if ai_delta > 0.0 and kmh_after >= 50.0 and rprog >= 0.0 and rprog <= cfg.ksv_finish_progress:
                ksv_anchor_ms[e] = _ksv_first_time_at(rprog, cfg.ksv_finish_progress, cfg.ksv_n_samples, ksv_times, ksv_progress)
                ksv_anchor_race_ms[e] = float(rms)
        if cfg.ksv_time_reward != 0.0 and (rl_official[e] != 0 or (ksv_anchor_ms[e] > KSV_NAN_SENTINEL * 0.5 and ksv_anchor_ms[e] < KSV_INF_SENTINEL * 0.5)):
            t_cur = float(rms) if rl_official[e] != 0 else (ksv_anchor_ms[e] + float(rms) - ksv_anchor_race_ms[e])
            t_prev = float(rl_last_race_ms[e]) if rl_official[e] != 0 else (ksv_anchor_ms[e] + float(rl_last_race_ms[e]) - ksv_anchor_race_ms[e])
            raw_d = _ksv_progress_at(t_cur, cfg.ksv_time_ms, cfg.ksv_finish_progress, cfg.ksv_finish_speed, cfg.ksv_n_samples, ksv_times, ksv_progress) - _ksv_progress_at(t_prev, cfg.ksv_time_ms, cfg.ksv_finish_progress, cfg.ksv_finish_speed, cfg.ksv_n_samples, ksv_times, ksv_progress)
            ref_d = wp.clamp(raw_d, -cap, cap)
            reward = reward + REWARD_PER_M * cfg.ksv_time_reward * (ai_delta - ref_d)
        if cfg.ksv_route_reward != 0.0 and ai_delta > 0.0 and rprog >= 0.0 and rprog <= cfg.ksv_finish_progress:
            dist_ln = _ksv_distance_near(
                rprog, p[0], p[2], 10.0, cfg.ksv_finish_progress,
                cfg.ksv_n_line, cfg.ksv_n_gaps, ksv_line_prog, ksv_line_x, ksv_line_z, ksv_gap_lo, ksv_gap_hi,
            )
            if dist_ln < KSV_INF_SENTINEL * 0.5:
                closeness = 2.0 * wp.exp(-(dist_ln * dist_ln) / 32.0) - 1.0
                reward = reward + REWARD_PER_M * cfg.ksv_route_reward * ai_delta * closeness

    # Gauge reward (live-annealable via dyn_weights[0]; disabled inside custom shortcut-start practice)
    gmax = wp.max(tuning.drift_max_gauge, 1.0)
    g_now = wp.min(1.0, wp.min(gmax, num[N_COMMITTED_GAUGE, e] + num[N_PENDING_GAUGE, e]) / gmax)
    b_now = nitro[e]
    gauge_r = dyn_weights[0]
    if gauge_r != 0.0 and (rl_official[e] != 0 or rl_is_custom_sc[e] == 0):
        reward = reward + REWARD_PER_M * gauge_r * ((g_now - rl_gauge[e]) + float(wp.max(0, b_now - rl_boosters[e])))
    rl_gauge[e] = g_now
    rl_boosters[e] = b_now

    # Mini-boost reward
    mb = 1 if i32[I_PHYSICS_STATE, e] == 2 else 0
    if cfg.mini_boost_reward != 0.0 and mb != 0 and rl_mini_boost_act[e] == 0:
        reward = reward + REWARD_PER_M * cfg.mini_boost_reward
    rl_mini_boost_act[e] = mb

    # Link-drift reward (live-annealable via dyn_weights[4], speed-gated; clear unconditionally for sparse reset queue)
    link_r = dyn_weights[4]
    if link_r != 0.0 and rl_link_step[e] != 0 and wall == 0 and kmh_after >= cfg.link_min_kmh:
        reward = reward + REWARD_PER_M * link_r
    rl_link_step[e] = 0

    # ExceedRewardTracker (exceed-reward.ts)
    ex_now = 1 if flg[F_INSTANT_ACCEL_ACTIVE, e] != 0 else 0
    ew = exc_win[e]
    ec = exc_cd[e]
    if ex_now != 0 and exc_active[e] == 0 and ec == 0:
        ew = cfg.exc_window_steps
        ec = cfg.exc_cooldown_steps
        exc_start_kmh[e] = kmh_before
        exc_peak_kmh[e] = kmh_after
    elif ew > 0:
        exc_peak_kmh[e] = wp.max(exc_peak_kmh[e], kmh_after)
    if ec > 0:
        ec -= 1
    if ew > 0:
        ew -= 1
    if ew == 0 and exc_peak_kmh[e] > 0.0:
        gain = wp.min(80.0, wp.max(0.0, exc_peak_kmh[e] - exc_start_kmh[e] - 8.0))
        reward = reward + REWARD_PER_M * cfg.low_speed_exceed_reward * gain
        exc_peak_kmh[e] = 0.0
    exc_win[e] = ew
    exc_cd[e] = ec
    exc_active[e] = ex_now
    rl_exceeding[e] = ex_now

    reward = reward + rl_shortcut_bonus[e]
    rl_shortcut_bonus[e] = 0.0
    rl_potential[e] = pot
    rl_last_route_dist[e] = rdist
    rl_last_race_ms[e] = rms
    prog = pot - rl_start[e]
    rl_progress[e] = prog
    if rescued != 0:
        rl_creep_progress[e] = prog
    creeped = 1 if ((steps - rl_creep_step[e]) >= cfg.creep_decisions and (prog - rl_creep_progress[e]) < CREEP_MIN_M) else 0
    if (steps - rl_creep_step[e]) >= cfg.creep_decisions:
        rl_creep_step[e] = steps
        rl_creep_progress[e] = prog
    if pot > rl_best[e] + 1.0:
        rl_best[e] = pot
        rl_best_step[e] = steps

    # Write 0..57, 80..81 (& 82..95 when link_obs, or 82..136 when pro_obs) into obs_out (58..79 already filled by RayGrid lidar)
    _write_obs_non_lidar(
        e, cfg, tuning, pos, vel, ang, right, fwd, ground_y, num, i32, flg,
        state_drifting, drift_time, drift_dir, nitro, boost_time, clock_now_ms, start_at_ms,
        route_sec, route_lap, route_local_d, rl_section, rl_official, rl_wall,
        rl_prev_steer, rl_prev_accel, rl_prev_drift, rl_prev_boost, rl_prev_exceed, rl_speed_kmh,
        next_sec, shortcut_pref, gate_in_c, gate_out_c, gate_out_n,
        jump_hint, finish_reg, finish_fin, held_mask, repress_cd, obs_out,
    )
    if cfg.link_obs != 0:
        _write_link_obs(e, tuning, num, i32, held_mask, acc_drift_started, obs_out)

    mg = 0 if below_frac[e] <= 1.0 else (rl_missing_ground[e] + 1)
    rl_missing_ground[e] = mg

    ended = rl_ended[e]

    # Practice-only custom shortcut target tracking & early-fail check (Priority 3)
    sc_active = int(0)
    sc_ef_hit = int(0)
    if rl_official[e] == 0 and rl_is_custom_sc[e] != 0:
        sc_active = 1
        sc_idx = rl_sc_entry[e]
        sc_steps_now = rl_sc_steps[e] + 1
        rl_sc_steps[e] = sc_steps_now
        sc_pass = rl_sc_passed[e]
        if sc_pass == 0:
            t_sec = sc_target_sec[sc_idx]
            if t_sec >= 0 and sec == t_sec:
                sc_pass = 1
            else:
                t_rsq = sc_target_radius_sq[sc_idx]
                if t_rsq > 0.0:
                    tp = sc_target_pos[sc_idx]
                    dx = p[0] - tp[0]
                    dy = p[1] - tp[1]
                    dz = p[2] - tp[2]
                    if (dx * dx + dy * dy + dz * dz) <= t_rsq:
                        sc_pass = 1
            if sc_pass != 0:
                rl_sc_passed[e] = 1
        if sc_pass == 0 and sc_early_fail[sc_idx] != 0:
            dl = sc_deadline_dec[sc_idx]
            if rescued != 0 or ended == DONE_FELL or mg > cfg.missing_ground_decisions or (dl > 0 and sc_steps_now >= dl):
                sc_ef_hit = 1

    # 6-outcome termination priority (kartrl.ts:624-648)
    outcome = OUT_RUNNING
    done = int(0)
    step_limit = cfg.official_max_steps if rl_official[e] != 0 else cfg.max_steps
    if ended == DONE_FINISHED:
        outcome = OUT_FINISHED
        done = 1
    elif ended == DONE_FELL or mg > cfg.missing_ground_decisions:
        outcome = OUT_FELL
        reward = reward - FALL_PENALTY
        done = 1
    elif rescued != 0 and rl_rescues[e] >= RESCUE_LIMIT:
        outcome = OUT_FELL
        reward = reward - FALL_PENALTY
        done = 1
    elif reversed_flag != 0:
        outcome = OUT_STUCK
        reward = reward - STALL_PENALTY
        done = 1
    elif ended == DONE_STUCK:
        outcome = OUT_STUCK
        reward = reward - STALL_PENALTY
        done = 1
    elif (steps - rl_best_step[e]) > cfg.stall_decisions:
        outcome = OUT_NO_PROGRESS
        reward = reward - STALL_PENALTY
        done = 1
    elif creeped != 0:
        outcome = OUT_NO_PROGRESS
        reward = reward - STALL_PENALTY
        done = 1
    elif sc_ef_hit != 0:
        # Practice-only early failure termination: keep standard reward/rescue penalty without extra distortion
        outcome = OUT_FELL if rescued != 0 else OUT_NO_PROGRESS
        done = 1
    elif steps >= step_limit:
        outcome = OUT_TRUNCATED
        done = 2

    # Pro time penalty & PBRS kinetic/nitro shaping (kartrl.ts:649-664)
    time_p = dyn_weights[1]
    if time_p != 0.0:
        reward = reward - REWARD_PER_M * time_p * float(cfg.repeat) * 0.016
    kin_w = dyn_weights[2]
    nit_w = dyn_weights[3]
    if kin_w != 0.0 or nit_w != 0.0:
        next_phi = _compute_shaping_potential(
            e, kin_w, nit_w, cfg, tuning, sec, vel[e], num, i32, nitro, boost_time,
            route_sec[e], route_lap[e], route_local_d[e],
            gate_in_c, gate_out_c, gate_out_n, finish_reg, finish_fin,
        )
        if rescued != 0:
            rl_shaping_pot[e] = next_phi
        elif done == 1 and outcome != OUT_FINISHED:
            reward = reward + REWARD_PER_M * (-rl_shaping_pot[e])
            rl_shaping_pot[e] = 0.0
        else:
            reward = reward + REWARD_PER_M * (cfg.shaping_gamma * next_phi - rl_shaping_pot[e])
            rl_shaping_pot[e] = next_phi

    rl_outcome[e] = outcome
    rew_out[e] = reward
    done_out[e] = done
    if write_tail != 0:
        tail_out[e, 0] = reward
        tail_out[e, 1] = float(done)
        tail_out[e, 2] = float(outcome)
        tail_out[e, 3] = prog
        tail_out[e, 4] = float(steps)
        tail_out[e, 5] = float(rl_race_ms[e])

    if done != 0:
        obs_d = RL_OBS_DIM
        if cfg.pro_obs != 0:
            obs_d = PRO_OBS_DIM_FULL
        elif cfg.link_obs != 0:
            obs_d = LINK_OBS_DIM_FULL
        for k in range(obs_d):
            final_obs_out[e, k] = obs_out[e, k]
        reset_mask[e] = 1
        qpos = wp.atomic_add(reset_count, 0, 1)
        if qpos < reset_queue_cap:
            reset_ids[qpos] = e
        wp.atomic_add(stat_ep_count, 0, 1)
        wp.atomic_add(stat_outcomes, outcome, 1)
        wp.atomic_add(stat_ep_m_sum, 0, prog)
        wp.atomic_add(stat_ep_s_sum, 0, float(steps * cfg.repeat) * 0.016)
        wp.atomic_add(stat_ep_links_sum, 0, float(rl_link_count[e]))
        if sc_active != 0:
            wp.atomic_add(stat_sc_episodes, 0, 1)
            if rl_sc_passed[e] != 0:
                wp.atomic_add(stat_sc_passed, 0, 1)
            if sc_ef_hit != 0:
                wp.atomic_add(stat_sc_early_fail, 0, 1)
    else:
        reset_mask[e] = 0


# ---------------------------------------------------------------------------
# Kernel 4a: Branchless GPU Auto-Reset (Official vs Practice/Shortcut)
# ---------------------------------------------------------------------------

@wp.kernel
def rl_auto_reset_kernel(
    force_mode: int,  # 0=use reset_mask + prob, 1=reset ALL using prob, 2=force ALL official, 3=force ALL practice
    use_reset_queue: int,
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    cfg: RlConfig,
    tuning: VehicleTuning,
    strict_mode: int,
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    # Templates
    off_now_ms: int,
    off_start_at_ms: int,
    off_pos: wp.vec3,
    off_vel: wp.vec3,
    off_ang: wp.vec3,
    off_right: wp.vec3,
    off_fwd: wp.vec3,
    off_up: wp.vec3,
    off_gravity: wp.vec3,
    off_special_n: wp.vec3,
    off_staged_f: wp.vec3,
    off_staged_t: wp.vec3,
    off_extra_f: wp.vec3,
    off_wheel_hit: wp.array(dtype=int),
    off_wheel_comp: wp.array(dtype=float),
    off_wheel_delta: wp.array(dtype=float),
    off_wheel_norm: wp.array(dtype=wp.vec3),
    off_wheel_avg_norm: wp.vec3,
    off_wheel_surf_vel: wp.vec3,
    off_wheel_aux: wp.vec3,
    off_wheel_grounded: int,
    off_wheel_obs_hit: int,
    off_wheel_surf_code: int,
    off_wheel_road_factor: float,
    off_wheel_rail_id: int,
    off_speed_slots: wp.array(dtype=int),
    off_anim_state: int,
    off_anim_entered: int,
    off_anim_override: int,
    off_last_phys: int,
    off_route_sec: int,
    off_route_lap: int,
    off_route_local_d: float,
    off_route_comp_d: float,
    off_route_dist: float,
    tpl_off_num: wp.array(dtype=float),
    tpl_off_i32: wp.array(dtype=int),
    tpl_off_flg: wp.array(dtype=int),
    pra_gravity: wp.vec3,
    tpl_pra_num: wp.array(dtype=float),
    tpl_pra_i32: wp.array(dtype=int),
    tpl_pra_flg: wp.array(dtype=int),
    pra_speed_slots: wp.array(dtype=int),
    # Route & start pools
    sec_length: wp.array(dtype=float),
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_in_n: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    chord: wp.array(dtype=float),
    branch_metres: wp.array(dtype=float),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
    starts_sec: wp.array(dtype=int),
    starts_pos: wp.array(dtype=wp.vec3),
    starts_fwd: wp.array(dtype=wp.vec3),
    sc_starts_sec: wp.array(dtype=int),
    sc_starts_pos: wp.array(dtype=wp.vec3),
    sc_starts_fwd: wp.array(dtype=wp.vec3),
    # Custom shortcut spawn pool (1-elem sentinels when disabled)
    sc_pos: wp.array(dtype=wp.vec3),
    sc_fwd: wp.array(dtype=wp.vec2),
    sc_sec: wp.array(dtype=int),
    sc_speed_mps: wp.array(dtype=wp.vec2),
    sc_gauge: wp.array(dtype=wp.vec2),
    sc_boosters: wp.array(dtype=wp.vec2i),
    sc_noise: wp.array(dtype=wp.vec2),
    sc_cdf: wp.array(dtype=float),
    # Sim state
    rng_state: wp.array(dtype=wp.uint32),
    reset_mask: wp.array(dtype=int),
    reset_is_official: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    up: wp.array(dtype=wp.vec3),
    gravity: wp.array(dtype=wp.vec3),
    special_n: wp.array(dtype=wp.vec3),
    staged_f: wp.array(dtype=wp.vec3),
    staged_t: wp.array(dtype=wp.vec3),
    extra_f: wp.array(dtype=wp.vec3),
    vis_scale_a: wp.array(dtype=wp.vec3),
    ev_scale_pri: wp.array(dtype=wp.vec3),
    ev_scale_sec: wp.array(dtype=wp.vec3),
    wheel_hit: wp.array2d(dtype=int),
    wheel_comp: wp.array2d(dtype=float),
    wheel_delta: wp.array2d(dtype=float),
    wheel_norm: wp.array2d(dtype=wp.vec3),
    wheel_avg_norm: wp.array(dtype=wp.vec3),
    wheel_surf_vel: wp.array(dtype=wp.vec3),
    wheel_aux: wp.array(dtype=wp.vec3),
    wheel_grounded: wp.array(dtype=int),
    wheel_obs_hit: wp.array(dtype=int),
    wheel_surf_code: wp.array(dtype=int),
    wheel_road_factor: wp.array(dtype=float),
    wheel_rail_id: wp.array(dtype=int),
    wheel_cmd_kind: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    speed_slots: wp.array2d(dtype=int),
    speed_slot_disabled: wp.array2d(dtype=int),
    held_mask: wp.array(dtype=int),
    repress_cd: wp.array2d(dtype=int),
    acc_left: wp.array(dtype=int),
    acc_right: wp.array(dtype=int),
    acc_raw_drift: wp.array(dtype=int),
    acc_derived_drift: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    acc_fwd_src: wp.array(dtype=int),
    acc_rev_src: wp.array(dtype=int),
    acc_raw_steer: wp.array(dtype=int),
    anim_state: wp.array(dtype=int),
    anim_entered_at: wp.array(dtype=int),
    anim_override: wp.array(dtype=int),
    last_phys_state: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    start_at_ms: wp.array(dtype=int),
    low_speed_reset_at: wp.array(dtype=int),
    taps: wp.array(dtype=int),
    team_q_len: wp.array(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    nitro: wp.array(dtype=int),
    rail_has_frame: wp.array(dtype=int),
    active_rail_id: wp.array(dtype=int),
    rail_rel_0: wp.array(dtype=wp.vec3),
    rail_rel_1: wp.array(dtype=wp.vec3),
    rail_rel_2: wp.array(dtype=wp.vec3),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    route_comp_d: wp.array(dtype=float),
    route_dist: wp.array(dtype=float),
    last_lap: wp.array(dtype=int),
    last_lap_at_ms: wp.array(dtype=int),
    race_ms: wp.array(dtype=int),
    rescues: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    wall_hit_frame: wp.array(dtype=int),
    # RL state
    rl_section: wp.array(dtype=int),
    rl_steps: wp.array(dtype=int),
    rl_outcome: wp.array(dtype=int),
    rl_official: wp.array(dtype=int),
    rl_wall: wp.array(dtype=int),
    rl_ended: wp.array(dtype=int),
    rl_race_ms: wp.array(dtype=int),
    rl_best_step: wp.array(dtype=int),
    rl_missing_ground: wp.array(dtype=int),
    rl_rescues_seen: wp.array(dtype=int),
    rl_rescues: wp.array(dtype=int),
    rl_rescue_grace: wp.array(dtype=int),
    rl_guard_lap: wp.array(dtype=int),
    rl_creep_step: wp.array(dtype=int),
    rl_last_race_ms: wp.array(dtype=int),
    rl_boosters: wp.array(dtype=int),
    rl_mini_boost_act: wp.array(dtype=int),
    rl_exceeding: wp.array(dtype=int),
    rl_prev_steer: wp.array(dtype=float),
    rl_prev_accel: wp.array(dtype=float),
    rl_prev_drift: wp.array(dtype=float),
    rl_prev_boost: wp.array(dtype=float),
    rl_prev_exceed: wp.array(dtype=float),
    rl_base: wp.array(dtype=float),
    rl_potential: wp.array(dtype=float),
    rl_start: wp.array(dtype=float),
    rl_best: wp.array(dtype=float),
    rl_progress: wp.array(dtype=float),
    rl_last_route_dist: wp.array(dtype=float),
    rl_best_dist: wp.array(dtype=float),
    rl_creep_progress: wp.array(dtype=float),
    rl_gauge: wp.array(dtype=float),
    rl_shortcut_bonus: wp.array(dtype=float),
    exc_active: wp.array(dtype=int),
    exc_win: wp.array(dtype=int),
    exc_cd: wp.array(dtype=int),
    exc_start_kmh: wp.array(dtype=float),
    exc_peak_kmh: wp.array(dtype=float),
    ksv_anchor_ms: wp.array(dtype=float),
    ksv_anchor_race_ms: wp.array(dtype=float),
    sc_awarded_lap: wp.array2d(dtype=int),
    dyn_weights: wp.array(dtype=float),
    rl_shaping_pot: wp.array(dtype=float),
    rl_link_step: wp.array(dtype=int),
    rl_link_count: wp.array(dtype=int),
    warp_phase: wp.array(dtype=int),
    warp_start_ms: wp.array(dtype=int),
    warp_dest_sec: wp.array(dtype=int),
    warp_pending_rail: wp.array(dtype=int),
    rl_is_custom_sc: wp.array(dtype=int),
    rl_sc_entry: wp.array(dtype=int),
    rl_sc_steps: wp.array(dtype=int),
    rl_sc_passed: wp.array(dtype=int),
    rl_sc_dist: wp.array(dtype=float),
    sc_target_pos: wp.array(dtype=wp.vec3),
    sc_target_radius_sq: wp.array(dtype=float),
):
    tid = wp.tid()
    n_iter = int(1)
    use_ids = int(0)
    if use_reset_queue != 0:
        n_rst = reset_count[0]
        if n_rst <= reset_queue_cap:
            use_ids = 1
            n_iter = ((n_rst - tid - 1) // q_grid_dim) + 1 if tid < n_rst else 0
        else:
            n_iter = ((num_envs - tid - 1) // q_grid_dim) + 1 if tid < num_envs else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and force_mode == 0 and reset_mask[e] == 0:
            continue
        if force_mode != 0:
            reset_mask[e] = 1

        official = int(0)
        if force_mode == 2 or cfg.num_starts == 0:
            official = 1
        elif force_mode == 3:
            official = 0
        else:
            official = 1 if _pcg_uniform(rng_state, e) < cfg.official_prob else 0

        reset_is_official[e] = official
        rl_official[e] = official
        rl_is_custom_sc[e] = 0
        rl_sc_entry[e] = 0
        rl_sc_steps[e] = 0
        rl_sc_passed[e] = 0
        rl_sc_dist[e] = 0.0
        done_code[e] = DONE_NONE
        wall_hit_frame[e] = 0
        race_ms[e] = 0
        rescues[e] = 0
        taps[e] = 0
        warp_phase[e] = 0
        warp_start_ms[e] = 0
        warp_dest_sec[e] = -1
        warp_pending_rail[e] = 0
        for k in range(7):
            repress_cd[k, e] = 0

        if official != 0:
            pos[e] = off_pos
            prev_pos[e] = off_pos
            vel[e] = off_vel
            ang[e] = off_ang
            right[e] = off_right
            fwd[e] = off_fwd
            up[e] = off_up
            gravity[e] = off_gravity
            special_n[e] = off_special_n
            staged_f[e] = off_staged_f
            staged_t[e] = off_staged_t
            extra_f[e] = off_extra_f
            vis_scale_a[e] = wp.vec3(1.0, 1.0, 1.0)
            ev_scale_pri[e] = wp.vec3(1.0, 1.0, 1.0)
            ev_scale_sec[e] = wp.vec3(1.0, 1.0, 1.0)
            for w in range(4):
                wheel_hit[w, e] = off_wheel_hit[w]
                wheel_comp[w, e] = off_wheel_comp[w]
                wheel_delta[w, e] = off_wheel_delta[w]
                wheel_norm[w, e] = off_wheel_norm[w]
            wheel_avg_norm[e] = off_wheel_avg_norm
            wheel_surf_vel[e] = off_wheel_surf_vel
            wheel_aux[e] = off_wheel_aux
            wheel_grounded[e] = off_wheel_grounded
            wheel_obs_hit[e] = off_wheel_obs_hit
            wheel_surf_code[e] = off_wheel_surf_code
            wheel_road_factor[e] = off_wheel_road_factor
            wheel_rail_id[e] = off_wheel_rail_id
            wheel_cmd_kind[e] = 0
            for k in range(NUM_F32_SLOTS):
                num[k, e] = tpl_off_num[k]
            for k in range(NUM_I32_SLOTS):
                i32[k, e] = tpl_off_i32[k]
            for k in range(NUM_FLAG_SLOTS):
                flg[k, e] = tpl_off_flg[k]
            for k in range(4):
                speed_slots[k, e] = off_speed_slots[k]
                speed_slot_disabled[k, e] = 0
            _clear_input_and_anim(
                e, held_mask, acc_left, acc_right, acc_raw_drift, acc_derived_drift, acc_drift_started,
                acc_fwd_src, acc_rev_src, acc_raw_steer, anim_state, anim_entered_at, anim_override,
                last_phys_state, low_speed_reset_at, team_q_len, state_drifting, drift_time, drift_dir,
                boost_time, nitro, rail_has_frame, active_rail_id, rail_rel_0, rail_rel_1, rail_rel_2,
            )
            anim_state[e] = off_anim_state
            anim_entered_at[e] = off_anim_entered
            anim_override[e] = off_anim_override
            last_phys_state[e] = off_last_phys
            clock_now_ms[e] = off_now_ms
            start_at_ms[e] = off_start_at_ms
            route_sec[e] = off_route_sec
            route_lap[e] = off_route_lap
            route_local_d[e] = off_route_local_d
            route_comp_d[e] = off_route_comp_d
            route_dist[e] = off_route_dist
            last_lap[e] = off_route_lap
            last_lap_at_ms[e] = off_start_at_ms
        else:
            # Custom shortcut spawn (Option A Priority 1; practice-only) or standard practice/native shortcut start
            use_custom_sc = int(0)
            c_idx = int(0)
            if cfg.shortcut_start_prob > 0.0 and cfg.num_custom_sc > 0:
                if _pcg_uniform(rng_state, e) < cfg.shortcut_start_prob:
                    use_custom_sc = 1
                    uw = _pcg_uniform(rng_state, e)
                    c_idx = cfg.num_custom_sc - 1
                    for ci in range(cfg.num_custom_sc):
                        if uw <= sc_cdf[ci]:
                            c_idx = ci
                            break

            if use_custom_sc != 0:
                rl_is_custom_sc[e] = 1
                rl_sc_entry[e] = c_idx
                s_sec = sc_sec[c_idx]
                s_pos = sc_pos[c_idx]
                sf = sc_fwd[c_idx]
                s_fwd = wp.vec3(sf[0], 0.0, sf[1])
                lat_n = sc_noise[c_idx][0]
                yaw_n = sc_noise[c_idx][1]
                side = (_pcg_uniform(rng_state, e) * 2.0 - 1.0) * lat_n
                turn = (_pcg_uniform(rng_state, e) * 2.0 - 1.0) * yaw_n
                rx = s_fwd[2]
                rz = -s_fwd[0]
                px = s_pos[0] + rx * side
                pz = s_pos[2] + rz * side
                fl_res = query_static_ray(
                    strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                    tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
                    cell_offsets, cell_tris, cell_min_y, cell_max_y,
                    wp.vec3(px, s_pos[1] + 3.0, pz), wp.vec3(0.0, -7.0, 0.0), 0,
                )
                py = s_pos[1]
                if fl_res[0] <= 1.0:
                    py = s_pos[1] + 3.0 - 7.0 * fl_res[0]
                else:
                    px = s_pos[0]
                    pz = s_pos[2]
                cs = wp.cos(turn)
                sn = wp.sin(turn)
                fx = s_fwd[0] * cs + rx * sn
                fz = s_fwd[2] * cs + rz * sn
                flen = wp.sqrt(fx * fx + fz * fz)
                if flen > 1.0e-6:
                    fx = fx / flen
                    fz = fz / flen
                f_vec = wp.vec3(fx, 0.0, fz)
                _reset_vehicle_to_practice_base(
                    e, wp.vec3(px, py, pz), f_vec, pra_gravity, tpl_pra_num, tpl_pra_i32, tpl_pra_flg, pra_speed_slots,
                    pos, prev_pos, vel, ang, right, fwd, up, gravity, special_n, staged_f, staged_t,
                    extra_f, vis_scale_a, ev_scale_pri, ev_scale_sec,
                    wheel_hit, wheel_comp, wheel_delta, wheel_norm, wheel_avg_norm, wheel_surf_vel,
                    wheel_aux, wheel_grounded, wheel_obs_hit, wheel_surf_code, wheel_road_factor,
                    wheel_rail_id, wheel_cmd_kind, num, i32, flg, speed_slots, speed_slot_disabled,
                    held_mask, acc_left, acc_right, acc_raw_drift, acc_derived_drift, acc_drift_started,
                    acc_fwd_src, acc_rev_src, acc_raw_steer, anim_state, anim_entered_at, anim_override,
                    last_phys_state, low_speed_reset_at, team_q_len, state_drifting, drift_time, drift_dir,
                    boost_time, nitro, rail_has_frame, active_rail_id, rail_rel_0, rail_rel_1, rail_rel_2,
                )
                now_p = 10000 + 5 * cfg.tick_ms
                clock_now_ms[e] = now_p
                start_at_ms[e] = now_p - 60000
                i32[I_CURRENT_UPDATE_MS, e] = now_p

                last_len = sec_length[cfg.last_section]
                rlap = 1
                if cfg.finish_aware != 0:
                    rlap = 1 + (int(wp.floor(_pcg_uniform(rng_state, e) * float(cfg.laps))) % cfg.laps)
                route_sec[e] = s_sec
                route_lap[e] = rlap
                route_local_d[e] = 0.0
                route_comp_d[e] = -last_len
                route_dist[e] = -last_len
                last_lap[e] = 1
                last_lap_at_ms[e] = now_p

                spd_min = sc_speed_mps[c_idx][0]
                spd_max = sc_speed_mps[c_idx][1]
                spd = spd_min + _pcg_uniform(rng_state, e) * wp.max(0.0, spd_max - spd_min)
                vel[e] = wp.vec3(f_vec[0] * spd, 0.0, f_vec[2] * spd)
                g_min = sc_gauge[c_idx][0]
                g_max = sc_gauge[c_idx][1]
                g_frac = g_min + _pcg_uniform(rng_state, e) * wp.max(0.0, g_max - g_min)
                gmax = wp.max(tuning.drift_max_gauge, 1.0)
                num[N_COMMITTED_GAUGE, e] = wp.clamp(g_frac, 0.0, 1.0) * gmax
                b_min = sc_boosters[c_idx][0]
                b_max = sc_boosters[c_idx][1]
                nb = b_min
                if b_max > b_min:
                    nb = b_min + (int(wp.floor(_pcg_uniform(rng_state, e) * float(b_max - b_min + 1))) % (b_max - b_min + 1))
                sc = tuning.speed_slot_count
                cnt = int(0)
                for k in range(sc):
                    if nb > 0 and speed_slots[k, e] == -1:
                        speed_slots[k, e] = 6
                        nb -= 1
                    if speed_slots[k, e] == 6:
                        cnt += 1
                nitro[e] = cnt
                if sc_target_radius_sq[c_idx] > 0.0:
                    tp0 = sc_target_pos[c_idx]
                    d0x = px - tp0[0]
                    d0y = py - tp0[1]
                    d0z = pz - tp0[2]
                    rl_sc_dist[e] = wp.sqrt(d0x * d0x + d0y * d0y + d0z * d0z)
            else:
                # Practice / shortcut start (kartrl.ts:305-341)
                use_sc = 0
                if cfg.start_section < 0 and cfg.shortcut_practice > 0.0 and cfg.num_sc_starts > 0:
                    if _pcg_uniform(rng_state, e) < cfg.shortcut_practice:
                        use_sc = 1
                s_sec = int(0)
                s_pos = wp.vec3(0.0, 0.0, 0.0)
                s_fwd = wp.vec3(0.0, 0.0, 1.0)
                if use_sc != 0:
                    idx = int(wp.floor(_pcg_uniform(rng_state, e) * float(cfg.num_sc_starts))) % cfg.num_sc_starts
                    s_sec = sc_starts_sec[idx]
                    s_pos = sc_starts_pos[idx]
                    s_fwd = sc_starts_fwd[idx]
                elif cfg.start_section >= 0:
                    # Find matching section in starts pool, else random from starts
                    match_cnt = int(0)
                    for k in range(cfg.num_starts):
                        if starts_sec[k] == cfg.start_section:
                            match_cnt += 1
                    if match_cnt > 0:
                        pick = int(wp.floor(_pcg_uniform(rng_state, e) * float(match_cnt))) % match_cnt
                        seen = int(0)
                        for k in range(cfg.num_starts):
                            if starts_sec[k] == cfg.start_section:
                                if seen == pick:
                                    s_sec = starts_sec[k]
                                    s_pos = starts_pos[k]
                                    s_fwd = starts_fwd[k]
                                    break
                                seen += 1
                    else:
                        idx = int(wp.floor(_pcg_uniform(rng_state, e) * float(cfg.num_starts))) % cfg.num_starts
                        s_sec = starts_sec[idx]
                        s_pos = starts_pos[idx]
                        s_fwd = starts_fwd[idx]
                else:
                    idx = int(wp.floor(_pcg_uniform(rng_state, e) * float(cfg.num_starts))) % cfg.num_starts
                    s_sec = starts_sec[idx]
                    s_pos = starts_pos[idx]
                    s_fwd = starts_fwd[idx]

                side = (_pcg_uniform(rng_state, e) * 2.0 - 1.0) * 2.5
                turn = (_pcg_uniform(rng_state, e) * 2.0 - 1.0) * 0.15
                rx = s_fwd[2]
                rz = -s_fwd[0]
                px = s_pos[0] + rx * side
                pz = s_pos[2] + rz * side
                # floorY against static floor mesh
                fl_res = query_static_ray(
                    strict_mode, mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                    tri_verts, tri_normals, cell_x0, cell_y0, cell_w, cell_h,
                    cell_offsets, cell_tris, cell_min_y, cell_max_y,
                    wp.vec3(px, s_pos[1] + 3.0, pz), wp.vec3(0.0, -7.0, 0.0), 0,
                )
                py = s_pos[1]
                if fl_res[0] <= 1.0:
                    py = s_pos[1] + 3.0 - 7.0 * fl_res[0]
                else:
                    px = s_pos[0]
                    pz = s_pos[2]
                cs = wp.cos(turn)
                sn = wp.sin(turn)
                dir_sign = -1.0 if cfg.reverse_start != 0 else 1.0
                f_vec = wp.vec3(dir_sign * (s_fwd[0] * cs + rx * sn), 0.0, dir_sign * (s_fwd[2] * cs + rz * sn))
                _reset_vehicle_to_practice_base(
                    e, wp.vec3(px, py, pz), f_vec, pra_gravity, tpl_pra_num, tpl_pra_i32, tpl_pra_flg, pra_speed_slots,
                    pos, prev_pos, vel, ang, right, fwd, up, gravity, special_n, staged_f, staged_t,
                    extra_f, vis_scale_a, ev_scale_pri, ev_scale_sec,
                    wheel_hit, wheel_comp, wheel_delta, wheel_norm, wheel_avg_norm, wheel_surf_vel,
                    wheel_aux, wheel_grounded, wheel_obs_hit, wheel_surf_code, wheel_road_factor,
                    wheel_rail_id, wheel_cmd_kind, num, i32, flg, speed_slots, speed_slot_disabled,
                    held_mask, acc_left, acc_right, acc_raw_drift, acc_derived_drift, acc_drift_started,
                    acc_fwd_src, acc_rev_src, acc_raw_steer, anim_state, anim_entered_at, anim_override,
                    last_phys_state, low_speed_reset_at, team_q_len, state_drifting, drift_time, drift_dir,
                    boost_time, nitro, rail_has_frame, active_rail_id, rail_rel_0, rail_rel_1, rail_rel_2,
                )
                now_p = 10000 + 5 * cfg.tick_ms
                clock_now_ms[e] = now_p
                start_at_ms[e] = now_p - 60000
                i32[I_CURRENT_UPDATE_MS, e] = now_p

                # Route state: warpRouteToSection(s_sec), lap = 1 (or random 1..laps if finishAware)
                last_len = sec_length[cfg.last_section]
                rlap = 1
                if cfg.finish_aware != 0:
                    rlap = 1 + (int(wp.floor(_pcg_uniform(rng_state, e) * float(cfg.laps))) % cfg.laps)
                route_sec[e] = s_sec
                route_lap[e] = rlap
                route_local_d[e] = 0.0
                route_comp_d[e] = -last_len
                route_dist[e] = -last_len
                last_lap[e] = 1
                last_lap_at_ms[e] = now_p

                if cfg.flying_start != 0:
                    spd = (120.0 + _pcg_uniform(rng_state, e) * 100.0) / 3.6
                    vel[e] = wp.vec3(f_vec[0] * spd, 0.0, f_vec[2] * spd)
                    gmax = wp.max(tuning.drift_max_gauge, 1.0)
                    num[N_COMMITTED_GAUGE, e] = _pcg_uniform(rng_state, e) * 0.95 * gmax
                    nb = int(wp.floor(_pcg_uniform(rng_state, e) * 3.0))
                    sc = tuning.speed_slot_count
                    cnt = int(0)
                    for k in range(sc):
                        if nb > 0 and speed_slots[k, e] == -1:
                            speed_slots[k, e] = 6
                            nb -= 1
                        if speed_slots[k, e] == 6:
                            cnt += 1
                    nitro[e] = cnt

        # Initialize RL episode fields
        sec = route_sec[e]
        rl_section[e] = sec
        rl_base[e] = 0.0
        rl_steps[e] = 0
        rl_outcome[e] = OUT_RUNNING
        rl_race_ms[e] = 0
        rl_wall[e] = 0
        rl_ended[e] = DONE_NONE
        rl_missing_ground[e] = 0
        rl_shortcut_bonus[e] = 0.0
        ksv_anchor_ms[e] = KSV_NAN_SENTINEL
        ksv_anchor_race_ms[e] = KSV_NAN_SENTINEL
        rl_rescues_seen[e] = 0
        rl_rescues[e] = 0
        rl_rescue_grace[e] = 0
        rl_creep_step[e] = 0
        rl_creep_progress[e] = 0.0
        rl_prev_steer[e] = 0.0
        rl_prev_accel[e] = 0.0
        rl_prev_drift[e] = 0.0
        rl_prev_boost[e] = 0.0
        rl_prev_exceed[e] = 0.0
        gmax = wp.max(tuning.drift_max_gauge, 1.0)
        bg = wp.min(gmax, num[N_COMMITTED_GAUGE, e] + num[N_PENDING_GAUGE, e]) / gmax
        rl_gauge[e] = wp.min(bg, 1.0)
        rl_boosters[e] = nitro[e]
        rl_mini_boost_act[e] = 1 if i32[I_PHYSICS_STATE, e] == 2 else 0
        rl_link_step[e] = 0
        rl_link_count[e] = 0
        ex = 1 if flg[F_INSTANT_ACCEL_ACTIVE, e] != 0 else 0
        rl_exceeding[e] = ex
        exc_active[e] = ex
        exc_win[e] = 0
        exc_cd[e] = 0
        exc_start_kmh[e] = 0.0
        exc_peak_kmh[e] = 0.0
        pot0 = _local_potential(
            sec, pos[e], cfg.equal_branches, gate_in_c, gate_in_n, gate_out_c, gate_out_n, chord, branch_metres,
        )
        rl_potential[e] = pot0
        rl_start[e] = pot0
        rl_best[e] = pot0
        rl_best_step[e] = 0
        rl_progress[e] = 0.0
        rl_last_route_dist[e] = route_dist[e]
        rl_best_dist[e] = route_dist[e]
        rl_guard_lap[e] = route_lap[e]
        rl_last_race_ms[e] = clock_now_ms[e] - start_at_ms[e]
        if cfg.num_shortcuts > 0:
            for si in range(cfg.num_sections):
                sc_awarded_lap[e, si] = -999
        rl_shaping_pot[e] = _compute_shaping_potential(
            e, dyn_weights[2], dyn_weights[3], cfg, tuning, sec, vel[e], num, i32, nitro, boost_time,
            route_sec[e], route_lap[e], route_local_d[e],
            gate_in_c, gate_out_c, gate_out_n, finish_reg, finish_fin,
        )


    # ---------------------------------------------------------------------------
# Kernel 4b: Obstacle Template Reset (launched ONLY when n_anim > 0)
# ---------------------------------------------------------------------------

@wp.kernel
def rl_obs_reset_kernel(
    use_reset_queue: int,
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    num_anim: int,
    num_nodes: int,
    n_obs_tris: int,
    reset_mask: wp.array(dtype=int),
    reset_is_official: wp.array(dtype=int),
    tpl_off_obs_node_mat: wp.array2d(dtype=float),
    tpl_off_obs_prs_anchor: wp.array(dtype=int),
    tpl_off_obs_prs_prev_cycle: wp.array(dtype=int),
    tpl_off_obs_prs_rev_half: wp.array(dtype=int),
    tpl_off_obs_paired: wp.array(dtype=int),
    tpl_off_obs_last_ms: wp.array(dtype=int),
    tpl_off_obs_reg_center: wp.array(dtype=wp.vec3),
    tpl_off_obs_radius: wp.array(dtype=float),
    tpl_off_obs_has_prev: wp.array(dtype=int),
    tpl_off_obs_cur_mat: wp.array2d(dtype=float),
    tpl_off_obs_prev_center: wp.array(dtype=wp.vec3),
    tpl_off_obs_cur_norm: wp.array(dtype=wp.vec3),
    tpl_off_obs_cur_motion: wp.array(dtype=wp.vec3),
    tpl_off_obs_active_cnt: wp.array(dtype=int),
    tpl_off_obs_active_anim: wp.array(dtype=int),
    tpl_off_obs_snap_mat: wp.array2d(dtype=float),
    tpl_off_obs_snap_inv: wp.array2d(dtype=float),
    tpl_off_obs_snap_norm: wp.array(dtype=wp.vec3),
    tpl_off_obs_snap_motion: wp.array(dtype=wp.vec3),
    tpl_pra_obs_node_mat: wp.array2d(dtype=float),
    tpl_pra_obs_prs_anchor: wp.array(dtype=int),
    tpl_pra_obs_prs_prev_cycle: wp.array(dtype=int),
    tpl_pra_obs_prs_rev_half: wp.array(dtype=int),
    obs_node_mat: wp.array3d(dtype=float),
    obs_prs_anchor: wp.array2d(dtype=int),
    obs_prs_prev_cycle: wp.array2d(dtype=int),
    obs_prs_rev_half: wp.array2d(dtype=int),
    obs_anim_paired: wp.array2d(dtype=int),
    obs_anim_last_ms: wp.array2d(dtype=int),
    obs_anim_reg_center: wp.array2d(dtype=wp.vec3),
    obs_anim_radius: wp.array2d(dtype=float),
    obs_has_prev: wp.array2d(dtype=int),
    obs_cur_mat: wp.array3d(dtype=float),
    obs_prev_center: wp.array2d(dtype=wp.vec3),
    obs_cur_norm: wp.array2d(dtype=wp.vec3),
    obs_cur_motion: wp.array2d(dtype=wp.vec3),
    obs_active_count: wp.array(dtype=int),
    obs_active_anim: wp.array2d(dtype=int),
    obs_snap_mat: wp.array3d(dtype=float),
    obs_snap_inv_mat: wp.array3d(dtype=float),
    obs_snap_norm: wp.array2d(dtype=wp.vec3),
    obs_snap_motion: wp.array2d(dtype=wp.vec3),
):
    tid = wp.tid()
    n_iter = int(1)
    use_ids = int(0)
    if use_reset_queue != 0:
        n_rst = reset_count[0]
        if n_rst <= reset_queue_cap:
            use_ids = 1
            n_iter = ((n_rst - tid - 1) // q_grid_dim) + 1 if tid < n_rst else 0
        else:
            n_iter = ((num_envs - tid - 1) // q_grid_dim) + 1 if tid < num_envs else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and reset_mask[e] == 0:
            continue
        if reset_is_official[e] != 0:
            for nd in range(num_nodes):
                obs_prs_anchor[e, nd] = tpl_off_obs_prs_anchor[nd]
                obs_prs_prev_cycle[e, nd] = tpl_off_obs_prs_prev_cycle[nd]
                obs_prs_rev_half[e, nd] = tpl_off_obs_prs_rev_half[nd]
                for k in range(16):
                    obs_node_mat[e, nd, k] = tpl_off_obs_node_mat[nd, k]
                    if num_anim > 0:
                        obs_cur_mat[e, nd, k] = tpl_off_obs_cur_mat[nd, k]
                        obs_snap_mat[e, nd, k] = tpl_off_obs_snap_mat[nd, k]
                        obs_snap_inv_mat[e, nd, k] = tpl_off_obs_snap_inv[nd, k]
            if num_anim > 0:
                for a in range(num_anim):
                    obs_anim_paired[e, a] = tpl_off_obs_paired[a]
                    obs_anim_last_ms[e, a] = tpl_off_obs_last_ms[a]
                    obs_anim_reg_center[e, a] = tpl_off_obs_reg_center[a]
                    obs_anim_radius[e, a] = tpl_off_obs_radius[a]
                    obs_has_prev[e, a] = tpl_off_obs_has_prev[a]
                for ti in range(n_obs_tris):
                    obs_prev_center[e, ti] = tpl_off_obs_prev_center[ti]
                    obs_cur_norm[e, ti] = tpl_off_obs_cur_norm[ti]
                    obs_cur_motion[e, ti] = tpl_off_obs_cur_motion[ti]
                    obs_snap_norm[e, ti] = tpl_off_obs_snap_norm[ti]
                    obs_snap_motion[e, ti] = tpl_off_obs_snap_motion[ti]
                obs_active_count[e] = tpl_off_obs_active_cnt[0]
                for s in range(8):
                    obs_active_anim[e, s] = tpl_off_obs_active_anim[s]
        else:
            for nd in range(num_nodes):
                obs_prs_anchor[e, nd] = tpl_pra_obs_prs_anchor[nd]
                obs_prs_prev_cycle[e, nd] = tpl_pra_obs_prs_prev_cycle[nd]
                obs_prs_rev_half[e, nd] = tpl_pra_obs_prs_rev_half[nd]
                for k in range(16):
                    obs_node_mat[e, nd, k] = tpl_pra_obs_node_mat[nd, k]
            if num_anim > 0:
                for a in range(num_anim):
                    obs_anim_paired[e, a] = 0
                    obs_anim_last_ms[e, a] = 0
                    obs_has_prev[e, a] = 0
                obs_active_count[e] = 0


@wp.kernel
def rl_mr_reset_kernel(
    use_reset_queue: int,
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    n_mr_tris: int,
    reset_mask: wp.array(dtype=int),
    reset_is_official: wp.array(dtype=int),
    tpl_off_mr_cur_verts: wp.array2d(dtype=wp.vec3),
    tpl_off_mr_cur_norm: wp.array(dtype=wp.vec3),
    tpl_off_mr_cur_vel: wp.array(dtype=wp.vec3),
    tpl_off_mr_prev_ctr: wp.array(dtype=wp.vec3),
    tpl_off_mr_last_ms: wp.array(dtype=int),
    tpl_pra_mr_cur_verts: wp.array2d(dtype=wp.vec3),
    tpl_pra_mr_cur_norm: wp.array(dtype=wp.vec3),
    tpl_pra_mr_cur_vel: wp.array(dtype=wp.vec3),
    tpl_pra_mr_prev_ctr: wp.array(dtype=wp.vec3),
    tpl_pra_mr_last_ms: wp.array(dtype=int),
    mr_cur_verts: wp.array3d(dtype=wp.vec3),
    mr_cur_norm: wp.array2d(dtype=wp.vec3),
    mr_cur_vel: wp.array2d(dtype=wp.vec3),
    mr_prev_ctr: wp.array2d(dtype=wp.vec3),
    mr_last_ms: wp.array(dtype=int),
):
    """Copy precomputed official/practice MovingTrackSurface reset template (launched only when n_mr_tris > 0)."""
    tid = wp.tid()
    n_iter = int(1)
    use_ids = int(0)
    if use_reset_queue != 0:
        n_rst = reset_count[0]
        if n_rst <= reset_queue_cap:
            use_ids = 1
            n_iter = ((n_rst - tid - 1) // q_grid_dim) + 1 if tid < n_rst else 0
        else:
            n_iter = ((num_envs - tid - 1) // q_grid_dim) + 1 if tid < num_envs else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and reset_mask[e] == 0:
            continue
        if reset_is_official[e] != 0:
            for t in range(n_mr_tris):
                mr_cur_verts[e, t, 0] = tpl_off_mr_cur_verts[t, 0]
                mr_cur_verts[e, t, 1] = tpl_off_mr_cur_verts[t, 1]
                mr_cur_verts[e, t, 2] = tpl_off_mr_cur_verts[t, 2]
                mr_cur_norm[e, t] = tpl_off_mr_cur_norm[t]
                mr_cur_vel[e, t] = tpl_off_mr_cur_vel[t]
                mr_prev_ctr[e, t] = tpl_off_mr_prev_ctr[t]
            mr_last_ms[e] = tpl_off_mr_last_ms[0]
        else:
            for t in range(n_mr_tris):
                mr_cur_verts[e, t, 0] = tpl_pra_mr_cur_verts[t, 0]
                mr_cur_verts[e, t, 1] = tpl_pra_mr_cur_verts[t, 1]
                mr_cur_verts[e, t, 2] = tpl_pra_mr_cur_verts[t, 2]
                mr_cur_norm[e, t] = tpl_pra_mr_cur_norm[t]
                mr_cur_vel[e, t] = tpl_pra_mr_cur_vel[t]
                mr_prev_ctr[e, t] = tpl_pra_mr_prev_ctr[t]
            mr_last_ms[e] = tpl_pra_mr_last_ms[0]


@wp.kernel
def rl_ev_reset_kernel(
    use_reset_queue: int,
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    n_events: int,
    n_ev_tris: int,
    reset_mask: wp.array(dtype=int),
    reset_is_official: wp.array(dtype=int),
    tpl_off_ev_armed: wp.array(dtype=int),
    tpl_off_ev_rearm_anchor: wp.array(dtype=int),
    tpl_off_ev_residue_since: wp.array(dtype=int),
    tpl_off_ev_last_ms: wp.array(dtype=int),
    tpl_off_ev_center: wp.array(dtype=wp.vec3),
    tpl_off_ev_radius: wp.array(dtype=float),
    tpl_off_ev_active_cnt: wp.array(dtype=int),
    tpl_off_ev_active_ids: wp.array(dtype=int),
    tpl_off_ev_cached_pos: wp.array(dtype=wp.vec3),
    tpl_off_ev_has_cached: wp.array(dtype=int),
    tpl_off_ev_tri_verts: wp.array2d(dtype=wp.vec3),
    ev_armed: wp.array2d(dtype=int),
    ev_rearm_anchor: wp.array2d(dtype=int),
    ev_residue_since: wp.array2d(dtype=int),
    ev_last_ms: wp.array2d(dtype=int),
    ev_center: wp.array2d(dtype=wp.vec3),
    ev_radius: wp.array2d(dtype=float),
    ev_active_cnt: wp.array(dtype=int),
    ev_active_ids: wp.array2d(dtype=int),
    ev_cached_pos: wp.array(dtype=wp.vec3),
    ev_has_cached: wp.array(dtype=int),
    ev_tri_verts: wp.array3d(dtype=wp.vec3),
):
    """Copy precomputed official event template or clear practice event latches (launched only when n_events > 0)."""
    tid = wp.tid()
    n_iter = int(1)
    use_ids = int(0)
    if use_reset_queue != 0:
        n_rst = reset_count[0]
        if n_rst <= reset_queue_cap:
            use_ids = 1
            n_iter = ((n_rst - tid - 1) // q_grid_dim) + 1 if tid < n_rst else 0
        else:
            n_iter = ((num_envs - tid - 1) // q_grid_dim) + 1 if tid < num_envs else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and reset_mask[e] == 0:
            continue
        if reset_is_official[e] != 0:
            for i in range(n_events):
                ev_armed[e, i] = tpl_off_ev_armed[i]
                ev_rearm_anchor[e, i] = tpl_off_ev_rearm_anchor[i]
                ev_residue_since[e, i] = tpl_off_ev_residue_since[i]
                ev_last_ms[e, i] = tpl_off_ev_last_ms[i]
                ev_center[e, i] = tpl_off_ev_center[i]
                ev_radius[e, i] = tpl_off_ev_radius[i]
            ev_active_cnt[e] = tpl_off_ev_active_cnt[0]
            for s in range(8):
                ev_active_ids[e, s] = tpl_off_ev_active_ids[s]
            ev_cached_pos[e] = tpl_off_ev_cached_pos[0]
            ev_has_cached[e] = tpl_off_ev_has_cached[0]
            for t in range(n_ev_tris):
                ev_tri_verts[e, t, 0] = tpl_off_ev_tri_verts[t, 0]
                ev_tri_verts[e, t, 1] = tpl_off_ev_tri_verts[t, 1]
                ev_tri_verts[e, t, 2] = tpl_off_ev_tri_verts[t, 2]
        else:
            reset_events_for_env(
                e, n_events, ev_armed, ev_rearm_anchor, ev_residue_since,
                ev_last_ms, ev_center, ev_radius, ev_active_cnt, ev_has_cached,
            )


# ---------------------------------------------------------------------------
# Sparse Reset Queue Ground-Probe & Lidar Kernels (CUDA-Graph safe)
# ---------------------------------------------------------------------------

@wp.kernel
def _ground_probe_sparse_kernel(
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    strict_mode: int,
    fast_lidar: int,
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    tri_verts: wp.array(dtype=wp.vec3),
    tri_min_y: wp.array(dtype=float),
    tri_max_y: wp.array(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    floor_cell_offsets: wp.array(dtype=int),
    floor_cell_tris: wp.array(dtype=int),
    floor_cell_min_y: wp.array(dtype=float),
    floor_cell_max_y: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    mask: wp.array(dtype=int),
    out_below_frac: wp.array(dtype=float),
    out_ground_y: wp.array(dtype=float),
):
    tid = wp.tid()
    n_rst = reset_count[0]
    use_ids = 1 if n_rst <= reset_queue_cap else 0
    total = n_rst if use_ids != 0 else num_envs
    n_iter = ((total - tid - 1) // q_grid_dim) + 1 if tid < total else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and mask[e] == 0:
            continue
        p = pos[e]
        origin = wp.vec3(p[0], p[1] + 1.0, p[2])
        if strict_mode == 0 and fast_lidar != 0:
            res = query_static_ray_fast(
                mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                origin, wp.vec3(0.0, -FALL_PROBE_M, 0.0), 0,
            )
        else:
            res = query_static_ray_floor_vertical_strict(
                tri_verts, tri_min_y, tri_max_y,
                cell_x0, cell_y0, cell_w, cell_h,
                floor_cell_offsets, floor_cell_tris, floor_cell_min_y, floor_cell_max_y,
                origin, -FALL_PROBE_M,
            )
        below = res[0]
        out_below_frac[e] = below
        if below <= 1.0:
            out_ground_y[e] = p[1] + 1.0 - FALL_PROBE_M * below
        else:
            out_ground_y[e] = p[1]


@wp.kernel
def _ray_grid_lidar_sparse_fast_kernel(
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    mesh_all_id: wp.uint64,
    mesh_floor_id: wp.uint64,
    has_floor: int,
    floor_to_orig: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    ground_y: wp.array(dtype=float),
    ray_cos: wp.array(dtype=float),
    ray_sin: wp.array(dtype=float),
    ray_range_arr: wp.array(dtype=float),
    ray_steps: wp.array(dtype=float),
    mask: wp.array(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    tid, k = wp.tid()
    n_rst = reset_count[0]
    use_ids = 1 if n_rst <= reset_queue_cap else 0
    total = n_rst if use_ids != 0 else num_envs
    n_iter = ((total - tid - 1) // q_grid_dim) + 1 if tid < total else 0
    if n_iter == 0:
        return
    c = ray_cos[k]
    s = ray_sin[k]
    max_range = ray_range_arr[k]
    down = wp.vec3(0.0, -7.0, 0.0)
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and mask[e] == 0:
            continue
        p = pos[e]
        fv = fwd[e]
        rv = right[e]
        fh = wp.sqrt(fv[0] * fv[0] + fv[2] * fv[2])
        if fh == 0.0:
            fh = 1.0
        fx = fv[0] / fh
        fz = fv[2] / fh
        rh = wp.sqrt(rv[0] * rv[0] + rv[2] * rv[2])
        if rh == 0.0:
            rh = 1.0
        rx = rv[0] / rh
        rz = rv[2] / rh
        dx = fx * c + rx * s
        dz = fz * c + rz * s
        x = p[0]
        z = p[2]
        y = ground_y[e]
        dist = float(0.0)
        hit = max_range
        drop = float(0.0)
        for si in range(N_RAY_STEPS):
            if dist >= max_range:
                break
            step = ray_steps[si]
            nx = x + dx * step
            nz = z + dz * step
            f = query_static_ray_fast(
                mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                wp.vec3(nx, y + 3.0, nz), down, 0,
            )[0]
            if not (f <= 1.0):
                w = query_static_ray_fast(
                    mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                    wp.vec3(x, y + 0.6, z), wp.vec3(nx - x, 0.0, nz - z), 1,
                )[0]
                if w <= 1.0:
                    hit = dist + step * w
                    break
                lo = float(0.0)
                hi = float(1.0)
                for _ in range(3):
                    mid = (lo + hi) * 0.5
                    offset = step * mid
                    pf = query_static_ray_fast(
                        mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                        wp.vec3(x + dx * offset, y + 3.0, z + dz * offset), down, 0,
                    )[0]
                    if pf <= 1.0:
                        lo = mid
                    else:
                        hi = mid
                hit = dist + step * lo
                drop = 1.0
                break
            ny = y + 3.0 - 7.0 * f
            w = query_static_ray_fast(
                mesh_all_id, mesh_floor_id, has_floor, floor_to_orig,
                wp.vec3(x, y + 0.6, z), wp.vec3(nx - x, ny - y, nz - z), 1,
            )[0]
            if w <= 1.0:
                hit = dist + step * w
                break
            x = nx
            z = nz
            y = ny
            dist = dist + step
        obs_out[e, 58 + k] = wp.min(hit, max_range) / 80.0
        obs_out[e, 69 + k] = drop


@wp.kernel
def _ray_grid_lidar_sparse_strict_kernel(
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    tri_verts: wp.array(dtype=wp.vec3),
    tri_normals: wp.array(dtype=wp.vec3),
    tri_min_y: wp.array(dtype=float),
    tri_max_y: wp.array(dtype=float),
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
    cell_offsets: wp.array(dtype=int),
    cell_tris: wp.array(dtype=int),
    cell_min_y: wp.array(dtype=float),
    cell_max_y: wp.array(dtype=float),
    floor_cell_offsets: wp.array(dtype=int),
    floor_cell_tris: wp.array(dtype=int),
    floor_cell_min_y: wp.array(dtype=float),
    floor_cell_max_y: wp.array(dtype=float),
    pos: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    ground_y: wp.array(dtype=float),
    ray_cos: wp.array(dtype=wp.float64),
    ray_sin: wp.array(dtype=wp.float64),
    ray_range_arr: wp.array(dtype=float),
    ray_steps: wp.array(dtype=float),
    mask: wp.array(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    tid, k = wp.tid()
    n_rst = reset_count[0]
    use_ids = 1 if n_rst <= reset_queue_cap else 0
    total = n_rst if use_ids != 0 else num_envs
    n_iter = ((total - tid - 1) // q_grid_dim) + 1 if tid < total else 0
    if n_iter == 0:
        return
    c = ray_cos[k]
    s = ray_sin[k]
    max_range = ray_range_arr[k]
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and mask[e] == 0:
            continue
        p = pos[e]
        fv = wp.vec3d(fwd[e])
        rv = wp.vec3d(right[e])
        fh = wp.sqrt(fv[0] * fv[0] + fv[2] * fv[2])
        if fh == wp.float64(0.0):
            fh = wp.float64(1.0)
        fx = fv[0] / fh
        fz = fv[2] / fh
        rh = wp.sqrt(rv[0] * rv[0] + rv[2] * rv[2])
        if rh == wp.float64(0.0):
            rh = wp.float64(1.0)
        rx = rv[0] / rh
        rz = rv[2] / rh
        dx = fx * c + rx * s
        dz = fz * c + rz * s
        x = wp.float64(p[0])
        z = wp.float64(p[2])
        y = ground_y[e]
        dist = float(0.0)
        hit = max_range
        drop = float(0.0)
        for si in range(N_RAY_STEPS):
            if dist >= max_range:
                break
            step = ray_steps[si]
            nx = x + dx * wp.float64(step)
            nz = z + dz * wp.float64(step)
            f = query_static_ray_floor_vertical_strict(
                tri_verts, tri_min_y, tri_max_y,
                cell_x0, cell_y0, cell_w, cell_h,
                floor_cell_offsets, floor_cell_tris, floor_cell_min_y, floor_cell_max_y,
                wp.vec3d(nx, wp.float64(y + 3.0), nz), -7.0,
            )[0]
            if not (f <= 1.0):
                w_res = query_static_ray_strict_yb(
                    tri_verts, tri_normals, tri_min_y, tri_max_y,
                    cell_x0, cell_y0, cell_w, cell_h,
                    cell_offsets, cell_tris, cell_min_y, cell_max_y,
                    wp.vec3d(x, wp.float64(y + 0.6), z), wp.vec3(float(nx - x), 0.0, float(nz - z)), 1,
                )
                w = w_res[0]
                if w <= 1.0:
                    hit = dist + step * w
                    break
                lo = float(0.0)
                hi = float(1.0)
                for _ in range(3):
                    mid = (lo + hi) * 0.5
                    offset = wp.float64(step * mid)
                    pf = query_static_ray_floor_vertical_strict(
                        tri_verts, tri_min_y, tri_max_y,
                        cell_x0, cell_y0, cell_w, cell_h,
                        floor_cell_offsets, floor_cell_tris, floor_cell_min_y, floor_cell_max_y,
                        wp.vec3d(x + dx * offset, wp.float64(y + 3.0), z + dz * offset), -7.0,
                    )[0]
                    if pf <= 1.0:
                        lo = mid
                    else:
                        hi = mid
                hit = dist + step * lo
                drop = 1.0
                break
            ny = y + 3.0 - 7.0 * f
            w_res = query_static_ray_strict_yb(
                tri_verts, tri_normals, tri_min_y, tri_max_y,
                cell_x0, cell_y0, cell_w, cell_h,
                cell_offsets, cell_tris, cell_min_y, cell_max_y,
                wp.vec3d(x, wp.float64(y + 0.6), z), wp.vec3(float(nx - x), ny - y, float(nz - z)), 1,
            )
            w = w_res[0]
            if w <= 1.0:
                hit = dist + step * w
                break
            x = nx
            z = nz
            y = ny
            dist = dist + step
        obs_out[e, 58 + k] = wp.min(hit, max_range) / 80.0
        obs_out[e, 69 + k] = drop


# ---------------------------------------------------------------------------
# Kernel 5: Masked Post-Reset Observation Write (0..57 & 80..81)
# ---------------------------------------------------------------------------

@wp.kernel
def rl_write_obs_masked_kernel(
    use_reset_queue: int,
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    cfg: RlConfig,
    tuning: VehicleTuning,
    reset_mask: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    ang: wp.array(dtype=wp.vec3),
    right: wp.array(dtype=wp.vec3),
    fwd: wp.array(dtype=wp.vec3),
    ground_y: wp.array(dtype=float),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    flg: wp.array2d(dtype=int),
    state_drifting: wp.array(dtype=int),
    drift_time: wp.array(dtype=float),
    drift_dir: wp.array(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    clock_now_ms: wp.array(dtype=int),
    start_at_ms: wp.array(dtype=int),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    rl_section: wp.array(dtype=int),
    rl_official: wp.array(dtype=int),
    rl_wall: wp.array(dtype=int),
    rl_prev_steer: wp.array(dtype=float),
    rl_prev_accel: wp.array(dtype=float),
    rl_prev_drift: wp.array(dtype=float),
    rl_prev_boost: wp.array(dtype=float),
    rl_prev_exceed: wp.array(dtype=float),
    rl_speed_kmh: wp.array(dtype=float),
    next_sec: wp.array(dtype=int),
    shortcut_pref: wp.array(dtype=int),
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    jump_hint: wp.array(dtype=float),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
    held_mask: wp.array(dtype=int),
    repress_cd: wp.array2d(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    tid = wp.tid()
    n_iter = int(1)
    use_ids = int(0)
    if use_reset_queue != 0:
        n_rst = reset_count[0]
        if n_rst <= reset_queue_cap:
            use_ids = 1
            n_iter = ((n_rst - tid - 1) // q_grid_dim) + 1 if tid < n_rst else 0
        else:
            n_iter = ((num_envs - tid - 1) // q_grid_dim) + 1 if tid < num_envs else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and reset_mask[e] == 0:
            continue
        _write_obs_non_lidar(
            e, cfg, tuning, pos, vel, ang, right, fwd, ground_y, num, i32, flg,
            state_drifting, drift_time, drift_dir, nitro, boost_time, clock_now_ms, start_at_ms,
            route_sec, route_lap, route_local_d, rl_section, rl_official, rl_wall,
            rl_prev_steer, rl_prev_accel, rl_prev_drift, rl_prev_boost, rl_prev_exceed, rl_speed_kmh,
            next_sec, shortcut_pref, gate_in_c, gate_out_c, gate_out_n,
            jump_hint, finish_reg, finish_fin, held_mask, repress_cd, obs_out,
        )


@wp.kernel
def rl_write_link_obs_masked_kernel(
    use_reset_queue: int,
    q_grid_dim: int,
    num_envs: int,
    reset_queue_cap: int,
    reset_ids: wp.array(dtype=int),
    reset_count: wp.array(dtype=int),
    tuning: VehicleTuning,
    reset_mask: wp.array(dtype=int),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    held_mask: wp.array(dtype=int),
    acc_drift_started: wp.array(dtype=int),
    obs_out: wp.array2d(dtype=float),
):
    tid = wp.tid()
    n_iter = int(1)
    use_ids = int(0)
    if use_reset_queue != 0:
        n_rst = reset_count[0]
        if n_rst <= reset_queue_cap:
            use_ids = 1
            n_iter = ((n_rst - tid - 1) // q_grid_dim) + 1 if tid < n_rst else 0
        else:
            n_iter = ((num_envs - tid - 1) // q_grid_dim) + 1 if tid < num_envs else 0
    for _it in range(n_iter):
        e = reset_ids[tid + _it * q_grid_dim] if use_ids != 0 else (tid + _it * q_grid_dim)
        if use_ids == 0 and reset_mask[e] == 0:
            continue
        _write_link_obs(e, tuning, num, i32, held_mask, acc_drift_started, obs_out)


@wp.kernel
def rl_update_reward_weights_kernel(
    gauge_r: float,
    time_p: float,
    kin_w: float,
    nit_w: float,
    link_r: float,
    cfg: RlConfig,
    tuning: VehicleTuning,
    rl_section: wp.array(dtype=int),
    vel: wp.array(dtype=wp.vec3),
    num: wp.array2d(dtype=float),
    i32: wp.array2d(dtype=int),
    nitro: wp.array(dtype=int),
    boost_time: wp.array(dtype=float),
    route_sec: wp.array(dtype=int),
    route_lap: wp.array(dtype=int),
    route_local_d: wp.array(dtype=float),
    gate_in_c: wp.array(dtype=wp.vec3),
    gate_out_c: wp.array(dtype=wp.vec3),
    gate_out_n: wp.array(dtype=wp.vec3),
    finish_reg: wp.array(dtype=float),
    finish_fin: wp.array(dtype=float),
    dyn_weights: wp.array(dtype=float),
    rl_shaping_pot: wp.array(dtype=float),
):
    e = wp.tid()
    if e == 0:
        dyn_weights[0] = gauge_r
        dyn_weights[1] = time_p
        dyn_weights[2] = kin_w
        dyn_weights[3] = nit_w
        dyn_weights[4] = link_r
    rl_shaping_pot[e] = _compute_shaping_potential(
        e, kin_w, nit_w, cfg, tuning, rl_section[e], vel[e], num, i32, nitro, boost_time,
        route_sec[e], route_lap[e], route_local_d[e],
        gate_in_c, gate_out_c, gate_out_n, finish_reg, finish_fin,
    )


# ---------------------------------------------------------------------------
# High-level RL Launch Helpers
# ---------------------------------------------------------------------------

def launch_rl_update_reward_weights(
    rl: WarpRlState,
    gauge_reward: float,
    time_penalty: float,
    kinetic_shaping: float,
    nitro_shaping: float,
    link_reward: float = 0.0,
    stream=None,
) -> None:
    st = rl.sim
    rt = st.route
    wp.launch(
        rl_update_reward_weights_kernel,
        dim=st.B,
        block_dim=128,
        inputs=[
            float(gauge_reward), float(time_penalty), float(kinetic_shaping), float(nitro_shaping),
            float(link_reward),
            rl.cfg, st.tuning,
            rl.rl_section, st.vel, st.num, st.i32, st.nitro, st.boost_time,
            st.route_sec, st.route_lap, st.route_local_d,
            rt.gate_in_c, rt.gate_out_c, rt.gate_out_n, rt.finish_reg, rt.finish_fin,
            rl.dyn_weights, rl.rl_shaping_pot,
        ],
        device=st.device,
        stream=stream,
    )


def launch_rl_decode(rl: WarpRlState, act_5h_wp: wp.array, obs_wp: wp.array, stream=None) -> None:
    st = rl.sim
    wp.launch(
        rl_decode_actions_kernel,
        dim=st.B,
        block_dim=128,
        inputs=[
            rl.cfg, st.tuning, act_5h_wp, obs_wp, st.num,
            rl.rl_section, rl.rl_section_before, rl.rl_wall, rl.rl_ended,
            st.active_in_decision, rl.keys_mask,
            rl.dec_steer, rl.dec_accel, rl.dec_drift, rl.dec_boost, rl.dec_exceed,
        ],
        device=st.device,
        stream=stream,
    )


def launch_post_frame(rl: WarpRlState, run_rl_follow: int = 1, stream=None) -> None:
    st = rl.sim
    rt = st.route
    sc = st.scene
    wp.launch(
        rl_post_frame_kernel,
        dim=st.B,
        block_dim=128,
        inputs=[
            rl.cfg, rt.rail_capture_dist, rt.warp_is_fairy, rt.warp_out_time, st.pra_gravity,
            st.tpl_pra_num, st.tpl_pra_i32, st.tpl_pra_flg, st.pra_speed_slots,
            rt.sec_length, rt.sec_is_rail, rt.sec_is_warpnext, rt.frame_offsets, rt.frame_pos, rt.frame_fwd, rt.frame_up,
            rt.out_offsets, rt.out_target, rt.out_gate_tris, rt.out_gate_norm, rt.out_gate_final,
            rt.in_offsets, rt.in_target, rt.in_gate_tris, rt.in_gate_norm,
            rt.next_sec, rt.chord, rt.branch_metres, rt.branch_exit_offsets, rt.branch_exit_targets,
            rt.shortcut_pref,
            st.active_in_decision, st.done_code, st.clock_now_ms, st.start_at_ms,
            st.pos, st.prev_pos, st.vel, st.ang, st.right, st.fwd, st.up,
            st.gravity, st.special_n, st.staged_f, st.staged_t, st.extra_f,
            st.vis_scale_a, st.ev_scale_pri, st.ev_scale_sec,
            st.wheel_hit, st.wheel_comp, st.wheel_delta, st.wheel_norm,
            st.wheel_avg_norm, st.wheel_surf_vel, st.wheel_aux,
            st.wheel_grounded, st.wheel_obs_hit, st.wheel_surf_code,
            st.wheel_road_factor, st.wheel_rail_id, st.wheel_cmd_kind,
            st.num, st.i32, st.flg, st.speed_slots, st.speed_slot_disabled,
            st.held_mask, st.repress_cd, st.acc_left, st.acc_right, st.acc_raw_drift, st.acc_derived_drift,
            st.acc_drift_started, st.acc_fwd_src, st.acc_rev_src, st.acc_raw_steer,
            st.anim_state, st.anim_entered_at, st.anim_override, st.last_phys_state,
            st.low_speed_reset_at, st.team_q_len, st.state_drifting, st.drift_time, st.drift_dir,
            st.boost_time, st.nitro, st.rail_has_frame, st.active_rail_id,
            st.rail_rel_0, st.rail_rel_1, st.rail_rel_2,
            st.route_sec, st.route_lap, st.route_local_d, st.route_comp_d, st.route_dist,
            st.last_lap, st.last_lap_at_ms, st.race_ms, st.rescues, st.wall_hit_frame,
            rl.rl_section, rl.rl_base, rl.rl_shortcut_bonus, rl.rl_wall, rl.rl_ended,
            rl.rl_race_ms, rl.sc_awarded_lap, rl.rescued_this_frame,
            st.warp_phase, st.warp_start_ms, st.warp_dest_sec, st.warp_pending_rail,
            run_rl_follow,
        ],
        device=st.device,
        stream=stream,
    )
    if st.n_anim > 0 or st.n_mr_tris > 0 or st.n_events > 0:
        wp.launch(
            rl_obstacles_post_frame_kernel,
            dim=st.B,
            block_dim=128,
            inputs=[
                st.n_anim, st.n_nodes, st.n_obs_tris,
                st.active_in_decision, st.done_code, rl.rescued_this_frame, st.clock_now_ms, st.pos,
                sc.anim_node_offset, sc.anim_node_count, sc.anim_mesh_start, sc.anim_mesh_count,
                sc.obs_mesh_tri_off, sc.obs_mesh_tri_cnt, sc.obs_mesh_node_idx, sc.obs_local_verts,
                sc.node_parent, sc.node_base_pos, sc.node_base_scale, sc.node_base_basis,
                sc.node_has_prs, sc.node_prs_phase, sc.node_prs_freq, sc.node_prs_cycle,
                sc.prs_pos_desc, sc.prs_scl_desc, sc.prs_rot_kind, sc.prs_rot_range,
                sc.prs_rot_q_desc, sc.prs_rot_e_desc,
                sc.prs_vec3_times, sc.prs_vec3_vals, sc.prs_quat_times, sc.prs_quat_vals,
                sc.prs_sc_times, sc.prs_sc_vals, sc.prs_sc_in, sc.prs_sc_out,
                st.obs_node_mat, st.obs_prs_anchor, st.obs_prs_prev_cycle, st.obs_prs_rev_half,
                st.obs_anim_paired, st.obs_anim_last_ms, st.obs_anim_reg_center, st.obs_anim_radius,
                st.obs_has_prev, st.obs_cur_mat, st.obs_prev_center, st.obs_cur_norm, st.obs_cur_motion,
                st.obs_active_count, st.obs_active_anim, st.obs_snap_mat, st.obs_snap_inv_mat,
                st.obs_snap_norm, st.obs_snap_motion,
                st.tpl_pra_obs_node_mat, st.tpl_pra_obs_prs_anchor,
                st.tpl_pra_obs_prs_prev_cycle, st.tpl_pra_obs_prs_rev_half,
                st.n_mr_tris, sc.mr_tri_node_idx, sc.mr_local_verts,
                st.mr_cur_verts, st.mr_cur_norm, st.mr_cur_vel, st.mr_prev_ctr, st.mr_last_ms,
                st.tpl_pra_mr_cur_verts, st.tpl_pra_mr_cur_norm, st.tpl_pra_mr_cur_vel,
                st.tpl_pra_mr_prev_ctr, st.tpl_pra_mr_last_ms,
                st.n_events, sc.ev_tri_offset, sc.ev_tri_count, sc.ev_mpt_offset, sc.ev_mpt_count,
                sc.ev_tri_node_idx, sc.ev_tri_local, sc.ev_mpt_node_idx, sc.ev_mpt_local,
                st.ev_armed, st.ev_rearm_anchor, st.ev_residue_since, st.ev_last_ms,
                st.ev_center, st.ev_radius, st.ev_active_cnt, st.ev_active_ids,
                st.ev_cached_pos, st.ev_has_cached, st.ev_tri_verts,
            ],
            device=st.device,
            stream=stream,
        )


@wp.kernel
def rl_mr_pre_step_kernel(
    n_mr_tris: int,
    active_in_decision: wp.array(dtype=int),
    done_code: wp.array(dtype=int),
    clock_now_ms: wp.array(dtype=int),
    mr_tri_node_idx: wp.array(dtype=int),
    mr_local_verts: wp.array2d(dtype=wp.vec3),
    obs_node_mat: wp.array3d(dtype=float),
    mr_cur_verts: wp.array3d(dtype=wp.vec3),
    mr_cur_norm: wp.array2d(dtype=wp.vec3),
    mr_cur_vel: wp.array2d(dtype=wp.vec3),
    mr_prev_ctr: wp.array2d(dtype=wp.vec3),
    mr_last_ms: wp.array(dtype=int),
):
    """Pre-substep MovingTrackSurface.update(now) matching Node kartenv.ts:1055-1059."""
    e = wp.tid()
    if active_in_decision[e] == 0 or done_code[e] != DONE_NONE:
        return
    step_moving_roads(
        e, clock_now_ms[e], n_mr_tris, mr_tri_node_idx, mr_local_verts, obs_node_mat,
        mr_cur_verts, mr_cur_norm, mr_cur_vel, mr_prev_ctr, mr_last_ms,
    )


def launch_mr_pre_step(st: WarpSimState, route: Any = None, stream=None) -> None:
    """Update MovingTrackSurface before substeps (no-op when st.n_mr_tris == 0)."""
    if st.n_mr_tris <= 0:
        return
    sc = st.scene
    wp.launch(
        rl_mr_pre_step_kernel,
        dim=st.B,
        block_dim=128,
        inputs=[
            st.n_mr_tris,
            st.active_in_decision, st.done_code, st.clock_now_ms,
            sc.mr_tri_node_idx, sc.mr_local_verts, st.obs_node_mat,
            st.mr_cur_verts, st.mr_cur_norm, st.mr_cur_vel, st.mr_prev_ctr, st.mr_last_ms,
        ],
        device=st.device,
        stream=stream,
    )


def launch_rl_decision_end(
    rl: WarpRlState,
    lidar: WarpRayGridLidar,
    obs_wp: wp.array,
    final_obs_wp: wp.array,
    rew_wp: wp.array,
    done_wp: wp.array,
    tail_wp: wp.array,
    write_tail: int = 1,
    stream=None,
) -> None:
    st = rl.sim
    rt = st.route
    wp.launch(
        _zero_reset_count_kernel,
        dim=1,
        inputs=[rl.reset_count],
        device=st.device,
        stream=stream,
    )
    lidar.launch_ground_probe(st.B, st.pos, st.below_frac, st.ground_y, rl.reset_mask, use_mask=0, stream=stream)
    lidar.launch_lidar(st.B, st.pos, st.fwd, st.right, st.ground_y, obs_wp, rl.reset_mask, use_mask=0, stream=stream)
    wp.launch(
        rl_decision_end_and_obs_kernel,
        dim=st.B,
        block_dim=128,
        inputs=[
            int(write_tail), rl.reset_queue_cap,
            rl.cfg, st.tuning,
            rt.gate_in_c, rt.gate_in_n, rt.gate_out_c, rt.gate_out_n,
            rt.next_sec, rt.shortcut_pref, rt.chord, rt.branch_metres, rt.sec_dist, rt.jump_hint, rt.finish_reg, rt.finish_fin,
            rl.ksv_times, rl.ksv_progress, rl.ksv_line_prog, rl.ksv_line_x, rl.ksv_line_z,
            rl.ksv_gap_lo, rl.ksv_gap_hi,
            st.pos, st.vel, st.ang, st.right, st.fwd, st.below_frac, st.ground_y,
            st.num, st.i32, st.flg, st.state_drifting, st.drift_time, st.drift_dir,
            st.nitro, st.boost_time, st.clock_now_ms, st.start_at_ms,
            st.route_sec, st.route_lap, st.route_local_d, st.route_dist, st.rescues,
            st.held_mask, st.acc_drift_started, st.repress_cd,
            rl.dec_steer, rl.dec_accel, rl.dec_drift, rl.dec_boost, rl.dec_exceed,
            rl.rl_section, rl.rl_section_before, rl.rl_steps, rl.rl_outcome, rl.rl_official,
            rl.rl_wall, rl.rl_ended, rl.rl_race_ms, rl.rl_best_step, rl.rl_missing_ground,
            rl.rl_rescues_seen, rl.rl_rescues, rl.rl_rescue_grace, rl.rl_guard_lap,
            rl.rl_creep_step, rl.rl_last_race_ms, rl.rl_boosters, rl.rl_mini_boost_act, rl.rl_exceeding,
            rl.rl_prev_steer, rl.rl_prev_accel, rl.rl_prev_drift, rl.rl_prev_boost, rl.rl_prev_exceed,
            rl.rl_base, rl.rl_potential, rl.rl_start, rl.rl_best, rl.rl_progress, rl.rl_speed_kmh,
            rl.rl_last_route_dist, rl.rl_best_dist, rl.rl_creep_progress, rl.rl_gauge, rl.rl_shortcut_bonus,
            rl.exc_active, rl.exc_win, rl.exc_cd, rl.exc_start_kmh, rl.exc_peak_kmh,
            rl.ksv_anchor_ms, rl.ksv_anchor_race_ms,
            rl.dyn_weights, rl.rl_shaping_pot,
            st.rl_link_step, st.rl_link_count,
            rt.sc_target_sec, rt.sc_target_pos, rt.sc_target_radius_sq, rt.sc_deadline_dec, rt.sc_early_fail,
            rl.rl_is_custom_sc, rl.rl_sc_entry, rl.rl_sc_steps, rl.rl_sc_passed, rl.rl_sc_dist,
            obs_wp, final_obs_wp, rew_wp, done_wp, tail_wp, rl.reset_mask,
            rl.reset_ids, rl.reset_count,
            rl.stat_ep_count, rl.stat_outcomes, rl.stat_ep_m_sum, rl.stat_ep_s_sum,
            rl.stat_ep_links_sum,
            rl.stat_sc_episodes, rl.stat_sc_passed, rl.stat_sc_early_fail,
        ],
        device=st.device,
        stream=stream,
    )


def launch_rl_auto_reset(
    rl: WarpRlState,
    lidar: WarpRayGridLidar,
    obs_wp: wp.array,
    force_mode: int = 0,
    use_reset_queue: bool = False,
    stream=None,
) -> None:
    st = rl.sim
    sc = st.scene
    rt = st.route
    use_q = 1 if (use_reset_queue and force_mode == 0) else 0
    q_dim = min(st.B, rl.reset_queue_cap) if use_q != 0 else st.B
    wp.launch(
        rl_auto_reset_kernel,
        dim=q_dim,
        block_dim=128,
        inputs=[
            force_mode, use_q, q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
            rl.cfg, st.tuning, sc.physics_ray_mode,
            sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor, sc.wp_floor_to_orig,
            sc.wp_verts, sc.tri_normals,
            sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
            sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
            st.off_now_ms, st.off_start_at_ms, st.off_pos, st.off_vel, st.off_ang,
            st.off_right, st.off_fwd, st.off_up, st.off_gravity, st.off_special_n,
            st.off_staged_f, st.off_staged_t, st.off_extra_f,
            st.off_wheel_hit, st.off_wheel_comp, st.off_wheel_delta, st.off_wheel_norm,
            st.off_wheel_avg_norm, st.off_wheel_surf_vel, st.off_wheel_aux,
            st.off_wheel_grounded, st.off_wheel_obs_hit, st.off_wheel_surf_code,
            st.off_wheel_road_factor, st.off_wheel_rail_id, st.off_speed_slots,
            st.off_anim_state, st.off_anim_entered, st.off_anim_override, st.off_last_phys,
            st.off_route_sec, st.off_route_lap, st.off_route_local_d, st.off_route_comp_d, st.off_route_dist,
            st.tpl_off_num, st.tpl_off_i32, st.tpl_off_flg,
            st.pra_gravity, st.tpl_pra_num, st.tpl_pra_i32, st.tpl_pra_flg, st.pra_speed_slots,
            rt.sec_length, rt.gate_in_c, rt.gate_in_n, rt.gate_out_c, rt.gate_out_n,
            rt.chord, rt.branch_metres, rt.finish_reg, rt.finish_fin,
            rt.starts_sec, rt.starts_pos, rt.starts_fwd, rt.sc_starts_sec, rt.sc_starts_pos, rt.sc_starts_fwd,
            rt.sc_pos, rt.sc_fwd, rt.sc_sec, rt.sc_speed_mps, rt.sc_gauge, rt.sc_boosters, rt.sc_noise, rt.sc_cdf,
            st.rng_state, rl.reset_mask, rl.reset_is_official,
            st.pos, st.prev_pos, st.vel, st.ang, st.right, st.fwd, st.up,
            st.gravity, st.special_n, st.staged_f, st.staged_t, st.extra_f,
            st.vis_scale_a, st.ev_scale_pri, st.ev_scale_sec,
            st.wheel_hit, st.wheel_comp, st.wheel_delta, st.wheel_norm,
            st.wheel_avg_norm, st.wheel_surf_vel, st.wheel_aux,
            st.wheel_grounded, st.wheel_obs_hit, st.wheel_surf_code,
            st.wheel_road_factor, st.wheel_rail_id, st.wheel_cmd_kind,
            st.num, st.i32, st.flg, st.speed_slots, st.speed_slot_disabled,
            st.held_mask, st.repress_cd, st.acc_left, st.acc_right, st.acc_raw_drift, st.acc_derived_drift,
            st.acc_drift_started, st.acc_fwd_src, st.acc_rev_src, st.acc_raw_steer,
            st.anim_state, st.anim_entered_at, st.anim_override, st.last_phys_state,
            st.clock_now_ms, st.start_at_ms, st.low_speed_reset_at, st.taps, st.team_q_len,
            st.state_drifting, st.drift_time, st.drift_dir, st.boost_time, st.nitro,
            st.rail_has_frame, st.active_rail_id, st.rail_rel_0, st.rail_rel_1, st.rail_rel_2,
            st.route_sec, st.route_lap, st.route_local_d, st.route_comp_d, st.route_dist,
            st.last_lap, st.last_lap_at_ms, st.race_ms, st.rescues, st.done_code, st.wall_hit_frame,
            rl.rl_section, rl.rl_steps, rl.rl_outcome, rl.rl_official, rl.rl_wall, rl.rl_ended,
            rl.rl_race_ms, rl.rl_best_step, rl.rl_missing_ground, rl.rl_rescues_seen, rl.rl_rescues,
            rl.rl_rescue_grace, rl.rl_guard_lap, rl.rl_creep_step, rl.rl_last_race_ms,
            rl.rl_boosters, rl.rl_mini_boost_act, rl.rl_exceeding,
            rl.rl_prev_steer, rl.rl_prev_accel, rl.rl_prev_drift, rl.rl_prev_boost, rl.rl_prev_exceed,
            rl.rl_base, rl.rl_potential, rl.rl_start, rl.rl_best, rl.rl_progress,
            rl.rl_last_route_dist, rl.rl_best_dist, rl.rl_creep_progress, rl.rl_gauge, rl.rl_shortcut_bonus,
            rl.exc_active, rl.exc_win, rl.exc_cd, rl.exc_start_kmh, rl.exc_peak_kmh,
            rl.ksv_anchor_ms, rl.ksv_anchor_race_ms, rl.sc_awarded_lap,
            rl.dyn_weights, rl.rl_shaping_pot,
            st.rl_link_step, st.rl_link_count,
            st.warp_phase, st.warp_start_ms, st.warp_dest_sec, st.warp_pending_rail,
            rl.rl_is_custom_sc, rl.rl_sc_entry, rl.rl_sc_steps, rl.rl_sc_passed, rl.rl_sc_dist,
            rt.sc_target_pos, rt.sc_target_radius_sq,
        ],
        device=st.device,
        stream=stream,
    )
    if st.n_anim > 0 or st.n_mr_tris > 0 or st.n_events > 0:
        wp.launch(
            rl_obs_reset_kernel,
            dim=q_dim,
            block_dim=128,
            inputs=[
                use_q, q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                st.n_anim, st.n_nodes, st.n_obs_tris,
                rl.reset_mask, rl.reset_is_official,
                st.tpl_off_obs_node_mat, st.tpl_off_obs_prs_anchor,
                st.tpl_off_obs_prs_prev_cycle, st.tpl_off_obs_prs_rev_half,
                st.tpl_off_obs_paired, st.tpl_off_obs_last_ms, st.tpl_off_obs_reg_center,
                st.tpl_off_obs_radius, st.tpl_off_obs_has_prev, st.tpl_off_obs_cur_mat,
                st.tpl_off_obs_prev_center, st.tpl_off_obs_cur_norm, st.tpl_off_obs_cur_motion,
                st.tpl_off_obs_active_cnt, st.tpl_off_obs_active_anim,
                st.tpl_off_obs_snap_mat, st.tpl_off_obs_snap_inv,
                st.tpl_off_obs_snap_norm, st.tpl_off_obs_snap_motion,
                st.tpl_pra_obs_node_mat, st.tpl_pra_obs_prs_anchor,
                st.tpl_pra_obs_prs_prev_cycle, st.tpl_pra_obs_prs_rev_half,
                st.obs_node_mat, st.obs_prs_anchor, st.obs_prs_prev_cycle, st.obs_prs_rev_half,
                st.obs_anim_paired, st.obs_anim_last_ms, st.obs_anim_reg_center, st.obs_anim_radius,
                st.obs_has_prev, st.obs_cur_mat, st.obs_prev_center, st.obs_cur_norm, st.obs_cur_motion,
                st.obs_active_count, st.obs_active_anim, st.obs_snap_mat, st.obs_snap_inv_mat,
                st.obs_snap_norm, st.obs_snap_motion,
            ],
            device=st.device,
            stream=stream,
        )
    if st.n_mr_tris > 0:
        wp.launch(
            rl_mr_reset_kernel,
            dim=q_dim,
            block_dim=128,
            inputs=[
                use_q, q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                st.n_mr_tris, rl.reset_mask, rl.reset_is_official,
                st.tpl_off_mr_cur_verts, st.tpl_off_mr_cur_norm, st.tpl_off_mr_cur_vel,
                st.tpl_off_mr_prev_ctr, st.tpl_off_mr_last_ms,
                st.tpl_pra_mr_cur_verts, st.tpl_pra_mr_cur_norm, st.tpl_pra_mr_cur_vel,
                st.tpl_pra_mr_prev_ctr, st.tpl_pra_mr_last_ms,
                st.mr_cur_verts, st.mr_cur_norm, st.mr_cur_vel, st.mr_prev_ctr, st.mr_last_ms,
            ],
            device=st.device,
            stream=stream,
        )
    if st.n_events > 0:
        wp.launch(
            rl_ev_reset_kernel,
            dim=q_dim,
            block_dim=128,
            inputs=[
                use_q, q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                st.n_events, st.n_ev_tris, rl.reset_mask, rl.reset_is_official,
                st.tpl_off_ev_armed, st.tpl_off_ev_rearm_anchor, st.tpl_off_ev_residue_since,
                st.tpl_off_ev_last_ms, st.tpl_off_ev_center, st.tpl_off_ev_radius,
                st.tpl_off_ev_active_cnt, st.tpl_off_ev_active_ids,
                st.tpl_off_ev_cached_pos, st.tpl_off_ev_has_cached, st.tpl_off_ev_tri_verts,
                st.ev_armed, st.ev_rearm_anchor, st.ev_residue_since,
                st.ev_last_ms, st.ev_center, st.ev_radius,
                st.ev_active_cnt, st.ev_active_ids,
                st.ev_cached_pos, st.ev_has_cached, st.ev_tri_verts,
            ],
            device=st.device,
            stream=stream,
        )
    if use_q != 0:
        wp.launch(
            _ground_probe_sparse_kernel,
            dim=q_dim,
            inputs=[
                q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                sc.strict_mode, lidar.fast_lidar, sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor,
                sc.wp_floor_to_orig, sc.wp_verts, sc.tri_min_y, sc.tri_max_y,
                sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                sc.floor_cell_offsets, sc.floor_cell_tris, sc.floor_cell_min_y, sc.floor_cell_max_y,
                st.pos, rl.reset_mask, st.below_frac, st.ground_y,
            ],
            device=st.device,
            stream=stream,
        )
        if sc.strict_mode == 0 and lidar.fast_lidar != 0:
            wp.launch(
                _ray_grid_lidar_sparse_fast_kernel,
                dim=(q_dim, 11),
                inputs=[
                    q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                    sc.mesh_all.id, sc.mesh_floor.id, sc.has_floor, sc.wp_floor_to_orig,
                    st.pos, st.fwd, st.right, st.ground_y,
                    lidar.ray_cos_f32, lidar.ray_sin_f32, lidar.ray_range, lidar.ray_steps,
                    rl.reset_mask, obs_wp,
                ],
                device=st.device,
                stream=stream,
            )
        else:
            wp.launch(
                _ray_grid_lidar_sparse_strict_kernel,
                dim=(q_dim, 11),
                inputs=[
                    q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                    sc.wp_verts, sc.tri_normals, sc.tri_min_y, sc.tri_max_y,
                    sc.cell_x0, sc.cell_y0, sc.cell_w, sc.cell_h,
                    sc.cell_offsets, sc.cell_tris, sc.cell_min_y, sc.cell_max_y,
                    sc.floor_cell_offsets, sc.floor_cell_tris, sc.floor_cell_min_y, sc.floor_cell_max_y,
                    st.pos, st.fwd, st.right, st.ground_y,
                    lidar.ray_cos, lidar.ray_sin, lidar.ray_range, lidar.ray_steps,
                    rl.reset_mask, obs_wp,
                ],
                device=st.device,
                stream=stream,
            )
    else:
        lidar.launch_ground_probe(st.B, st.pos, st.below_frac, st.ground_y, rl.reset_mask, use_mask=1, stream=stream)
        lidar.launch_lidar(st.B, st.pos, st.fwd, st.right, st.ground_y, obs_wp, rl.reset_mask, use_mask=1, stream=stream)
    wp.launch(
        rl_write_obs_masked_kernel,
        dim=q_dim,
        block_dim=128,
        inputs=[
            use_q, q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
            rl.cfg, st.tuning, rl.reset_mask,
            st.pos, st.vel, st.ang, st.right, st.fwd, st.ground_y,
            st.num, st.i32, st.flg, st.state_drifting, st.drift_time, st.drift_dir,
            st.nitro, st.boost_time, st.clock_now_ms, st.start_at_ms,
            st.route_sec, st.route_lap, st.route_local_d,
            rl.rl_section, rl.rl_official, rl.rl_wall,
            rl.rl_prev_steer, rl.rl_prev_accel, rl.rl_prev_drift, rl.rl_prev_boost, rl.rl_prev_exceed,
            rl.rl_speed_kmh,
            rt.next_sec, rt.shortcut_pref, rt.gate_in_c, rt.gate_out_c, rt.gate_out_n,
            rt.jump_hint, rt.finish_reg, rt.finish_fin,
            st.held_mask, st.repress_cd,
            obs_wp,
        ],
        device=st.device,
        stream=stream,
    )
    if rl.cfg.link_obs != 0:
        wp.launch(
            rl_write_link_obs_masked_kernel,
            dim=q_dim,
            block_dim=128,
            inputs=[
                use_q, q_dim, st.B, rl.reset_queue_cap, rl.reset_ids, rl.reset_count,
                st.tuning, rl.reset_mask,
                st.num, st.i32, st.held_mask, st.acc_drift_started, obs_wp,
            ],
            device=st.device,
            stream=stream,
        )
