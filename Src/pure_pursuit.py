"""
F1TENTH Track-Agnostic Adaptive Pure Pursuit Controller
========================================================

Generic controller — no hard-coded waypoint indices.
Curvature-aware lookahead, friction-based speed cap, signed CTE,
mini crash/run logger, argparse CLI.

Author: Tuğrul Kalaycıoğlu — F1TENTH Capstone Project
"""

import gym
import numpy as np
import time
import math
import csv
import os
import sys
import argparse
import collections
import datetime

# =====================================================================
# CONTROLLER PARAMETERS
# =====================================================================
WHEELBASE = 0.33          # F1TENTH axle distance [m]

# Adaptive lookahead: ld_base = clip(L_MIN + K_LOOKAHEAD*v, L_MIN, LD_MAX)
L_MIN = 0.6              # Minimum lookahead distance [m]
K_LOOKAHEAD = 0.15        # Lookahead time horizon [s]
LD_MAX = 4.0              # Maximum lookahead distance [m]
LD_FLOOR = 0.8            # Hard floor on lookahead [m] (prevents steering saturation)
KAPPA_LD_GAIN = 1.5       # Curvature lookahead attenuation gain
LD_RATE = 0.02            # Max lookahead change per step [m] (smooth transitions)

# Steering limits
MAX_STEERING = 0.4189     # Maximum steering angle [rad] (~24°)

# Waypoint tracking
SEARCH_WINDOW = 40        # Local search window (forward-biased: -8 to +SEARCH_WINDOW)

# Speed control
SPEED_SMOOTHING = 0.3     # Exponential smoothing factor for speed commands (0–1)
V_CMD_FLOOR = 3.5         # Default minimum commanded speed [m/s]
V_STALL = 1.5             # Never let friction cap go below this [m/s]
STOP_VEL_THRESHOLD = 0.20 # Near-zero speed detection [m/s]

# Velocity lookahead (speed anticipation)
LOOKAHEAD_VELOCITY_DISTANCE = 8.0  # Look ahead this far [m] for upcoming slow zones
LOOKAHEAD_VELOCITY_POINTS = 16     # ~8.0m / 0.5m waypoint spacing
V_WINDOW_PTS = 5

# Steering-angle speed attenuation
STEER_ATTEN_THRESHOLD = 0.262  # 15° — attenuation kicks in above this [rad]
STEER_SPEED_ATTEN = 0.40       # Max speed reduction fraction at full lock

# Generic steering-load throttle hold (replaces T5/T9/T15 blocks)
STEER_HOLD = 0.17         # Hold throttle when |delta| > this while accelerating [rad]

# Cross-track error (CTE) speed attenuation
CTE_HOLD_THRESHOLD = 0.15   # CTE increase [m] that triggers speed hold
CTE_SPEED_CAP_FACTOR = 0.85 # Cap target speed to this fraction when CTE is growing

# Friction-based speed cap
FRIC_SAFETY = 0.9          # Fraction of mu*g circle used for speed cap
FRIC_PREVIEW = 5.0         # Look-ahead distance for friction cap [m]

# Launch ramp
A_LAUNCH = 3.0             # Launch acceleration limit [m/s²]
DT = 0.01                  # Simulation timestep [s]


# =====================================================================
# HELPER: precompute cumulative arc-length per waypoint
# =====================================================================
def _precompute_ds(waypoints):
    """Return per-segment lengths ds[i] = |wp[i+1] - wp[i]| (wraps)."""
    N = len(waypoints)
    ds = np.empty(N)
    for i in range(N):
        j = (i + 1) % N
        ds[i] = math.hypot(waypoints[j, 0] - waypoints[i, 0],
                           waypoints[j, 1] - waypoints[i, 1])
    return ds


# =====================================================================
# HELPER: max |kappa| within the next dist_m meters from idx
# =====================================================================
def max_kappa_ahead(idx, dist_m, kappas, ds_arr):
    """Max |kappa| over waypoints spanning the next *dist_m* meters."""
    N = len(kappas)
    accum = 0.0
    kmax = abs(kappas[idx])
    j = idx
    while accum < dist_m:
        accum += ds_arr[j % N]
        j += 1
        kmax = max(kmax, abs(kappas[j % N]))
        if j - idx >= N:
            break
    return kmax


# =====================================================================
# SIGNED CTE (perpendicular distance; left-positive)
# =====================================================================
def signed_cte(px, py, waypoints, idx):
    """
    Perpendicular distance to the nearer of segments (idx-1,idx) and (idx,idx+1).
    Sign convention: left of travel direction → positive.
    """
    N = len(waypoints)

    def _seg_cte(i0, i1):
        ax, ay = waypoints[i0]
        bx, by = waypoints[i1]
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-12:
            return math.hypot(px - ax, py - ay), 0.0
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
        proj_x = ax + t * dx
        proj_y = ay + t * dy
        dist = math.hypot(px - proj_x, py - proj_y)
        # Cross product sign: positive = left of A→B
        cross = dx * (py - ay) - dy * (px - ax)
        return dist, cross

    d1, c1 = _seg_cte((idx - 1) % N, idx)
    d2, c2 = _seg_cte(idx, (idx + 1) % N)
    if d1 <= d2:
        return math.copysign(d1, c1)
    return math.copysign(d2, c2)


# =====================================================================
# LOAD RACELINE
# =====================================================================
def load_raceline(filename):
    """Load CSV with columns: x_opt, y_opt, v_target, kappa."""
    if not os.path.exists(filename):
        print(f"CRITICAL ERROR: '{filename}' not found!")
        print("Run raceline_opt.py first to generate the optimized raceline.")
        return None, None, None

    waypoints, v_targets, kappas = [], [], []

    with open(filename, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        has_velocity = len(header) >= 3
        has_kappa = len(header) >= 4
        for row in reader:
            if row:
                waypoints.append([float(row[0]), float(row[1])])
                v_targets.append(float(row[2]) if has_velocity else 3.0)
                kappas.append(float(row[3]) if has_kappa else 0.0)

    N = len(waypoints)
    print(f"✓ Loaded {N} waypoints from '{filename}'")
    if has_velocity:
        v_arr = np.array(v_targets)
        print(f"  Speed range: {v_arr.min():.2f} – {v_arr.max():.2f} m/s")
        print(f"  Mean target speed: {v_arr.mean():.2f} m/s")
    else:
        print("  ⚠ No velocity profile found — using constant 3.0 m/s")

    return np.array(waypoints), np.array(v_targets), np.array(kappas)


# =====================================================================
# FIND CLOSEST WAYPOINT (forward-biased local search)
# =====================================================================
def find_closest_waypoint(pose_x, pose_y, waypoints, last_idx,
                          search_window=SEARCH_WINDOW):
    N = len(waypoints)
    best_idx = last_idx
    best_dist = float('inf')
    for offset in range(-8, search_window + 1):
        idx = (last_idx + offset) % N
        dx = waypoints[idx, 0] - pose_x
        dy = waypoints[idx, 1] - pose_y
        dist = dx * dx + dy * dy
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


# =====================================================================
# FIND LOOKAHEAD TARGET (interpolated)
# =====================================================================
def find_lookahead_target(pose_x, pose_y, waypoints, closest_idx,
                          lookahead_dist):
    N = len(waypoints)
    for j in range(1, N):
        idx = (closest_idx + j) % N
        dx = waypoints[idx, 0] - pose_x
        dy = waypoints[idx, 1] - pose_y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist >= lookahead_dist:
            prev_idx = (closest_idx + j - 1) % N
            prev_dx = waypoints[prev_idx, 0] - pose_x
            prev_dy = waypoints[prev_idx, 1] - pose_y
            prev_dist = math.sqrt(prev_dx * prev_dx + prev_dy * prev_dy)
            if dist - prev_dist > 1e-6:
                t = (lookahead_dist - prev_dist) / (dist - prev_dist)
            else:
                t = 0.5
            t = max(0.0, min(1.0, t))
            target_x = waypoints[prev_idx, 0] + t * (waypoints[idx, 0] - waypoints[prev_idx, 0])
            target_y = waypoints[prev_idx, 1] + t * (waypoints[idx, 1] - waypoints[prev_idx, 1])
            return target_x, target_y, idx
    fallback_idx = (closest_idx + 5) % N
    return waypoints[fallback_idx, 0], waypoints[fallback_idx, 1], fallback_idx


# =====================================================================
# GET TARGET SPEED (velocity lookahead)
# =====================================================================
def get_target_speed(closest_idx, lookahead_idx, v_targets, num_avg=5, v_window_pts=None):
    N = len(v_targets)
    if lookahead_idx >= closest_idx:
        geometric_span = lookahead_idx - closest_idx + num_avg
    else:
        geometric_span = (N - closest_idx + lookahead_idx) + num_avg

    vel_pts = v_window_pts if v_window_pts is not None else V_WINDOW_PTS
    effective_vel_points = vel_pts
    local_speed = v_targets[closest_idx]
    if local_speed > 6.0:
        speed_scale = 1.0 + 0.25 * (local_speed - 6.0)
        effective_vel_points = int(vel_pts * speed_scale)
    span = max(geometric_span, effective_vel_points)
    span = min(span, N // 2)

    indices = [(closest_idx + j) % N for j in range(span)]
    if not indices:
        return v_targets[closest_idx]
    return float(np.min(v_targets[indices]))


# =====================================================================
# PURE PURSUIT STEERING
# =====================================================================
def pure_pursuit_steering(pose_x, pose_y, pose_theta, target_x, target_y,
                          lookahead_dist):
    dx = target_x - pose_x
    dy = target_y - pose_y
    target_angle = math.atan2(dy, dx)
    alpha = target_angle - pose_theta
    alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
    steering = math.atan2(2.0 * WHEELBASE * math.sin(alpha), lookahead_dist)
    steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
    return steering, alpha


# =====================================================================
# MAIN
# =====================================================================
def main():
    global K_LOOKAHEAD, L_MIN, LD_MAX, KAPPA_LD_GAIN, LD_FLOOR, FRIC_SAFETY
    global V_WINDOW_PTS, SPEED_SMOOTHING, FRIC_PREVIEW

    parser = argparse.ArgumentParser(description="F1TENTH Adaptive Pure Pursuit")
    parser.add_argument("--speed-scale", type=float, default=0.6,
                        help="Multiply v_target by this factor (default 0.6)")
    parser.add_argument("--headless", action="store_true",
                        help="Skip rendering and sleep (faster batch runs)")
    parser.add_argument("--ref", type=str, default="Src/Map/optimal_raceline.csv",
                        help="Path to raceline CSV")
    parser.add_argument("--laps", type=int, default=1,
                        help="Number of laps to complete before exiting")
    parser.add_argument("--log-all", action="store_true",
                        help="Write full run log to results/run_*.csv")
    parser.add_argument("--k-lookahead", type=float, default=K_LOOKAHEAD,
                        help=f"Lookahead time horizon [s] (default {K_LOOKAHEAD})")
    parser.add_argument("--l-min", type=float, default=L_MIN,
                        help=f"Minimum lookahead distance [m] (default {L_MIN})")
    parser.add_argument("--ld-max", type=float, default=LD_MAX,
                        help=f"Maximum lookahead distance [m] (default {LD_MAX})")
    parser.add_argument("--kappa-ld-gain", type=float, default=KAPPA_LD_GAIN,
                        help=f"Curvature lookahead attenuation gain (default {KAPPA_LD_GAIN})")
    parser.add_argument("--ld-floor", type=float, default=LD_FLOOR,
                        help=f"Hard floor on lookahead [m] (default {LD_FLOOR})")
    parser.add_argument("--fric-safety", type=float, default=FRIC_SAFETY,
                        help=f"Friction circle safety fraction (default {FRIC_SAFETY})")
    parser.add_argument("--v-window-pts", type=int, default=V_WINDOW_PTS,
                        help=f"Number of waypoints ahead for min target speed (default {V_WINDOW_PTS})")
    parser.add_argument("--speed-smoothing", type=float, default=SPEED_SMOOTHING,
                        help=f"Exponential smoothing coefficient of speed command (default {SPEED_SMOOTHING})")
    parser.add_argument("--fric-preview", type=float, default=FRIC_PREVIEW,
                        help=f"Look-ahead distance for friction cap in meters (default {FRIC_PREVIEW})")
    parser.add_argument("--spawn-offset", type=float, default=0.0,
                        help="Lateral offset of spawn pose in metres, positive = left of heading (default 0.0)")
    parser.add_argument("--spawn-yaw-deg", type=float, default=0.0,
                        help="Heading offset added to spawn yaw in degrees (default 0.0)")
    rec_group = parser.add_mutually_exclusive_group()
    rec_group.add_argument("--record", dest="record", action="store_true", default=None,
                           help="Record run bundle under results/runs/ (default: ON when interactive)")
    rec_group.add_argument("--no-record", dest="record", action="store_false",
                           help="Disable run bundle recording (default: OFF when --headless)")
    panel_group = parser.add_mutually_exclusive_group()
    panel_group.add_argument("--panel", dest="panel", action="store_true", default=None,
                             help="Show live telemetry panel window (default: ON when interactive)")
    panel_group.add_argument("--no-panel", dest="panel", action="store_false",
                             help="Disable live telemetry panel window (default: OFF when --headless)")
    args = parser.parse_args()

    should_record = (not args.headless) if args.record is None else args.record
    should_panel = (not args.headless) if args.panel is None else args.panel
    write_full_log = args.log_all or should_record

    SPEED_SCALE = args.speed_scale
    K_LOOKAHEAD = args.k_lookahead
    L_MIN = args.l_min
    LD_MAX = args.ld_max
    KAPPA_LD_GAIN = args.kappa_ld_gain
    LD_FLOOR = args.ld_floor
    FRIC_SAFETY = args.fric_safety
    V_WINDOW_PTS = args.v_window_pts
    SPEED_SMOOTHING = args.speed_smoothing
    FRIC_PREVIEW = args.fric_preview

    print("=" * 60)
    print("F1TENTH Track-Agnostic Adaptive Pure Pursuit Controller")
    print(f"  speed-scale={SPEED_SCALE}  headless={args.headless}  laps={args.laps}")
    print(f"  k-lookahead={K_LOOKAHEAD}  l-min={L_MIN}  ld-max={LD_MAX}  "
          f"kappa-ld-gain={KAPPA_LD_GAIN}  ld-floor={LD_FLOOR}  fric-safety={FRIC_SAFETY}")
    print(f"  v-window-pts={V_WINDOW_PTS}  speed-smoothing={SPEED_SMOOTHING}  fric-preview={FRIC_PREVIEW}")
    if args.spawn_offset != 0.0 or args.spawn_yaw_deg != 0.0:
        print(f"  spawn-offset={args.spawn_offset} m  spawn-yaw-deg={args.spawn_yaw_deg} deg")
    print("=" * 60)

    # ── Load raceline ──
    waypoints, v_targets, kappas = load_raceline(args.ref)
    if waypoints is None:
        return

    N = len(waypoints)
    ds_arr = _precompute_ds(waypoints)

    # ── Friction coefficient ──
    mu = 1.0489  # default; overwritten if env exposes it

    # ── Initialize simulation environment ──
    env = gym.make('f110_gym:f110-v0', map="Src/Map/Spa_map",
                   map_ext=".png", num_agents=1)
    try:
        mu = env.params['mu']
    except Exception:
        pass
    print(f"  Friction mu={mu:.4f}")

    # ── Initial pose from first 3-5 waypoints ──
    start_x = waypoints[0, 0]
    start_y = waypoints[0, 1]
    n_pts_yaw = min(5, N)
    dx_yaw = np.mean(waypoints[1:n_pts_yaw, 0] - waypoints[0:n_pts_yaw - 1, 0])
    dy_yaw = np.mean(waypoints[1:n_pts_yaw, 1] - waypoints[0:n_pts_yaw - 1, 1])
    start_yaw = math.atan2(dy_yaw, dx_yaw)
    if args.spawn_offset != 0.0:
        start_x -= math.sin(start_yaw) * args.spawn_offset
        start_y += math.cos(start_yaw) * args.spawn_offset
    if args.spawn_yaw_deg != 0.0:
        start_yaw += math.radians(args.spawn_yaw_deg)
    initial_pose = np.array([[start_x, start_y, start_yaw]])

    obs, step_reward, done, info = env.reset(initial_pose)
    if not args.headless:
        env.render()

    print(f"\n🏁 Autonomous racing started!")
    print(f"   Spawn: ({start_x:.2f}, {start_y:.2f}) heading {math.degrees(start_yaw):.1f}°")
    print(f"   Press Ctrl+C to stop\n")

    # ── Control loop state ──
    last_closest_idx = 0
    current_speed_cmd = 0.0
    step_count = 0
    max_speed_achieved = 0.0
    prev_cte_signed = 0.0
    ld_prev = L_MIN  # smoothed lookahead state

    # ── Lap detection (unwrapped progress) ──
    unwrapped = 0
    last_lap_idx = 0
    laps_completed = 0

    # ── Per-lap stats ──
    lap_start_step = 0
    lap_speeds = []
    lap_ctes = []
    lap_times_list = []

    # ── Mini logger & full logger ──
    crash_buffer = collections.deque(maxlen=500)
    full_run_log = []
    run_log_written = False

    def _write_csv(tag, data_rows):
        """Write rows to results/<tag>_s<scale>_k<k_lookahead>..._YYYYMMDD_HHMMSS.csv, ensuring unique filename."""
        os.makedirs("results", exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        extra_parts = ""
        if V_WINDOW_PTS != 16:
            extra_parts += f"_vw{V_WINDOW_PTS}"
        if abs(SPEED_SMOOTHING - 0.3) > 1e-6:
            extra_parts += f"_sm{SPEED_SMOOTHING}"
        if abs(FRIC_PREVIEW - 5.0) > 1e-6:
            extra_parts += f"_fp{FRIC_PREVIEW}"
        if abs(L_MIN - 0.6) > 1e-6:
            extra_parts += f"_lmin{L_MIN}"
        if abs(LD_MAX - 4.0) > 1e-6:
            extra_parts += f"_ldmax{LD_MAX}"
        if abs(KAPPA_LD_GAIN - 1.5) > 1e-6:
            extra_parts += f"_kgain{KAPPA_LD_GAIN}"
        if abs(LD_FLOOR - 0.8) > 1e-6:
            extra_parts += f"_ldfloor{LD_FLOOR}"
        if abs(FRIC_SAFETY - 0.8) > 1e-6:
            extra_parts += f"_fs{FRIC_SAFETY}"
        base_path = f"results/{tag}_s{SPEED_SCALE}_k{K_LOOKAHEAD}{extra_parts}_{ts}.csv"
        path = base_path
        counter = 1
        while os.path.exists(path):
            path = f"results/{tag}_s{SPEED_SCALE}_k{K_LOOKAHEAD}{extra_parts}_{ts}_{counter}.csv"
            counter += 1
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            header = ["sim_t", "x", "y", "theta", "v", "v_cmd",
                      "v_target", "delta", "alpha", "ld",
                      "kappa_prev", "closest_idx", "lookahead_idx",
                      "cte_signed"]
            if args.laps == 2:
                header.append("lap")
            w.writerow(header)
            for row in data_rows:
                w.writerow(row)
        return path

    def _flush_run_log():
        nonlocal run_log_written, full_log_path
        if write_full_log and not run_log_written:
            path = _write_csv("run", full_run_log)
            print(f"   Full run log   : {path}")
            run_log_written = True
            full_log_path = path
            return path
        return full_log_path

    def _print_stop_diagnostics(reason, closest_idx, current_speed_cmd,
                                current_vel, cte_s, collision_flag, pose_x,
                                pose_y, steering, local_kappa, step_count):
        print(f"\n🛑 STOP/TERMINAL: {reason}")
        print(f"   Waypoint index : {closest_idx} / {N}")
        print(f"   Target velocity: {v_targets[closest_idx]:.3f} m/s "
              f"(cmd={current_speed_cmd:.3f}, measured={current_vel:.3f})")
        print(f"   CTE (signed)   : {cte_s:.4f} m")
        print(f"   Collision flag : {collision_flag}")
        print(f"   Position       : ({pose_x:.2f}, {pose_y:.2f})")
        print(f"   Steering       : {math.degrees(steering):+.1f}°")
        print(f"   Local κ        : {local_kappa:.4f} 1/m")
        print(f"   Step           : {step_count}")
        crash_path = _write_csv("crash", crash_buffer)
        print(f"   Crash log      : {crash_path}")
        _flush_run_log()

    run_status = "CRASH"
    full_log_path = None
    final_summary_text = ""

    panel_mod = None
    panel_proc = None
    panel_queue = None
    if should_panel:
        try:
            _analysis_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis")
            if _analysis_dir not in sys.path:
                sys.path.insert(0, _analysis_dir)
            import live_panel as panel_mod
            panel_proc, panel_queue = panel_mod.start_panel(args.ref, SPEED_SCALE, laps=args.laps)
        except Exception:
            panel_proc = None
            panel_queue = None

    try:
        while True:
            # ── Read vehicle state ──
            pose_x = obs['poses_x'][0]
            pose_y = obs['poses_y'][0]
            pose_theta = obs['poses_theta'][0]
            current_vel = obs['linear_vels_x'][0]

            # ── Closest waypoint ──
            closest_idx = find_closest_waypoint(
                pose_x, pose_y, waypoints, last_closest_idx
            )
            last_closest_idx = closest_idx

            # ── Curvature preview ──
            kappa_prev = max_kappa_ahead(closest_idx, 8.0, kappas, ds_arr)
            local_kappa = abs(kappas[closest_idx])

            # ── Curvature-aware smooth lookahead (TASK 3a) ──
            speed_for_ld = max(abs(current_vel), 1.0)
            ld_base = max(L_MIN, min(K_LOOKAHEAD * speed_for_ld, LD_MAX))
            ld_target = max(LD_FLOOR,
                            ld_base / (1.0 + KAPPA_LD_GAIN * kappa_prev))
            ld_delta = max(-LD_RATE, min(LD_RATE, ld_target - ld_prev))
            lookahead_dist = ld_prev + ld_delta
            ld_prev = lookahead_dist

            # ── Lookahead target ──
            target_x, target_y, lookahead_idx = find_lookahead_target(
                pose_x, pose_y, waypoints, closest_idx, lookahead_dist
            )

            # ── Steering ──
            steering, alpha = pure_pursuit_steering(
                pose_x, pose_y, pose_theta,
                target_x, target_y, lookahead_dist
            )

            # ── Target speed (with speed-scale) ──
            target_speed = get_target_speed(
                closest_idx, lookahead_idx, v_targets,
                v_window_pts=V_WINDOW_PTS
            ) * SPEED_SCALE

            # ── Steering-angle speed attenuation ──
            abs_steering = abs(steering)
            if abs_steering > STEER_ATTEN_THRESHOLD:
                atten_ratio = min(
                    (abs_steering - STEER_ATTEN_THRESHOLD) /
                    (MAX_STEERING - STEER_ATTEN_THRESHOLD), 1.0)
                target_speed *= (1.0 - STEER_SPEED_ATTEN * atten_ratio)

            # ── Friction-based speed cap (TASK 3c) ──
            kappa_fric = max_kappa_ahead(closest_idx, FRIC_PREVIEW,
                                         kappas, ds_arr)
            v_fric = math.sqrt(FRIC_SAFETY * mu * 9.81 /
                               max(kappa_fric, 1e-3))
            target_speed = min(target_speed, max(v_fric, V_STALL))

            # ── Dynamic v_floor (shrinks with speed-scale & friction) ──
            v_floor = min(V_CMD_FLOOR * min(1.0, SPEED_SCALE),
                          max(v_fric, V_STALL))

            # ── Cross-track error (signed) ──
            cte_s = signed_cte(pose_x, pose_y, waypoints, closest_idx)
            cte_abs = abs(cte_s)
            is_accelerating = target_speed > current_speed_cmd

            # ── CTE-hold speed attenuation ──
            cte_increasing = cte_abs > abs(prev_cte_signed) + 0.01
            if (cte_increasing and is_accelerating
                    and cte_abs > CTE_HOLD_THRESHOLD):
                target_speed = min(target_speed,
                                   max(current_speed_cmd, v_floor))

            # ── Generic steering-load throttle hold (TASK 3b) ──
            if is_accelerating and abs_steering > STEER_HOLD:
                target_speed = min(target_speed,
                                   max(current_speed_cmd, v_floor))

            # ── Final floor ──
            target_speed = max(target_speed, v_floor)

            prev_cte_signed = cte_s

            # ── Speed command smoothing / launch ramp ──
            if abs(current_vel) < 2.0 and step_count < 200:
                max_launch_v = current_speed_cmd + A_LAUNCH * DT * 2.0
                current_speed_cmd = min(max_launch_v, target_speed)
                current_speed_cmd = max(current_speed_cmd, 1.0)
            else:
                current_speed_cmd = (SPEED_SMOOTHING * current_speed_cmd +
                                     (1.0 - SPEED_SMOOTHING) * target_speed)
                current_speed_cmd = max(current_speed_cmd, v_floor)

            # ── Send action ──
            action = np.array([[steering, current_speed_cmd]])
            obs, step_reward, done, info = env.step(action)
            if not args.headless:
                env.render(mode='human')

            # ── Track statistics ──
            step_count += 1
            max_speed_achieved = max(max_speed_achieved, abs(current_vel))
            lap_speeds.append(abs(current_vel))
            lap_ctes.append(cte_abs)

            # ── Logger ──
            sim_t = step_count * DT
            current_lap_num = laps_completed + 1
            log_row = (
                f"{sim_t:.4f}", f"{pose_x:.4f}", f"{pose_y:.4f}",
                f"{pose_theta:.4f}", f"{current_vel:.4f}",
                f"{current_speed_cmd:.4f}",
                f"{v_targets[closest_idx] * SPEED_SCALE:.4f}",
                f"{steering:.5f}", f"{alpha:.5f}",
                f"{lookahead_dist:.4f}", f"{kappa_prev:.5f}",
                str(closest_idx), str(lookahead_idx),
                f"{cte_s:.5f}"
            )
            if args.laps == 2:
                log_row = log_row + (str(current_lap_num),)
            crash_buffer.append(log_row)
            if write_full_log:
                full_run_log.append(log_row)

            if panel_queue is not None and step_count % 10 == 0:
                try:
                    panel_queue.put_nowait({
                        "sim_t": sim_t,
                        "x": float(pose_x),
                        "y": float(pose_y),
                        "v": float(current_vel),
                        "v_target": float(v_targets[closest_idx] * SPEED_SCALE),
                        "delta": float(steering),
                        "cte": float(cte_s),
                        "closest_idx": int(closest_idx),
                        "lap": int(current_lap_num),
                    })
                except Exception:
                    pass

            collision_flag = bool(info.get('collisions', [False])[0])

            # ── Near-zero speed stall detection ──
            if abs(current_vel) < STOP_VEL_THRESHOLD and step_count > 50:
                _print_stop_diagnostics(
                    f"vehicle near-stop (|v|={abs(current_vel):.3f})",
                    closest_idx, current_speed_cmd, current_vel, cte_s,
                    collision_flag, pose_x, pose_y, steering, local_kappa,
                    step_count)
                break

            # ── Collision ──
            if collision_flag:
                _print_stop_diagnostics(
                    "COLLISION", closest_idx, current_speed_cmd,
                    current_vel, cte_s, collision_flag, pose_x, pose_y,
                    steering, local_kappa, step_count)
                break

            # ── Lap detection ──
            if args.laps == 2:
                gym_laps = int(obs['lap_counts'][0])
                if gym_laps > laps_completed:
                    laps_completed += 1
                    cum_sim_time = step_count * DT
                    lap_dur = (step_count - lap_start_step) * DT
                    lap_times_list.append(lap_dur)
                    mean_v = float(np.mean(lap_speeds)) if lap_speeds else 0.0
                    max_v = float(np.max(lap_speeds)) if lap_speeds else 0.0
                    mean_cte = float(np.mean(lap_ctes)) if lap_ctes else 0.0
                    max_cte = float(np.max(lap_ctes)) if lap_ctes else 0.0
                    print(f"\n🏁 LAP COMPLETED  lap={laps_completed}  "
                          f"sim_time={cum_sim_time:.2f}s  "
                          f"max_v={max_v:.2f}  mean_v={mean_v:.2f}  "
                          f"max_|CTE|={max_cte:.3f}  mean_|CTE|={mean_cte:.3f}  "
                          f"k_lookahead={K_LOOKAHEAD}  l_min={L_MIN}  ld_max={LD_MAX}  "
                          f"kappa_ld_gain={KAPPA_LD_GAIN}  ld_floor={LD_FLOOR}  fric_safety={FRIC_SAFETY}  "
                          f"v_window_pts={V_WINDOW_PTS}  speed_smoothing={SPEED_SMOOTHING}  fric_preview={FRIC_PREVIEW}  "
                          f"lap_time={lap_dur:.2f}s")
                    lap_start_step = step_count
                    lap_speeds.clear()
                    lap_ctes.clear()
                    if laps_completed >= 2:
                        t1, t2 = lap_times_list[0], lap_times_list[1]
                        print(f"FLYING LAP  lap1_standing={t1:.2f}s  lap2_flying={t2:.2f}s  delta={t1 - t2:.2f}s")
                        run_status = "OK"
                        final_summary_text = f"Lap 1: {t1:.2f}s, Lap 2: {t2:.2f}s"
                        print(f"\n✅ Completed {args.laps} lap(s). Exiting cleanly.")
                        full_log_path = _flush_run_log() or full_log_path
                        break
            else:
                delta_idx = ((closest_idx - last_lap_idx + N // 2) % N) - N // 2
                if delta_idx > 0:          # only count forward progress
                    unwrapped += delta_idx
                last_lap_idx = closest_idx

                if unwrapped >= N:
                    unwrapped -= N
                    laps_completed += 1
                    lap_sim_time = (step_count - lap_start_step) * DT
                    mean_v = float(np.mean(lap_speeds)) if lap_speeds else 0.0
                    max_v = float(np.max(lap_speeds)) if lap_speeds else 0.0
                    mean_cte = float(np.mean(lap_ctes)) if lap_ctes else 0.0
                    max_cte = float(np.max(lap_ctes)) if lap_ctes else 0.0
                    print(f"\n🏁 LAP COMPLETED  lap={laps_completed}  "
                          f"sim_time={lap_sim_time:.2f}s  "
                          f"max_v={max_v:.2f}  mean_v={mean_v:.2f}  "
                          f"max_|CTE|={max_cte:.3f}  mean_|CTE|={mean_cte:.3f}  "
                          f"k_lookahead={K_LOOKAHEAD}  l_min={L_MIN}  ld_max={LD_MAX}  "
                          f"kappa_ld_gain={KAPPA_LD_GAIN}  ld_floor={LD_FLOOR}  fric_safety={FRIC_SAFETY}  "
                          f"v_window_pts={V_WINDOW_PTS}  speed_smoothing={SPEED_SMOOTHING}  fric_preview={FRIC_PREVIEW}")
                    lap_start_step = step_count
                    lap_speeds.clear()
                    lap_ctes.clear()
                    if laps_completed >= args.laps:
                        run_status = "OK"
                        final_summary_text = f"sim_time={lap_sim_time:.2f}s, max_|CTE|={max_cte:.3f}m"
                        print(f"\n✅ Completed {args.laps} lap(s). Exiting cleanly.")
                        full_log_path = _flush_run_log() or full_log_path
                        break

            # ── Periodic status log ──
            if step_count % 200 == 0:
                print(f"  Step {step_count:5d} | "
                      f"v={current_vel:5.2f} m/s "
                      f"(target={current_speed_cmd:5.2f}) | "
                      f"steer={math.degrees(steering):+6.1f}° | "
                      f"CTE={cte_s:+.3f} m | "
                      f"ld={lookahead_dist:.2f} | "
                      f"wp={closest_idx}/{N}")

            if not args.headless:
                time.sleep(0.01)

    except KeyboardInterrupt:
        print(f"\n\n⏹ Stopped by user (step {step_count})")
        full_log_path = _flush_run_log() or full_log_path

    full_log_path = _flush_run_log() or full_log_path

    if panel_mod is not None and panel_proc is not None and panel_queue is not None:
        try:
            final_status = "LAP COMPLETED" if run_status == "OK" else "CRASH"
            if not final_summary_text:
                final_summary_text = f"step={step_count}, sim_time={step_count * DT:.2f}s"
            panel_mod.stop_panel(panel_proc, panel_queue, final_status, final_summary_text)
        except Exception:
            pass

    if should_record and full_log_path:
        try:
            _analysis_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis")
            if _analysis_dir not in sys.path:
                sys.path.insert(0, _analysis_dir)
            import run_recorder
            rec_args = vars(args).copy()
            rec_args.update({
                "WHEELBASE": WHEELBASE,
                "MAX_STEERING": MAX_STEERING,
                "V_CMD_FLOOR": V_CMD_FLOOR,
                "V_STALL": V_STALL,
                "STEER_ATTEN_THRESHOLD": STEER_ATTEN_THRESHOLD,
                "STEER_SPEED_ATTEN": STEER_SPEED_ATTEN,
                "STEER_HOLD": STEER_HOLD,
                "CTE_HOLD_THRESHOLD": CTE_HOLD_THRESHOLD,
                "CTE_SPEED_CAP_FACTOR": CTE_SPEED_CAP_FACTOR,
                "A_LAUNCH": A_LAUNCH,
                "DT": DT,
            })
            run_dir = run_recorder.save_run(full_log_path, rec_args, args.ref, run_status)
            if run_dir:
                print(f"   Recorded run   : {run_dir}")
        except Exception as e:
            print(f"WARNING: run_recorder failed: {e}")

    env.close()
    print("Environment closed.")


if __name__ == '__main__':
    main()
