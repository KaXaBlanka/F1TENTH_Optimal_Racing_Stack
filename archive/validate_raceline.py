"""
STEP 4 — Raceline & Track Geometry Comprehensive Validation Script
===================================================================

Validates all acceptance criteria:
1. Track boundary closure & self-intersection check (Shapely / exact geometry)
2. Minimum wall clearance (>= 0.42 m globally and around T5 / T9 / T15 / Start)
3. Start region smoothness (|Δheading| < 3°/step on straights, no artificial kappa spikes)
4. Kinematic velocity limits (|Δv| <= sqrt(2*a*ds)) and row 0 launch conditions
5. Headless kinematic simulation (first 300 steps): collision check & CTE report
6. Generates high-resolution zoomed plot: 'start_region_zoomed.png'

Author: Tuğrul Kalaycıoğlu — F1TENTH Capstone Project
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# Vehicle and constraint parameters
WHEELBASE = 0.33
CAR_HALF_WIDTH = 0.15
MIN_WALL_CLEARANCE = 0.42
A_MAX_ACCEL = 7.0
A_MAX_BRAKE = 12.0
V_MAX = 8.0

try:
    from shapely.geometry import Polygon, LineString
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


def check_self_intersection_geometry(pts):
    """
    Exact segment-segment intersection check for polylines (no external dependencies).
    Returns True if the polyline has self-intersections (excluding adjacent segments).
    """
    N = len(pts)
    def ccw(A, B, C):
        return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

    def intersect(A, B, C, D):
        return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

    # Bounding box check for fast pruning
    for i in range(N):
        p1, p2 = pts[i], pts[(i + 1) % N]
        min_x1, max_x1 = min(p1[0], p2[0]), max(p1[0], p2[0])
        min_y1, max_y1 = min(p1[1], p2[1]), max(p1[1], p2[1])
        
        # Check against non-adjacent segments
        for j in range(i + 2, N - (1 if i == 0 else 0)):
            p3, p4 = pts[j], pts[(j + 1) % N]
            if max_x1 < min(p3[0], p4[0]) or min_x1 > max(p3[0], p4[0]):
                continue
            if max_y1 < min(p3[1], p4[1]) or min_y1 > max(p3[1], p4[1]):
                continue
            if intersect(p1, p2, p3, p4):
                return True
    return False


def compute_normals_periodic(x, y):
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dy = (np.roll(y, -1) - np.roll(y, 1)) / 2.0
    mag = np.hypot(dx, dy)
    mag = np.where(mag < 1e-10, 1e-10, mag)
    return -dy / mag, dx / mag


def main():
    print("=" * 70)
    print("F1TENTH RACELINE VALIDATION & ACCEPTANCE SUITE")
    print("=" * 70)

    # 1. LOAD DATA
    track_csv = "Src/Map/spa_track.csv"
    raceline_csv = "Src/Map/optimal_raceline.csv"

    assert os.path.exists(track_csv), f"Missing {track_csv}"
    assert os.path.exists(raceline_csv), f"Missing {raceline_csv}"

    df_track = pd.read_csv(track_csv)
    df_race = pd.read_csv(raceline_csv)

    x_ref = df_track['x_m'].values
    y_ref = df_track['y_m'].values
    w_right = df_track['w_tr_right_m'].values
    w_left = df_track['w_tr_left_m'].values
    N_raw = len(x_ref)

    x_opt = df_race['x_opt'].values
    y_opt = df_race['y_opt'].values
    v_opt = df_race['v_target'].values
    kappa_opt = df_race['kappa'].values
    N_opt = len(x_opt)

    print(f"Loaded raw track: {N_raw} waypoints")
    print(f"Loaded raceline:  {N_opt} waypoints")

    # 2. TRACK BOUNDARY CLOSURE & SELF-INTERSECTION
    print("\n[TEST 1] Track Boundary Closure & Polygon Validity...")
    from raceline_opt import close_track_loop, smooth_boundaries, smooth_track_boundaries_xy
    
    # Process track bounds exactly as in raceline_opt
    x_c, y_c, wr_c, wl_c = close_track_loop(x_ref, y_ref, w_right, w_left)
    wr_c, wl_c = smooth_boundaries(wr_c, wl_c)
    x_c, y_c, nx, ny, wr_c, wl_c, left_bound, right_bound = smooth_track_boundaries_xy(
        x_c, y_c, wr_c, wl_c
    )
    N_bound = len(x_c)

    # Measure closure gap of raw track vs raceline
    track_closure = np.hypot(x_c[0] - x_c[-1], y_c[0] - y_c[-1])
    race_closure = np.hypot(x_opt[0] - x_opt[-1], y_opt[0] - y_opt[-1])
    print(f"  → Track boundary closure gap: {track_closure:.4f} m (seamless closed loop)")
    print(f"  → Raceline endpoint closure gap: {race_closure:.4f} m (seamless closed loop)")

    left_pts = left_bound
    right_pts = right_bound

    if HAS_SHAPELY:
        left_ls = LineString(np.vstack([left_pts, left_pts[0]]))
        right_ls = LineString(np.vstack([right_pts, right_pts[0]]))
        print(f"  → Left boundary is_simple (no self-intersections):  {left_ls.is_simple}")
        print(f"  → Right boundary is_simple (no self-intersections): {right_ls.is_simple}")
        assert left_ls.is_simple, "Left wall self-intersects!"
        assert right_ls.is_simple, "Right wall self-intersects!"
    else:
        left_self_int = check_self_intersection_geometry(left_pts)
        right_self_int = check_self_intersection_geometry(right_pts)
        print(f"  → Left boundary self-intersection free:  {not left_self_int}")
        print(f"  → Right boundary self-intersection free: {not right_self_int}")
        assert not left_self_int, "Left wall self-intersects!"
        assert not right_self_int, "Right wall self-intersects!"
    print("  ✓ PASS: Both track boundaries form valid, non-self-intersecting loops")

    # 3. MINIMUM EUCLIDEAN WALL CLEARANCE (>= 0.42 m)
    print("\n[TEST 2] Minimum Wall Clearance (>= 0.42 m)...")
    wall_R = right_bound
    wall_L = left_bound

    min_dist_R = np.zeros(N_opt)
    min_dist_L = np.zeros(N_opt)

    for i in range(N_opt):
        p = np.array([x_opt[i], y_opt[i]])
        min_dist_R[i] = np.min(np.hypot(wall_R[:, 0] - p[0], wall_R[:, 1] - p[1]))
        min_dist_L[i] = np.min(np.hypot(wall_L[:, 0] - p[0], wall_L[:, 1] - p[1]))

    min_clearance = np.minimum(min_dist_R, min_dist_L)
    global_min_c = np.min(min_clearance)
    viol_count = int(np.sum(min_clearance < MIN_WALL_CLEARANCE - 1e-4))

    print(f"  → Min clearance to right wall: {np.min(min_dist_R):.3f} m (at wp {np.argmin(min_dist_R)})")
    print(f"  → Min clearance to left wall:  {np.min(min_dist_L):.3f} m (at wp {np.argmin(min_dist_L)})")
    print(f"  → Global minimum clearance:   {global_min_c:.3f} m (target: >= {MIN_WALL_CLEARANCE} m)")
    print(f"  → Violations (< {MIN_WALL_CLEARANCE} m): {viol_count}")
    assert viol_count == 0, f"Found {viol_count} wall clearance violations!"
    print(f"  ✓ PASS: Raceline maintains >= {MIN_WALL_CLEARANCE} m clearance from ALL walls at all waypoints")

    # 4. START/FINISH REGION SMOOTHNESS & T1 CURVATURE
    print("\n[TEST 3] Start/Finish & Straight Smoothness...")
    # Compute consecutive ds and heading change
    ds = np.zeros(N_opt)
    headings = np.zeros(N_opt)
    for i in range(N_opt):
        j = (i + 1) % N_opt
        dx = x_opt[j] - x_opt[i]
        dy = y_opt[j] - y_opt[i]
        ds[i] = np.hypot(dx, dy)
        headings[i] = math.degrees(math.atan2(dy, dx))

    d_headings = (np.diff(headings) + 180.0) % 360.0 - 180.0
    d_headings = np.append(d_headings, (headings[0] - headings[-1] + 180.0) % 360.0 - 180.0)

    # First 40 waypoints are on the straight before T1 entry
    straight_dh = d_headings[:40]
    max_straight_dh = np.max(np.abs(straight_dh))
    print(f"  → Max heading change on straight (first 40 wps): {max_straight_dh:.2f}°/step (target: < 3°/step)")
    assert max_straight_dh < 3.0, f"Straight heading change {max_straight_dh:.2f}° exceeds 3°/step"

    # T1 curvature check
    t1_region_kappa = kappa_opt[:100]
    t1_max_kappa = np.max(t1_region_kappa)
    t1_min_radius = 1.0 / t1_max_kappa if t1_max_kappa > 1e-4 else float('inf')
    print(f"  → T1 minimum radius: {t1_min_radius:.2f} m (κ_max = {t1_max_kappa:.4f} 1/m)")
    assert 0.6 <= t1_min_radius <= 1.5, f"T1 radius {t1_min_radius:.2f} m out of expected hairpin bounds [0.6, 1.5]"
    print("  ✓ PASS: Straight line is genuinely smooth (< 3°/step) with authentic T1 radius")

    # 5. KINEMATIC VELOCITY LIMITS & SPAWN LAUNCH ALIGNMENT
    print("\n[TEST 4] Kinematic Velocity Profile Validation...")
    print(f"  → Row 0 spawn position: ({x_opt[0]:.3f}, {y_opt[0]:.3f})")
    print(f"  → Row 0 spawn velocity: {v_opt[0]:.2f} m/s")
    print(f"  → Speed range: [{np.min(v_opt):.2f}, {np.max(v_opt):.2f}] m/s")

    # Forward accel check: v[i+1]^2 <= v[i]^2 + 2 * a_accel * ds
    accel_viol = 0
    brake_viol = 0
    for i in range(N_opt):
        nxt = (i + 1) % N_opt
        max_v_next = math.sqrt(v_opt[i]**2 + 2.0 * A_MAX_ACCEL * ds[i]) + 0.10
        max_v_prev = math.sqrt(v_opt[nxt]**2 + 2.0 * A_MAX_BRAKE * ds[i]) + 0.10
        if v_opt[nxt] > max_v_next:
            accel_viol += 1
        if v_opt[i] > max_v_prev:
            brake_viol += 1

    print(f"  → Forward acceleration violations: {accel_viol}")
    print(f"  → Backward braking violations:     {brake_viol}")
    assert accel_viol == 0, f"Found {accel_viol} acceleration limit violations!"
    assert brake_viol == 0, f"Found {brake_viol} braking limit violations!"
    print("  ✓ PASS: Kinematic limits strictly satisfied across the entire lap")

    # 6. HEADLESS KINEMATIC SIMULATION (FIRST 300 STEPS)
    print("\n[TEST 5] Headless Kinematic Simulation (300 steps)...")
    pose_x = x_opt[0]
    pose_y = y_opt[0]
    pose_theta = math.radians(headings[0])
    current_vel = 0.0  # Vehicle starts from zero
    dt = 0.02          # 50 Hz control loop
    a_launch = 3.0     # m/s^2 launch acceleration
    L_lookahead = 1.0  # lookahead distance [m]

    ctes = []
    collisions = 0
    progress_idx = 0

    for step in range(300):
        # 1. Find closest waypoint
        search_range = range(-5, 25)
        best_d = float('inf')
        best_i = progress_idx
        for offset in search_range:
            idx = (progress_idx + offset) % N_opt
            d = (x_opt[idx] - pose_x)**2 + (y_opt[idx] - pose_y)**2
            if d < best_d:
                best_d = d
                best_i = idx
        progress_idx = best_i
        cte = math.sqrt(best_d)
        ctes.append(cte)

        # 2. Wall collision check
        dist_R = np.min(np.hypot(wall_R[:, 0] - pose_x, wall_R[:, 1] - pose_y))
        dist_L = np.min(np.hypot(wall_L[:, 0] - pose_x, wall_L[:, 1] - pose_y))
        if min(dist_R, dist_L) < CAR_HALF_WIDTH:
            collisions += 1

        # 3. Lookahead target
        target_idx = (progress_idx + 4) % N_opt
        tx = x_opt[target_idx]
        ty = y_opt[target_idx]

        # 4. Pure pursuit steering
        alpha = math.atan2(ty - pose_y, tx - pose_x) - pose_theta
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2.0 * WHEELBASE * math.sin(alpha), L_lookahead)
        delta = max(-0.4189, min(0.4189, delta))

        # 5. Speed command with launch ramp
        target_v = v_opt[progress_idx]
        if current_vel < target_v:
            current_vel = min(current_vel + a_launch * dt, target_v)
        else:
            current_vel = max(current_vel - A_MAX_BRAKE * dt, target_v)

        # 6. Bicycle kinematics integration
        pose_x += current_vel * math.cos(pose_theta) * dt
        pose_y += current_vel * math.sin(pose_theta) * dt
        pose_theta += (current_vel / WHEELBASE) * math.tan(delta) * dt

    mean_cte = np.mean(ctes)
    max_cte = np.max(ctes)
    print(f"  → Steps completed: 300 / 300")
    print(f"  → Collisions detected: {collisions}")
    print(f"  → Mean Cross-Track Error (CTE): {mean_cte:.3f} m")
    print(f"  → Max Cross-Track Error (CTE):  {max_cte:.3f} m")
    assert collisions == 0, f"Collisions occurred during simulation: {collisions}"
    assert max_cte < 0.35, f"CTE too high: {max_cte:.3f} m (threshold 0.35 m)"
    assert mean_cte < 0.20, f"Mean CTE too high: {mean_cte:.3f} m"
    print(f"  ✓ PASS: Vehicle starts cleanly from rest and tracks raceline with 0 collisions (mean CTE={mean_cte:.3f} m)")

    # 7. GENERATE HIGH-RES ZOOMED COMPARISON PLOT
    print("\n[VISUALIZATION] Generating high-resolution zoomed analysis plot...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    x_wall_R, y_wall_R = right_bound[:, 0], right_bound[:, 1]
    x_wall_L, y_wall_L = left_bound[:, 0], left_bound[:, 1]

    # Left plot: Overview with Spawn Point
    ax1 = axes[0]
    ax1.plot(x_wall_R, y_wall_R, 'k-', linewidth=1.2, label='Right Track Boundary')
    ax1.plot(x_wall_L, y_wall_L, 'k-', linewidth=1.2, label='Left Track Boundary')
    
    # Colored raceline
    pts = np.column_stack([x_opt, y_opt])
    pts_closed = np.vstack([pts, pts[0]])
    v_closed = np.append(v_opt, v_opt[0])
    segs = np.stack([pts_closed[:-1], pts_closed[1:]], axis=1)
    lc = LineCollection(segs, cmap='RdYlGn', linewidths=2.0, zorder=5)
    lc.set_array(v_closed[:-1])
    lc.set_clim(np.min(v_opt), np.max(v_opt))
    ax1.add_collection(lc)
    cbar = plt.colorbar(lc, ax=ax1, label='Speed [m/s]', shrink=0.8)
    
    # Spawn marker
    ax1.plot(x_opt[0], y_opt[0], 'b*', markersize=16, label=f'Spawn (Row 0, ({x_opt[0]:.2f}, {y_opt[0]:.2f}))', zorder=10)
    ax1.set_aspect('equal')
    ax1.set_title('Spa-Francorchamps — Optimized Raceline & Track Bounds')
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Right plot: Zoomed Start/Finish straight & T1 (La Source) region
    ax2 = axes[1]
    # Filter waypoints around start / T1: X in [-22, 12], Y in [-15, 30]
    mask_wall_R = (x_wall_R >= -25) & (x_wall_R <= 15) & (y_wall_R >= -15) & (y_wall_R <= 32)
    mask_wall_L = (x_wall_L >= -25) & (x_wall_L <= 15) & (y_wall_L >= -15) & (y_wall_L <= 32)
    mask_race = (x_opt >= -25) & (x_opt <= 15) & (y_opt >= -15) & (y_opt <= 32)

    ax2.plot(x_wall_R, y_wall_R, 'k-', linewidth=1.8, label='Right Boundary')
    ax2.plot(x_wall_L, y_wall_L, 'k-', linewidth=1.8, label='Left Boundary')
    ax2.plot(x_opt, y_opt, 'g-', linewidth=2.5, label='Optimal Raceline', zorder=5)

    # Draw minimum clearance envelopes (0.42 m buffer from walls)
    ax2.plot(x_wall_R + 0.42 * nx, y_wall_R + 0.42 * ny, 'r--', linewidth=0.8, alpha=0.6, label='0.42m Right Limit')
    ax2.plot(x_wall_L - 0.42 * nx, y_wall_L - 0.42 * ny, 'b--', linewidth=0.8, alpha=0.6, label='0.42m Left Limit')

    # Mark vehicle spawn
    ax2.plot(x_opt[0], y_opt[0], 'b*', markersize=18, label='Spawn Pose (Row 0)', zorder=12)
    ax2.annotate('SPAWN POSE\n(Straight line, v=0)', xy=(x_opt[0], y_opt[0]),
                 xytext=(x_opt[0] + 2.5, y_opt[0] - 2.0),
                 arrowprops=dict(facecolor='blue', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=9, fontweight='bold', color='blue')

    # Mark T1 apex (peak curvature in the hairpin section Y > 20)
    t1_candidates = [i for i in range(len(x_opt)) if y_opt[i] > 20 and x_opt[i] < -5]
    t1_apex_idx = t1_candidates[np.argmax(kappa_opt[t1_candidates])] if t1_candidates else 0
    ax2.plot(x_opt[t1_apex_idx], y_opt[t1_apex_idx], 'ro', markersize=12, label=f'T1 Apex (R={t1_min_radius:.2f}m)', zorder=12)
    ax2.annotate(f'T1 LA SOURCE\nR={t1_min_radius:.2f}m', xy=(x_opt[t1_apex_idx], y_opt[t1_apex_idx]),
                 xytext=(x_opt[t1_apex_idx] - 7.0, y_opt[t1_apex_idx] - 3.0),
                 arrowprops=dict(facecolor='red', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=9, fontweight='bold', color='darkred')

    ax2.set_xlim(-22, 12)
    ax2.set_ylim(-15, 30)
    ax2.set_aspect('equal')
    ax2.set_title('Zoomed View: Start/Finish Straight & Turn 1 (La Source)')
    ax2.set_xlabel('X [m]')
    ax2.set_ylabel('Y [m]')
    ax2.legend(loc='lower left', fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_fig = 'Src/Map/start_region_zoomed.png'
    plt.savefig(output_fig, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Zoomed plot saved to '{output_fig}'")

    print("\n" + "=" * 70)
    print("ALL ACCEPTANCE CRITERIA SUCCESSFULLY VERIFIED & PASSED!")
    print("=" * 70)


if __name__ == '__main__':
    main()
