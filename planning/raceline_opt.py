"""
F1TENTH Minimum Curvature Raceline Optimizer with Velocity Profiling
====================================================================

Solves the Quadratic Program:
    min_α  α^T · Q_κ · α
    s.t.   -(w_right - margin) ≤ α ≤ (w_left - margin)

Where Q_κ encodes the second-order finite differences (curvature approximation)
with periodic boundary conditions for closed-circuit tracks.

After computing the optimal geometric path, this module:
1. Fits cubic splines for smooth curvature estimation
2. Computes friction-limited cornering speeds: v_max = sqrt(μ·g / κ)
3. Runs forward-backward integration respecting acceleration/braking limits
4. Outputs a complete raceline CSV: (x_opt, y_opt, v_target, kappa)

Author: Tuğrul Kalaycıoğlu — F1TENTH Capstone Project
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import osqp
from scipy import sparse
from scipy.interpolate import CubicSpline, CubicHermiteSpline
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from scipy.signal import savgol_filter

# =====================================================================
# VEHICLE PARAMETERS (from f1tenth_gym dynamic_models.py)
# =====================================================================
MU = 1.0489            # Tire-road friction coefficient
G = 9.81               # Gravitational acceleration [m/s²]
CAR_SAFETY_MARGIN = 0.50  # Half car width + clearance [m] (global OSQP boundary margin)
SCURVE_SAFETY_MARGIN = 0.60  # Extra margin for S-curve / Raidillon sections [m]
SCURVE_SPREAD = 8           # Spread S-curve margin to ± this many waypoints around sign-flips

# ═══════════════════════════════════════════════════════════════
# SPA CORNER APEX INDICES — Official F1 Spa-Francorchamps layout
# Manually calibrated (NOT pure curvature-peak detection) so that
# T3/T4/T5 sit correctly through the short Eau Rouge→Raidillon complex.
# ═══════════════════════════════════════════════════════════════
CORNER_APEX = {
    1: 30,    # La Source hairpin
    2: 100,   # Top-left downhill toward Eau Rouge
    3: 148,   # Eau Rouge entry — bottom LEFT curve
    4: 165,   # Raidillon — middle uphill climb
    5: 180,   # Raidillon CREST sharp bend (visual crest; CRASH POINT)
    6: 200,   # Kemmel Straight start (ex-crest flatten)
    7: 347,   # Les Combes
    8: 359,   # Malmedy (mid chicane)
    9: 383,   # Malmedy
    10: 448,  # Bruxelles hairpin
    11: 473,  # Bruxelles exit
    12: 566,  # Pouhon
    13: 613,  # Pouhon / Clubhouse
    14: 689,  # Fagnes / Campus
    15: 738,  # Stavelot
    16: 768,  # Courbe Paul Frère
    17: 826,  # Blanchimont approach
    18: 929,  # Blanchimont
    19: 989,  # Bus Stop approach
    20: 1021, # Bus Stop chicane
}

# ── Turn 1 (La Source) — widen entry, raise hairpin speed ──
T1_APEX = CORNER_APEX[1]
T1_ENTRY_START = 5             # Stay outer / delay turn-in earlier
T1_ENTRY_END = 28
T1_OUTER_IS_LEFT = True        # Right-hander → outer = left (+α)
T1_ENTRY_ALPHA_BIAS = 0.25     # Extra outward α on entry [m]

# ── Official Turn 5 (Raidillon CREST sharp bend) — WALL CLEARANCE FIX ──
# Label at visual crest (T5_APEX=180); safety covers mid-uphill → early Kemmel
# including the narrow right-wall pinch (~wp 210–220).
T5_APEX = CORNER_APEX[5]
T5_EXIT_START = 160            # Mid Raidillon → crest approach
T5_EXIT_END = 230              # Past crest into Kemmel entry
SAFETY_MARGIN_RIGHT_T5 = 0.50  # OSQP right-boundary margin [m]
T5_RIGHT_CLEARANCE_MIN = 0.45  # Hard Euclidean floor vs right wall [m]
T5_VISUAL_GAP = 0.70           # Bilateral gap for clear white space on plot [m]

# ── Turns 7–9 (Les Combes & Malmedy) — local velocity boost ──
T7_START, T7_END = 335, 355
T8_START, T8_END = 355, 372
T9_START, T9_END = 372, 395
COMBES_BOOST = 1.2             # +m/s through T7–T9 complex

# ── Turn 9 (Malmedy) exit — hold throttle until κ unwound ──
# Right-hander: apex ~383, exit onto Rivage approach (T10)
T9_APEX = CORNER_APEX[9]
T9_EXIT_START = 385            # Exit unwind / acceleration zone
T9_EXIT_END = 405              # Pointed toward Turn 10 (Bruxelles)
T9_KAPPA_STRAIGHT = 0.05       # Hold a_x = 0 until κ drops below this [1/m]
T9_OUTER_IS_LEFT = True        # Right-hander exit → outer = left wall
SAFETY_MARGIN_T9 = 0.45        # Minimum outer-wall clearance on T9 exit [m]

# ── Turns 10–11 (Bruxelles) — outward T10 exit → wider T11 entry ──
# T10 right-hander, T11 left-hander: bias path to RIGHT (T11 outer) on T10 exit
T10_APEX = CORNER_APEX[10]
T10_EXIT_START = 448
T10_EXIT_END = 470             # Setup corridor into T11
T11_APEX = CORNER_APEX[11]
T11_ENTRY_START = 455
T11_ENTRY_END = 472
T10_T11_OUTER_IS_LEFT = False  # Push toward right wall for wider T11 entry

# ── Turn 15 (Stavelot) local overrides ──
# Right-hander: entry ~725, apex ~738, exit ~742–760 onto Courbe Paul Frère
SAFETY_MARGIN_T15 = 0.50       # Local safety margin along Turn 15 exit [m]
T15_EXIT_INWARD_BIAS = 0.20    # Extra inward pull from outer wall when width allows [m]
T15_ENTRY = 725
T15_APEX = CORNER_APEX[15]
T15_EXIT_START = 742           # Exit unwind / acceleration zone start
T15_EXIT_END = 765             # Fully pointed toward Turn 16
T15_ZONE_START = 725           # Full corner envelope (entry→exit)
T15_ZONE_END = 770
T15_KAPPA_STRAIGHT = 0.05      # Hold a_x = 0 until κ drops below this [1/m]
T15_OUTER_IS_LEFT = True       # Stavelot exit outer wall is the left boundary
T15_NARROW_EXIT_START = 744    # Pinch where outer half-width ≈ 0.5 m
T15_NARROW_EXIT_END = 755

V_MAX = 8.0            # Maximum allowed speed [m/s] (conservative for safety)
V_MIN = 1.5            # Minimum speed — never slower than this [m/s]
V_FLOOR = 3.5          # Strict global floor for all waypoints [m/s] (prevents stop/stall)
A_MAX_ACCEL = 7.0      # Maximum longitudinal acceleration [m/s²]
A_MAX_BRAKE = 8.0      # Maximum braking deceleration [m/s²] (gym cap ~9.51; 15% margin)
BRAKE_ANTICIPATION_POINTS = 18  # Look-ahead shift for braking zones [waypoints] (~9 m, aggressive pre-corner braking)
EXIT_SMOOTH_WINDOW = 9  # Smoothing window for acceleration zone exit [waypoints]
KAPPA_MAX_THRESHOLD = 0.35  # Curvature above which acceleration is heavily restricted [1/m]
BOUNDARY_SMOOTH_WINDOW = 7  # Window size for smoothing noisy wall distances
BOUNDARY_XY_WINDOW = 11      # Savitzky–Golay window for bound X/Y (odd, reduced from 41 to prevent position shift)
BOUNDARY_XY_POLYORDER = 3   # Polynomial order for boundary XY smoothing
BOUNDARY_XY_GAUSS_SIGMA = 1.0  # Gaussian polish on wall polylines [waypoints] (reduced from 2.5)
MIN_WALL_CLEARANCE = 0.42  # Absolute minimum Euclidean distance to ANY wall [m] (global hard floor)
MAP_PNG = 'Src/Map/Spa_map.png'    # Occupancy map used as the ground truth for wall clearance
MAP_YAML = 'Src/Map/Spa_map.yaml'
MAP_CLEARANCE_M = 0.41     # Min distance from the path to the real map wall [m] (0 disables the map constraint)
HAIRPIN_KAPPA_THRESHOLD = 0.35  # Curvature above which a section is classified as hairpin [1/m]
V_HAIRPIN_MAX = 3.8        # Hard speed cap for hairpin sections [m/s] (raised for La Source)
HAIRPIN_BRAKE_EXTRA = 20   # Extra braking anticipation before hairpin entry [waypoints] (~10 m)
START_OFFSET_M = 25.35     # Metres before the first track waypoint where the spawn row is placed


def wrap_index_range(N, start, end):
    """Inclusive waypoint index list that may wrap across the lap closure."""
    start = int(start) % N
    end = int(end) % N
    if start <= end:
        return list(range(start, end + 1))
    return list(range(start, N)) + list(range(0, end + 1))


def map_clearance_bounds(x_ref, y_ref, nx, ny, w_right, w_left, clearance,
                         map_png=MAP_PNG, map_yaml=MAP_YAML, K=4, pad_px=18, step=0.02):
    """
    Lateral bounds [lo, hi] per reference point (offset along the normal, + = left)
    such that the distance from the offset point to the nearest wall of the
    occupancy map is >= clearance.

    The track widths used by the QP come from sparse ray-casting and a smoothing
    step, so sharp convex wall corners (hairpin apex) can be missed by tenths of a
    metre. This measures the real map instead: sub-pixel Euclidean distance
    (free mask upsampled K times, local crops), sampled every `step` metres along
    each normal. The interval is the connected set around the best-clearance point
    where clearance holds; where the corridor is narrower than 2*clearance the
    bound collapses to the point with the largest clearance.

    Returns (lo, hi, n_tight) with n_tight = number of points where the corridor
    cannot satisfy the requested clearance.
    """
    import yaml
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, map_coordinates
    with open(map_yaml, 'r') as f:
        meta = yaml.safe_load(f)
    res = float(meta['resolution'])
    ox, oy = float(meta['origin'][0]), float(meta['origin'][1])
    free = np.array(Image.open(map_png).convert('L')) >= 200
    H, W = free.shape
    N = len(x_ref)
    lo = np.zeros(N)
    hi = np.zeros(N)
    n_tight = 0
    for i in range(N):
        betas = np.arange(-(w_right[i] + 0.3), w_left[i] + 0.3 + step, step)
        px = x_ref[i] + betas * nx[i]
        py = y_ref[i] + betas * ny[i]
        col_f = (px - ox) / res
        row_f = H - (py - oy) / res
        r0 = max(int(np.floor(row_f.min())) - pad_px, 0)
        r1 = min(int(np.ceil(row_f.max())) + pad_px + 1, H)
        c0 = max(int(np.floor(col_f.min())) - pad_px, 0)
        c1 = min(int(np.ceil(col_f.max())) + pad_px + 1, W)
        crop = free[r0:r1, c0:c1]
        if r1 <= r0 or c1 <= c0 or crop.all():
            lo[i], hi[i] = betas[0], betas[-1]
            continue
        up = np.kron(crop, np.ones((K, K), dtype=bool))
        du = distance_transform_edt(up) * (res / K)
        g = map_coordinates(du, [(row_f - r0) * K - 0.5, (col_f - c0) * K - 0.5],
                            order=1, mode='nearest')
        j = int(np.argmax(g))
        if g[j] < clearance:
            lo[i] = hi[i] = betas[j]
            n_tight += 1
            continue
        jl = j
        while jl > 0 and g[jl - 1] >= clearance:
            jl -= 1
        jr = j
        while jr < len(betas) - 1 and g[jr + 1] >= clearance:
            jr += 1
        lo[i], hi[i] = betas[jl], betas[jr]
    return lo, hi, n_tight


def compute_normals(x, y):
    """
    Compute unit normal vectors perpendicular to the path tangent.
    Uses periodic central differences so that wp 0 and wp N-1 get the
    same quality normals as interior points (closed-loop track).
    
    Returns:
        nx, ny: Arrays of unit normal components (pointing left of travel direction)
    """
    # Periodic central differences: avoids one-sided errors at endpoints
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dy = (np.roll(y, -1) - np.roll(y, 1)) / 2.0
    
    mag = np.hypot(dx, dy)
    mag = np.where(mag < 1e-10, 1e-10, mag)  # Avoid division by zero
    
    # Unit tangent
    tx = dx / mag
    ty = dy / mag
    
    # Rotate 90° CCW to get left-pointing normal
    nx = -ty
    ny = tx
    return nx, ny


def smooth_boundaries(w_right, w_left, window=BOUNDARY_SMOOTH_WINDOW):
    """
    Smooth noisy ray-cast boundary distances with a uniform filter.
    This removes pixel-level quantization artifacts from extract_track_bounds.py.
    """
    w_right_smooth = uniform_filter1d(w_right, size=window, mode='wrap')
    w_left_smooth = uniform_filter1d(w_left, size=window, mode='wrap')
    return w_right_smooth, w_left_smooth


def savgol_periodic(y, window_length=BOUNDARY_XY_WINDOW, polyorder=BOUNDARY_XY_POLYORDER):
    """
    Savitzky–Golay filter with periodic (closed-loop) padding.

    scipy.signal.savgol_filter has no wrap mode — pad both ends from the
    opposite side of the lap, filter, then crop.
    """
    y = np.asarray(y, dtype=float)
    N = len(y)
    # Ensure odd window and window < N
    wl = int(window_length)
    if wl % 2 == 0:
        wl += 1
    wl = min(wl, N if N % 2 == 1 else N - 1)
    wl = max(wl, polyorder + 2 + (1 - (polyorder + 2) % 2))  # odd, > polyorder
    if wl >= N:
        wl = N - 1 if N % 2 == 0 else N
        if wl <= polyorder:
            return y.copy()
    pad = wl // 2
    y_pad = np.concatenate([y[-pad:], y, y[:pad]])
    y_s = savgol_filter(y_pad, window_length=wl, polyorder=polyorder, mode='interp')
    return y_s[pad:pad + N]


def smooth_track_boundaries_xy(x_ref, y_ref, w_right, w_left,
                               window=BOUNDARY_XY_WINDOW,
                               polyorder=BOUNDARY_XY_POLYORDER,
                               gauss_sigma=BOUNDARY_XY_GAUSS_SIGMA):
    """
    Eliminate pixel-quantization zigzags on extracted track walls.

    1. Compute normals from the ORIGINAL centerline (no centerline smoothing)
    2. Build left/right wall polylines from centerline ± width·normal
    3. Savitzky–Golay + Gaussian-smooth each wall's X and Y independently
    4. Re-project smoothed walls onto normals → clean w_left / w_right

    NOTE: Centerline is NOT smoothed to prevent position shifts that
    distort hairpin geometry (T1 κ_max was shifting by ~1m with SG(41)).

    Returns
    -------
    x_ref, y_ref, nx, ny, w_right, w_left, left_bound, right_bound
        left_bound / right_bound are (N, 2) arrays used for plotting.
    """
    def _xy_smooth(arr_x, arr_y):
        xs = savgol_periodic(arr_x, window, polyorder)
        ys = savgol_periodic(arr_y, window, polyorder)
        xs = gaussian_filter1d(xs, sigma=gauss_sigma, mode='wrap')
        ys = gaussian_filter1d(ys, sigma=gauss_sigma, mode='wrap')
        return xs, ys

    # ── 1. Use original centerline — compute normals directly ──
    x_c, y_c = x_ref.copy(), y_ref.copy()
    nx, ny = compute_normals(x_c, y_c)

    # ── 2. Build raw wall polylines ──
    x_L = x_c + w_left * nx
    y_L = y_c + w_left * ny
    x_R = x_c - w_right * nx
    y_R = y_c - w_right * ny

    # ── 3. Smooth wall coordinates (kills pixel stair-steps) ──
    x_L, y_L = _xy_smooth(x_L, y_L)
    x_R, y_R = _xy_smooth(x_R, y_R)

    # ── 4. Re-project onto normals → consistent half-widths ──
    w_L = (x_L - x_c) * nx + (y_L - y_c) * ny
    w_R = -((x_R - x_c) * nx + (y_R - y_c) * ny)
    w_L = np.maximum(w_L, 0.20)
    w_R = np.maximum(w_R, 0.20)

    # Rebuild final wall coordinates for plotting
    x_L = x_c + w_L * nx
    y_L = y_c + w_L * ny
    x_R = x_c - w_R * nx
    y_R = y_c - w_R * ny

    left_bound = np.column_stack([x_L, y_L])
    right_bound = np.column_stack([x_R, y_R])

    return x_c, y_c, nx, ny, w_R, w_L, left_bound, right_bound


def enforce_wall_clearance(x_opt, y_opt, x_ref, y_ref, nx, ny, w_right, w_left,
                           alpha_opt, min_clearance_arr, max_iter=5):
    """
    Post-OSQP Euclidean wall distance enforcement (HARD CONSTRAINT).
    
    The OSQP solver only enforces per-index normal-direction bounds:
        -(w_right_i - margin) ≤ α_i ≤ (w_left_i - margin)
    
    This does NOT guarantee Euclidean distance safety when the wall has
    local protrusions/bumps, because a smooth QP arc can cut across a
    bump at index j while only being constrained at its own index i.
    
    This function enforces the TRUE geometric constraint:
        min_dist(P_i, ALL_WALL_POINTS) ≥ min_clearance_arr[i]
    
    by iteratively shifting violating points along their local track normal
    toward the centerline. When the local half-width is narrower than the
    clearance target, the point is placed at the geometric track centre
    (maximises min(dL, dR)).
    """
    N = len(x_opt)
    
    # Compute wall point clouds from reference line + boundary widths
    x_wall_R = x_ref - w_right * nx  # Right wall points
    y_wall_R = y_ref - w_right * ny
    x_wall_L = x_ref + w_left * nx   # Left wall points
    y_wall_L = y_ref + w_left * ny
    
    alpha_fixed = alpha_opt.copy()
    x_fixed = x_opt.copy()
    y_fixed = y_opt.copy()
    
    def _alpha_bounds(i, min_clearance):
        """Feasible α interval for local half-widths; centre if infeasible."""
        alpha_max = w_left[i] - min_clearance
        alpha_min = -(w_right[i] - min_clearance)
        if alpha_min > alpha_max:
            # Track narrower than 2×clearance — sit at geometric centre
            centre = 0.5 * (w_left[i] - w_right[i])
            return centre, centre
        return alpha_min, alpha_max
    
    # Measure initial clearances
    init_min_R = float('inf')
    init_min_L = float('inf')
    for i in range(N):
        dR = np.min(np.hypot(x_wall_R - x_fixed[i], y_wall_R - y_fixed[i]))
        dL = np.min(np.hypot(x_wall_L - x_fixed[i], y_wall_L - y_fixed[i]))
        init_min_R = min(init_min_R, dR)
        init_min_L = min(init_min_L, dL)
    
    total_violations = 0
    
    for iteration in range(max_iter):
        violations = 0
        
        for i in range(N):
            dR = np.hypot(x_wall_R - x_fixed[i], y_wall_R - y_fixed[i])
            dL = np.hypot(x_wall_L - x_fixed[i], y_wall_L - y_fixed[i])
            min_dR = dR.min()
            min_dL = dL.min()
            min_clearance = float(min_clearance_arr[i])
            
            shift = 0.0
            
            if min_dR < min_clearance:
                # Too close to right wall → shift in +normal (toward left/center)
                deficit = min_clearance - min_dR
                shift += deficit * 1.5  # 1.5x overshoot for safety
                violations += 1
            
            if min_dL < min_clearance:
                # Too close to left wall → shift in -normal (toward right/center)
                deficit = min_clearance - min_dL
                shift -= deficit * 1.5
                violations += 1
            
            if shift != 0.0:
                alpha_fixed[i] += shift
                alpha_min, alpha_max = _alpha_bounds(i, min_clearance)
                alpha_fixed[i] = np.clip(alpha_fixed[i], alpha_min, alpha_max)
                x_fixed[i] = x_ref[i] + alpha_fixed[i] * nx[i]
                y_fixed[i] = y_ref[i] + alpha_fixed[i] * ny[i]
        
        if iteration == 0:
            total_violations = violations
        
        if violations == 0:
            break
    
    # Light smoothing pass to prevent sharp kinks from aggressive clamping.
    # High center weight (0.7) preserves safety shifts while smoothing transitions.
    alpha_smooth = alpha_fixed.copy()
    for i in range(N):
        prev = (i - 1) % N
        nxt = (i + 1) % N
        alpha_smooth[i] = 0.7 * alpha_fixed[i] + 0.15 * alpha_fixed[prev] + 0.15 * alpha_fixed[nxt]
    
    # Recompute positions from smoothed alpha
    x_final = x_ref + alpha_smooth * nx
    y_final = y_ref + alpha_smooth * ny
    
    # Final verification pass — clamp any smoothing-induced violations
    for i in range(N):
        min_clearance = float(min_clearance_arr[i])
        dR = np.min(np.hypot(x_wall_R - x_final[i], y_wall_R - y_final[i]))
        dL = np.min(np.hypot(x_wall_L - x_final[i], y_wall_L - y_final[i]))
        
        if dR < min_clearance or dL < min_clearance:
            shift = 0.0
            if dR < min_clearance:
                shift += (min_clearance - dR) * 1.5
            if dL < min_clearance:
                shift -= (min_clearance - dL) * 1.5
            alpha_smooth[i] += shift
            alpha_min, alpha_max = _alpha_bounds(i, min_clearance)
            alpha_smooth[i] = np.clip(alpha_smooth[i], alpha_min, alpha_max)
            x_final[i] = x_ref[i] + alpha_smooth[i] * nx[i]
            y_final[i] = y_ref[i] + alpha_smooth[i] * ny[i]
    
    # Measure final clearances
    final_min_R = float('inf')
    final_min_L = float('inf')
    for i in range(N):
        dR = np.min(np.hypot(x_wall_R - x_final[i], y_wall_R - y_final[i]))
        dL = np.min(np.hypot(x_wall_L - x_final[i], y_wall_L - y_final[i]))
        final_min_R = min(final_min_R, dR)
        final_min_L = min(final_min_L, dL)
    
    return (x_final, y_final, alpha_smooth, total_violations,
            init_min_R, init_min_L, final_min_R, final_min_L)


def close_track_loop(x, y, w_right, w_left, target_spacing=0.5):
    """
    Detect and close the gap between the last and first waypoints.
    
    1. Measures the closure gap (distance from last to first point)
    2. If the gap exceeds 2x the mean segment spacing, inserts
       interpolated points to fill it seamlessly
    3. Uses clamped/Hermite spline with true endpoint tangents
       for exact C1 heading continuity across the bridge
    4. Linearly interpolates boundary widths using a 10-point median
       at each boundary end to prevent propagating corrupt edge values
    5. Validates: gap <= 1.2 * mean_spacing, min ds > 0.2 m, and heading change < 3 deg/step
    
    Returns:
        x_closed, y_closed, w_right_closed, w_left_closed: 
        Extended arrays forming a proper closed loop
    """
    N = len(x)
    
    # Measure the closure gap
    closure_gap = np.hypot(x[0] - x[-1], y[0] - y[-1])
    ds = np.hypot(np.diff(x), np.diff(y))
    mean_spacing = np.mean(ds)
    
    print(f"  → Closure gap: {closure_gap:.2f} m (mean spacing: {mean_spacing:.2f} m)")
    
    if closure_gap <= 2.0 * mean_spacing:
        print(f"  → Gap is small enough — no interpolation needed")
        return x, y, w_right, w_left
    
    # Number of points to insert to fill the gap
    n_fill = max(2, int(np.round(closure_gap / target_spacing)))
    print(f"  → Inserting {n_fill} interpolated points to close the loop")
    
    # Endpoint tangents using multi-point backward/forward baselines (filters pixel noise)
    n_tangent = min(4, N // 4)
    v_end = np.array([x[-1] - x[-n_tangent], y[-1] - y[-n_tangent]])
    t_end = v_end / np.hypot(v_end[0], v_end[1])
    
    v_start = np.array([x[n_tangent] - x[0], y[n_tangent] - y[0]])
    t_start = v_start / np.hypot(v_start[0], v_start[1])
    
    # Cubic Hermite Spline across the gap interval [0, closure_gap]
    chs_x = CubicHermiteSpline([0.0, closure_gap], [x[-1], x[0]], [t_end[0], t_start[0]])
    chs_y = CubicHermiteSpline([0.0, closure_gap], [y[-1], y[0]], [t_end[1], t_start[1]])
    
    # Generate n_fill evenly-spaced points INSIDE the gap (exclude endpoints)
    t_fill = np.linspace(0.0, closure_gap, n_fill + 2)[1:-1]
    x_fill = chs_x(t_fill)
    y_fill = chs_y(t_fill)
    
    # 10-point median for boundary width interpolation to prevent corrupt edge propagation
    n_med = min(10, N // 2)
    w_right_end = float(np.median(w_right[-n_med:]))
    w_right_start = float(np.median(w_right[:n_med]))
    w_left_end = float(np.median(w_left[-n_med:]))
    w_left_start = float(np.median(w_left[:n_med]))
    
    fractions = np.linspace(0.0, 1.0, n_fill + 2)[1:-1]
    w_right_fill = (1.0 - fractions) * w_right_end + fractions * w_right_start
    w_left_fill = (1.0 - fractions) * w_left_end + fractions * w_left_start
    
    # Assemble the closed loop: original points + fill points appended
    x_closed = np.concatenate([x, x_fill])
    y_closed = np.concatenate([y, y_fill])
    w_right_closed = np.concatenate([w_right, w_right_fill])
    w_left_closed = np.concatenate([w_left, w_left_fill])
    
    # Verify closure & geometry
    new_gap = np.hypot(x_closed[0] - x_closed[-1], y_closed[0] - y_closed[-1])
    new_ds_all = np.zeros(len(x_closed))
    for i in range(len(x_closed)):
        j = (i + 1) % len(x_closed)
        new_ds_all[i] = np.hypot(x_closed[j] - x_closed[i], y_closed[j] - y_closed[i])
    
    # Validate heading change across the bridge
    bridge_x = np.concatenate([[x[-1]], x_fill, [x[0]]])
    bridge_y = np.concatenate([[y[-1]], y_fill, [y[0]]])
    bridge_hdg = [np.degrees(np.arctan2(bridge_y[k+1] - bridge_y[k], bridge_x[k+1] - bridge_x[k])) for k in range(len(bridge_x)-1)]
    bridge_dh = (np.diff(bridge_hdg) + 180.0) % 360.0 - 180.0
    max_bridge_dh = float(np.max(np.abs(bridge_dh))) if len(bridge_dh) > 0 else 0.0
    
    print(f"  → New closure gap (last→first): {new_gap:.3f} m (allowed: ≤ {1.2 * mean_spacing:.3f} m)")
    print(f"  → Segment spacing: min={new_ds_all.min():.3f}, mean={new_ds_all.mean():.3f}, max={new_ds_all.max():.3f} m")
    print(f"  → Max bridge heading change: {max_bridge_dh:.2f}°/step (target: < 3°/step)")
    print(f"  → Total waypoints: {len(x_closed)} (was {N})")
    
    assert new_gap <= 1.2 * mean_spacing + 0.01, f"Closure gap {new_gap:.3f} exceeds 1.2 x mean spacing"
    assert new_ds_all.min() > 0.2, f"Min spacing {new_ds_all.min():.3f} too small (<= 0.2m)"
    assert max_bridge_dh < 3.0, f"Bridge heading change {max_bridge_dh:.2f} deg/step >= 3 deg/step"
    
    return x_closed, y_closed, w_right_closed, w_left_closed


def build_curvature_qp(x_ref, y_ref, nx, ny):
    """
    Build the minimum curvature QP using the TUM approach.
    
    The optimized path position is:
        r_i(α) = r_ref,i + α_i · n̂_i
    
    So:  x_i = x_ref,i + α_i · nx_i
         y_i = y_ref,i + α_i · ny_i
    
    Curvature is approximated by the magnitude of the second derivative
    of position with respect to arc length. Using a three-point stencil 
    with arc-length weighting:
    
        x''_i ≈ c_a,i · x_{i-1} + c_b,i · x_i + c_c,i · x_{i+1}
    
    where c_a, c_b, c_c are the standard second-derivative FD coefficients
    based on non-uniform spacing (Δs).
    
    The total curvature cost is:
        J = Σ (x''_i² + y''_i²)
    
    Since x_i = x_ref,i + α_i · nx_i, we get:
        x''_i = (c_a · x_ref_{i-1} + c_b · x_ref_i + c_c · x_ref_{i+1})   ← constant
              + (c_a · nx_{i-1} · α_{i-1} + c_b · nx_i · α_i + c_c · nx_{i+1} · α_{i+1})  ← linear in α
    
    This gives J = α^T P α + q^T α + const  (a proper QP).
    """
    N = len(x_ref)
    
    # Compute arc-length segments between consecutive waypoints
    ds = np.zeros(N)
    for i in range(N):
        i_next = (i + 1) % N
        ds[i] = np.hypot(x_ref[i_next] - x_ref[i], y_ref[i_next] - y_ref[i])
    ds = np.where(ds < 1e-6, 1e-6, ds)  # Avoid zero segments
    
    # Build the second-derivative operator row by row.
    # For non-uniform spacing with intervals h_{i-1} = ds[i-1] and h_i = ds[i]:
    #   f''(x_i) ≈ 2 / (h_{i-1} + h_i) * [f(x_{i-1})/h_{i-1} - f(x_i)*(1/h_{i-1}+1/h_i) + f(x_{i+1})/h_i]
    #
    # Coefficients for point i:
    #   c_a = 2 / (h_{i-1} * (h_{i-1} + h_i))
    #   c_b = -2 / (h_{i-1} * h_i)
    #   c_c = 2 / (h_i * (h_{i-1} + h_i))
    
    # We build two sparse matrices: A_x and A_y such that
    #   x'' = x_ref_second_deriv + A_x @ α  (the α-dependent part)
    #   y'' = y_ref_second_deriv + A_y @ α
    # Then J = ||x''||² + ||y''||² which expands to a QP in α.
    
    A_x = sparse.lil_matrix((N, N))
    A_y = sparse.lil_matrix((N, N))
    x_ref_dd = np.zeros(N)
    y_ref_dd = np.zeros(N)
    
    for i in range(N):
        i_prev = (i - 1) % N
        i_next = (i + 1) % N
        
        h_prev = ds[i_prev]  # Δs from i-1 to i
        h_next = ds[i]       # Δs from i to i+1
        h_sum = h_prev + h_next
        
        c_a = 2.0 / (h_prev * h_sum)
        c_b = -2.0 / (h_prev * h_next)
        c_c = 2.0 / (h_next * h_sum)
        
        # Second derivative of reference path at point i
        x_ref_dd[i] = c_a * x_ref[i_prev] + c_b * x_ref[i] + c_c * x_ref[i_next]
        y_ref_dd[i] = c_a * y_ref[i_prev] + c_b * y_ref[i] + c_c * y_ref[i_next]
        
        # α-dependent part: same coefficients applied to normal components
        A_x[i, i_prev] = c_a * nx[i_prev]
        A_x[i, i]      = c_b * nx[i]
        A_x[i, i_next]  = c_c * nx[i_next]
        
        A_y[i, i_prev] = c_a * ny[i_prev]
        A_y[i, i]      = c_b * ny[i]
        A_y[i, i_next]  = c_c * ny[i_next]
    
    A_x = A_x.tocsc()
    A_y = A_y.tocsc()
    
    # QP cost: J = ||x_ref_dd + A_x·α||² + ||y_ref_dd + A_y·α||²
    #            = α^T (A_x^T A_x + A_y^T A_y) α + 2(x_ref_dd^T A_x + y_ref_dd^T A_y) α + const
    #
    # So:  P = 2 * (A_x^T A_x + A_y^T A_y)
    #      q = 2 * (A_x^T x_ref_dd + A_y^T y_ref_dd)
    
    P = 2.0 * (A_x.T.dot(A_x) + A_y.T.dot(A_y))
    q = 2.0 * (A_x.T.dot(x_ref_dd) + A_y.T.dot(y_ref_dd))
    
    P = sparse.csc_matrix(P)
    
    return P, q


def compute_curvature_from_spline(x, y):
    """
    Compute curvature at each waypoint by fitting parametric cubic splines
    and using the exact curvature formula:
    
        κ(t) = |x'·y'' - y'·x''| / (x'² + y'²)^(3/2)
    
    This is far more accurate than finite differences on noisy discrete points.
    """
    N = len(x)
    t = np.zeros(N)
    for i in range(1, N):
        t[i] = t[i-1] + np.hypot(x[i] - x[i-1], y[i] - y[i-1])
    
    # Periodic cubic spline (enforces C² continuity at the loop closure)
    cs_x = CubicSpline(t, x, bc_type='periodic')
    cs_y = CubicSpline(t, y, bc_type='periodic')
    
    # First and second derivatives
    dx = cs_x(t, 1)   # x'(t)
    dy = cs_y(t, 1)   # y'(t)
    ddx = cs_x(t, 2)  # x''(t)
    ddy = cs_y(t, 2)  # y''(t)
    
    # Curvature: κ = |x'y'' - y'x''| / (x'² + y'²)^(3/2)
    numerator = np.abs(dx * ddy - dy * ddx)
    denominator = (dx**2 + dy**2)**1.5
    denominator = np.where(denominator < 1e-10, 1e-10, denominator)
    
    kappa = numerator / denominator
    
    # Smooth curvature — small window (3) preserves micro-kinks for velocity profiler
    kappa = uniform_filter1d(kappa, size=3, mode='wrap')
    
    # Also return arc-length distances between consecutive points
    ds = np.diff(t)
    ds = np.append(ds, np.hypot(x[0] - x[-1], y[0] - y[-1]))  # closure segment
    
    return kappa, ds


def compute_velocity_profile(kappa, ds):
    """
    Friction-limited forward-backward velocity profiling.
    
    1. Cornering limit:  v_corner = sqrt(μ·g / κ)
    2. Forward pass:     acceleration-limited from corner exit
    3. Backward pass:    braking-limited into corner entry
    4. Combined:         v[i] = min(v_forward, v_backward, v_corner)
    
    This naturally produces braking zones, apex speeds, and acceleration zones.
    """
    N = len(kappa)
    
    # ── Step 1: Cornering speed limits ──
    # Avoid division by zero for straight segments (κ ≈ 0)
    kappa_safe = np.where(kappa < 1e-4, 1e-4, kappa)
    v_corner = np.sqrt(MU * G / kappa_safe)
    v_corner = np.clip(v_corner, V_MIN, V_MAX)
    
    # ── Step 2: Forward pass (acceleration limited + curvature-gated) ──
    # Key fix: Scale max longitudinal acceleration by (1 - κ/κ_threshold).
    # This prevents the car from applying full throttle while the trajectory
    # curvature is still high (i.e., while the steering hasn't unwound yet).
    # Without this, the combined lateral + longitudinal force exceeds the
    # friction circle and the car understeers off the track at corner exit.
    v_forward = np.copy(v_corner)
    for i in range(1, N):
        # Available longitudinal acceleration after reserving lateral grip
        a_lat = v_forward[i-1]**2 * kappa_safe[i]
        a_total_sq = (MU * G)**2
        a_x_sq = max(a_total_sq - a_lat**2, 0.0)
        a_x = min(np.sqrt(a_x_sq), A_MAX_ACCEL)
        
        # Curvature-dependent acceleration delay:
        # Full throttle only when κ ≈ 0 (straight); near-zero throttle at κ_max
        kappa_scale = max(0.1, 1.0 - kappa_safe[i] / KAPPA_MAX_THRESHOLD)
        # Turn 9 (Malmedy) exit: HARD clamp a_x = 0 until κ < 0.05
        if T9_EXIT_START <= i <= T9_EXIT_END:
            if kappa_safe[i] >= T9_KAPPA_STRAIGHT:
                kappa_scale = 0.0
            else:
                kappa_scale = min(kappa_scale, 0.25)
        # Turn 15 (Stavelot) exit: HARD clamp a_x = 0 until κ < 0.05
        # Prevents rear traction loss / spin from premature throttle
        if T15_EXIT_START <= i <= T15_EXIT_END:
            if kappa_safe[i] >= T15_KAPPA_STRAIGHT:
                kappa_scale = 0.0          # a_x = 0 — hold until fully straight
            else:
                kappa_scale = min(kappa_scale, 0.25)  # gentle ramp once κ unwound
        a_x *= kappa_scale
        
        # Kinematic equation: v² = v₀² + 2·a·Δs
        v_next = np.sqrt(v_forward[i-1]**2 + 2.0 * a_x * ds[i-1])
        v_forward[i] = min(v_next, v_corner[i])
    
    # Forward pass wrapping: propagate through the loop closure
    for _ in range(3):  # Multiple passes to converge the circular dependency
        for i in range(N):
            prev = (i - 1) % N
            a_lat = v_forward[prev]**2 * kappa_safe[i]
            a_total_sq = (MU * G)**2
            a_x_sq = max(a_total_sq - a_lat**2, 0.0)
            a_x = min(np.sqrt(a_x_sq), A_MAX_ACCEL)
            
            # Same curvature gating in the wrapping pass
            kappa_scale = max(0.1, 1.0 - kappa_safe[i] / KAPPA_MAX_THRESHOLD)
            if T9_EXIT_START <= i <= T9_EXIT_END:
                if kappa_safe[i] >= T9_KAPPA_STRAIGHT:
                    kappa_scale = 0.0
                else:
                    kappa_scale = min(kappa_scale, 0.25)
            if T15_EXIT_START <= i <= T15_EXIT_END:
                if kappa_safe[i] >= T15_KAPPA_STRAIGHT:
                    kappa_scale = 0.0
                else:
                    kappa_scale = min(kappa_scale, 0.25)
            a_x *= kappa_scale
            
            v_next = np.sqrt(v_forward[prev]**2 + 2.0 * a_x * ds[prev])
            v_forward[i] = min(v_forward[i], v_next, v_corner[i])
    
    # ── Step 3: Backward pass (braking limited) ──
    v_backward = np.copy(v_corner)
    for i in range(N-2, -1, -1):
        # Available braking deceleration after reserving lateral grip
        a_lat = v_backward[i+1]**2 * kappa_safe[i]
        a_total_sq = (MU * G)**2
        a_x_sq = max(a_total_sq - a_lat**2, 0.0)
        a_x = min(np.sqrt(a_x_sq), A_MAX_BRAKE)
        
        v_prev = np.sqrt(v_backward[i+1]**2 + 2.0 * a_x * ds[i])
        v_backward[i] = min(v_prev, v_corner[i])
    
    # Backward pass wrapping
    for _ in range(3):
        for i in range(N-1, -1, -1):
            nxt = (i + 1) % N
            a_lat = v_backward[nxt]**2 * kappa_safe[i]
            a_total_sq = (MU * G)**2
            a_x_sq = max(a_total_sq - a_lat**2, 0.0)
            a_x = min(np.sqrt(a_x_sq), A_MAX_BRAKE)
            v_prev = np.sqrt(v_backward[nxt]**2 + 2.0 * a_x * ds[i])
            v_backward[i] = min(v_backward[i], v_prev, v_corner[i])
    
    # ── Step 4: Combined profile ──
    v_profile = np.minimum(np.minimum(v_forward, v_backward), v_corner)
    v_profile = np.clip(v_profile, V_MIN, V_MAX)
    
    # ── Step 5: Brake anticipation shift ──
    # Look ahead by BRAKE_ANTICIPATION_POINTS and take the minimum speed.
    # This pulls braking zones backward so the car brakes on the straight
    # BEFORE the corner, not inside it.
    v_anticipated = np.copy(v_profile)
    for i in range(N):
        min_v = v_profile[i]
        for j in range(1, BRAKE_ANTICIPATION_POINTS + 1):
            future_idx = (i + j) % N
            if v_profile[future_idx] < min_v:
                min_v = v_profile[future_idx]
        v_anticipated[i] = min_v
    v_profile = v_anticipated
    
    # ── Step 6: Exit acceleration smoothing ──
    # In acceleration zones (v rising), limit the speed increase rate
    # based on local curvature. High curvature → slower ramp-up to prevent
    # torque dumping at apex exit.
    # IMPORTANT: This operates sequentially on v_smoothed (not v_profile)
    # so each point's limit cascades forward, preventing step-function jumps.
    v_smoothed = np.copy(v_profile)
    for i in range(1, N):
        prev = (i - 1) % N
        if v_smoothed[i] > v_smoothed[prev]:
            # Curvature-proportional damping: higher κ → stronger smoothing
            kappa_local = kappa_safe[i]
            # Damping factor: 1.0 at κ=0 (full accel), 0.15 at κ≥0.35 (very heavy damping)
            damp = max(0.15, 1.0 - 2.4 * kappa_local)
            # Turn 9 (Malmedy) exit: freeze until κ < 0.05, then gentle ramp to T10
            if T9_EXIT_START <= i <= T9_EXIT_END:
                if kappa_local >= T9_KAPPA_STRAIGHT:
                    damp = 0.0
                else:
                    damp = min(damp, 0.20)
            # Turn 15 exit: freeze velocity until κ < 0.05, then gentle ramp
            if T15_EXIT_START <= i <= T15_EXIT_END:
                if kappa_local >= T15_KAPPA_STRAIGHT:
                    damp = 0.0             # a_x = 0 equivalent — no speed increase
                else:
                    damp = min(damp, 0.20)
            max_increase = (v_smoothed[i] - v_smoothed[prev]) * damp
            v_smoothed[i] = v_smoothed[prev] + max_increase
    v_profile = v_smoothed
    
    # Second sequential pass to catch wrapping artifacts
    for i in range(1, N):
        prev = (i - 1) % N
        if v_profile[i] > v_profile[prev]:
            kappa_local = kappa_safe[i]
            damp = max(0.15, 1.0 - 2.4 * kappa_local)
            if T9_EXIT_START <= i <= T9_EXIT_END:
                if kappa_local >= T9_KAPPA_STRAIGHT:
                    damp = 0.0
                else:
                    damp = min(damp, 0.20)
            if T15_EXIT_START <= i <= T15_EXIT_END:
                if kappa_local >= T15_KAPPA_STRAIGHT:
                    damp = 0.0
                else:
                    damp = min(damp, 0.20)
            max_increase = (v_profile[i] - v_profile[prev]) * damp
            v_profile[i] = v_profile[prev] + max_increase
    
    # Final smooth pass to remove jagged transitions
    v_profile = uniform_filter1d(v_profile, size=EXIT_SMOOTH_WINDOW, mode='wrap')
    # Extra local smooth on Turn 9 / Turn 15 exits to eliminate residual speed step-ups
    for exit_lo, exit_hi in [(T9_EXIT_START, T9_EXIT_END), (T15_EXIT_START, T15_EXIT_END)]:
        exit_idx = np.arange(exit_lo, min(exit_hi + 1, N))
        if len(exit_idx) > 3:
            v_loc = v_profile.copy()
            v_loc[exit_idx] = uniform_filter1d(v_profile, size=11, mode='wrap')[exit_idx]
            v_profile = v_loc
    v_profile = np.clip(v_profile, V_MIN, V_MAX)
    
    # ── Step 7: Hairpin speed cap ──
    # Detect hairpin sections (κ > threshold) and enforce hard speed cap.
    # Also extend braking zone upstream so deceleration completes on the straight
    # BEFORE the car starts turning the wheel into the hairpin.
    hairpin_mask = kappa_safe > HAIRPIN_KAPPA_THRESHOLD
    
    # Expand the hairpin zone: include approach and exit waypoints
    hairpin_expanded = hairpin_mask.copy()
    for i in range(N):
        if hairpin_mask[i]:
            # Expand ±5 waypoints around hairpin points for the speed cap zone
            for offset in range(-5, 6):
                hairpin_expanded[(i + offset) % N] = True
    
    # Apply hard cap at hairpin points (skip Les Combes T7–T9 — boosted separately)
    combes_mask = np.zeros(N, dtype=bool)
    combes_mask[T7_START:T9_END + 1] = True
    hairpin_cap_mask = hairpin_expanded & ~combes_mask
    v_profile[hairpin_cap_mask] = np.minimum(v_profile[hairpin_cap_mask], V_HAIRPIN_MAX)
    
    # Extended braking anticipation before each hairpin entry:
    # Scan backward from each hairpin entry to pull braking further up the straight
    for i in range(N):
        if hairpin_cap_mask[i] and not hairpin_cap_mask[(i - 1) % N]:
            # This is a hairpin entry point — pull braking backward
            entry_speed = v_profile[i]
            for j in range(1, HAIRPIN_BRAKE_EXTRA + 1):
                upstream_idx = (i - j) % N
                # Braking-limited speed: v² = v_entry² + 2·a_brake·Δs_total
                ds_total = sum(ds[(i - k) % N] for k in range(1, j + 1))
                v_brake = np.sqrt(entry_speed**2 + 2.0 * A_MAX_BRAKE * ds_total)
                v_profile[upstream_idx] = min(v_profile[upstream_idx], v_brake)
    
    # ── Step 8: Les Combes / Malmedy (T7–T9) local velocity boost ──
    # Raise allowable speed by COMBES_BOOST, still clipped to friction corner limit.
    # Do NOT boost T9 exit (that zone is a_x-clamped — boosting would reintroduce jumps).
    for start, end in [(T7_START, T7_END), (T8_START, T8_END), (T9_START, T9_EXIT_START - 1)]:
        for i in range(start, min(end + 1, N)):
            v_profile[i] = min(v_profile[i] + COMBES_BOOST, v_corner[i], V_MAX)
    # Smooth the boosted region edges
    combes_slice = slice(max(0, T7_START - 3), min(N, T9_EXIT_START + 2))
    v_boost_smooth = v_profile.copy()
    v_boost_smooth[combes_slice] = uniform_filter1d(v_profile, size=5, mode='wrap')[combes_slice]
    v_profile = v_boost_smooth
    
    # ── Step 9: Final T9 / T15 exit freeze — a_x≈0 while κ ≥ 0.05 ──
    # Re-apply after all smoothing/boosts so filters cannot reintroduce throttle
    for i in range(T9_EXIT_START, min(T9_EXIT_END + 1, N)):
        if kappa_safe[i] >= T9_KAPPA_STRAIGHT:
            prev = (i - 1) % N
            v_profile[i] = min(v_profile[i], v_profile[prev])
    for i in range(T15_EXIT_START, min(T15_EXIT_END + 1, N)):
        if kappa_safe[i] >= T15_KAPPA_STRAIGHT:
            prev = (i - 1) % N
            v_profile[i] = min(v_profile[i], v_profile[prev])
    # Gentle sequential ramp once κ < 0.05 (no step-ups / no permanent freeze)
    for exit_lo, exit_hi, k_thr in [
        (T9_EXIT_START, T9_EXIT_END, T9_KAPPA_STRAIGHT),
        (T15_EXIT_START, T15_EXIT_END, T15_KAPPA_STRAIGHT),
    ]:
        for i in range(exit_lo, min(exit_hi + 1, N)):
            prev = (i - 1) % N
            if kappa_safe[i] < k_thr and v_profile[i] > v_profile[prev]:
                max_dv = 0.08  # soft ramp (~0.16 m/s² at 0.5 m spacing)
                v_profile[i] = min(v_profile[i], v_profile[prev] + max_dv)
            elif kappa_safe[i] < k_thr:
                # Ensure we never stall: keep at least previous speed when unwound
                v_profile[i] = max(v_profile[i], v_profile[prev])
    
    # ── Step 10: Generic hairpin floor — raise toward ~3.8 m/s (friction-limited) ──
    for i in range(N):
        if hairpin_cap_mask[i]:
            v_profile[i] = max(v_profile[i], min(V_HAIRPIN_MAX, v_corner[i]))
            v_profile[i] = min(v_profile[i], v_corner[i], V_MAX)
    
    # ── Step 11: Strict global velocity floor — never 0 / never stall ──
    # v_target = max(V_FLOOR, v_calculated) for every waypoint
    n_floored = int(np.sum(v_profile < V_FLOOR))
    v_profile = np.maximum(v_profile, V_FLOOR)
    v_profile = np.clip(v_profile, V_FLOOR, V_MAX)
    if n_floored > 0:
        print(f"  → Velocity floor {V_FLOOR} m/s applied to {n_floored} waypoints")
    
    # ── Step 12: Final Kinematic Consistency Pass ──
    # Guarantees |Δv| <= sqrt(2*a*ds) per step everywhere across the lap,
    # preventing discrete jumps at the exits of speed-capped hairpin/corner zones.
    for _ in range(3):
        for i in range(N):
            prev = (i - 1) % N
            max_v = np.sqrt(v_profile[prev]**2 + 2.0 * A_MAX_ACCEL * ds[prev])
            v_profile[i] = min(v_profile[i], max_v)
        for i in range(N - 1, -1, -1):
            nxt = (i + 1) % N
            max_v = np.sqrt(v_profile[nxt]**2 + 2.0 * A_MAX_BRAKE * ds[i])
            v_profile[i] = min(v_profile[i], max_v)
    
    # Re-apply global floor and ceiling
    v_profile = np.clip(v_profile, V_FLOOR, V_MAX)
    
    # Sanity: no zeros, negatives, or NaNs
    assert np.all(np.isfinite(v_profile)), "NaN/Inf in velocity profile"
    assert np.all(v_profile >= V_FLOOR), "Velocity floor violation"
    
    return v_profile


def estimate_lap_time(v_profile, ds):
    """Estimate total lap time from velocity profile and segment distances."""
    # Time for each segment: Δt = Δs / v_avg
    v_avg = (v_profile + np.roll(v_profile, -1)) / 2.0
    v_avg = np.where(v_avg < 0.1, 0.1, v_avg)
    dt = ds / v_avg
    return np.sum(dt)


def main(start_offset_m=START_OFFSET_M, map_clearance_m=MAP_CLEARANCE_M,
         out_path='Src/Map/optimal_raceline.csv', plot_out_path='Src/Map/raceline_analysis.png'):
    print("=" * 60)
    print("F1TENTH Minimum Curvature Raceline Optimizer")
    print("Track: Spa-Francorchamps | Vehicle: F1TENTH")
    print("Turn map: Official F1 Spa layout (T1 La Source … T20 Bus Stop)")
    print("=" * 60)
    print("  Official apex indices:")
    for t, idx in CORNER_APEX.items():
        names = {
            1: 'La Source', 2: 'Downhill→ER', 3: 'Eau Rouge entry',
            4: 'Raidillon (mid uphill)', 5: 'Raidillon CREST bend',
            6: 'Kemmel Straight start', 7: 'Les Combes',
            8: 'Malmedy mid', 9: 'Malmedy', 10: 'Bruxelles', 11: 'Bruxelles exit',
            12: 'Pouhon', 13: 'Clubhouse', 14: 'Fagnes', 15: 'Stavelot',
            16: 'Paul Frère', 17: 'Blanchimont app.', 18: 'Blanchimont',
            19: 'Bus Stop app.', 20: 'Bus Stop'
        }
        print(f"    T{t:2d} @ wp {idx:4d}  — {names.get(t, '')}")
    
    # ═══════════════════════════════════════════════════════════
    # 1. LOAD TRACK DATA
    # ═══════════════════════════════════════════════════════════
    print("\n[1/7] Loading track data...")
    df = pd.read_csv('Src/Map/spa_track.csv')
    
    x_ref = df['x_m'].values
    y_ref = df['y_m'].values
    w_right = df['w_tr_right_m'].values
    w_left = df['w_tr_left_m'].values
    
    N_raw = len(x_ref)
    print(f"  → {N_raw} waypoints loaded")
    print(f"  → Track width range: {(w_right + w_left).min():.2f} – {(w_right + w_left).max():.2f} m")
    
    # ═══════════════════════════════════════════════════════════
    # 2. CLOSE THE TRACK LOOP
    # ═══════════════════════════════════════════════════════════
    print("\n[2/7] Closing track loop (filling start/finish gap)...")
    x_ref, y_ref, w_right, w_left = close_track_loop(x_ref, y_ref, w_right, w_left)
    
    # ═══════════════════════════════════════════════════════════
    # 3. SMOOTH BOUNDARIES & COMPUTE NORMALS
    # ═══════════════════════════════════════════════════════════
    print("\n[3/7] Smoothing boundary data & computing normals...")
    w_right, w_left = smooth_boundaries(w_right, w_left)
    print(f"  → Width pre-smooth done (uniform window={BOUNDARY_SMOOTH_WINDOW})")
    print(f"  → Applying Savitzky–Golay + Gaussian XY boundary smooth "
          f"(window={BOUNDARY_XY_WINDOW}, poly={BOUNDARY_XY_POLYORDER}, "
          f"σ={BOUNDARY_XY_GAUSS_SIGMA})...")
    (x_ref, y_ref, nx, ny, w_right, w_left,
     left_bound, right_bound) = smooth_track_boundaries_xy(
        x_ref, y_ref, w_right, w_left
    )
    N = len(x_ref)
    print(f"  → Smoothed bounds ready ({N} pts); "
          f"width range {(w_right + w_left).min():.2f}–{(w_right + w_left).max():.2f} m")
    
    # ═══════════════════════════════════════════════════════════
    # 4. SOLVE MINIMUM CURVATURE QP
    # ═══════════════════════════════════════════════════════════
    print("\n[4/7] Building & solving minimum curvature QP...")
    print(f"  → Problem size: {N} decision variables")
    print(f"  → Safety margin: {CAR_SAFETY_MARGIN} m (vehicle half-width + clearance)")
    
    # Cost matrix: minimum curvature formulation with path geometry
    P, q = build_curvature_qp(x_ref, y_ref, nx, ny)
    
    # Constraint matrix: simple bounds on α
    A = sparse.eye(N, format='csc')
    
    # ── Per-point safety margin: global + extra for S-curves ──
    # Detect S-curve sections by looking for curvature sign-flips.
    # At S-bends (like Eau Rouge → Raidillon), the solver wants to saturate
    # α against the outer wall for maximum radius. Extra margin prevents this.
    margin_per_point = np.full(N, CAR_SAFETY_MARGIN)
    
    # Compute approximate curvature sign from reference path geometry
    # Use periodic central differences (consistent with compute_normals)
    dx = (np.roll(x_ref, -1) - np.roll(x_ref, 1)) / 2.0
    dy = (np.roll(y_ref, -1) - np.roll(y_ref, 1)) / 2.0
    ddx = np.roll(x_ref, -1) - 2 * x_ref + np.roll(x_ref, 1)
    ddy = np.roll(y_ref, -1) - 2 * y_ref + np.roll(y_ref, 1)
    cross = dx * ddy - dy * ddx  # Signed curvature proxy
    
    # Find curvature sign-flip locations (S-bends)
    sign_cross = np.sign(cross)
    sign_flips = np.where(np.diff(sign_cross) != 0)[0]
    n_scurve_points = 0
    
    for flip_idx in sign_flips:
        # Only flag flips where the curvature magnitude is significant
        local_kappa = np.abs(cross[flip_idx]) / (np.hypot(dx[flip_idx], dy[flip_idx])**3 + 1e-10)
        if local_kappa > 0.05:  # Non-trivial curvature near the flip
            for offset in range(-SCURVE_SPREAD, SCURVE_SPREAD + 1):
                idx = (flip_idx + offset) % N
                margin_per_point[idx] = max(margin_per_point[idx], SCURVE_SAFETY_MARGIN)
    
    n_scurve_points = np.sum(margin_per_point > CAR_SAFETY_MARGIN)
    print(f"  → S-curve points detected: {n_scurve_points} (margin boosted to {SCURVE_SAFETY_MARGIN} m)")
    
    # Per-side margins (start symmetric, then apply sector overrides)
    margin_right = margin_per_point.copy()
    margin_left = margin_per_point.copy()
    
    # ── Turn 1 (La Source): widen entry — delay turn-in (stay outer/left) ──
    # Right-hander: outer = left → raise right margin so α is forced positive (left)
    for i in range(T1_ENTRY_START, min(T1_ENTRY_END + 1, N)):
        margin_right[i] = max(margin_right[i], 0.70)  # push hard off inner (right)
        margin_left[i] = min(margin_left[i], 0.30)    # allow outer saturation
    print(f"  → Turn 1 (La Source): entry widen {T1_ENTRY_START}–{T1_ENTRY_END}, "
          f"apex={T1_APEX}, V_HAIRPIN={V_HAIRPIN_MAX} m/s")
    
    # ── Official Turn 5 (Raidillon crest → Kemmel): keep OFF the right wall ──
    # Do NOT allow OSQP to saturate α against the right boundary at crest exit.
    for i in range(T5_EXIT_START, min(T5_EXIT_END + 1, N)):
        margin_right[i] = max(margin_right[i], SAFETY_MARGIN_RIGHT_T5)
        margin_left[i] = min(margin_left[i], 0.35)  # allow centerward move
    print(f"  → T5 (Raidillon exit→Kemmel): right margin={SAFETY_MARGIN_RIGHT_T5} m "
          f"on wp {T5_EXIT_START}–{T5_EXIT_END} (apex={T5_APEX})")
    
    # ── Turns 10–11 (Bruxelles): force outward on T10 exit for wider T11 entry ──
    # T11 is left-hander → outer entry = right (−α). Soften left margin, raise right.
    for i in range(T10_EXIT_START, min(T10_EXIT_END + 1, N)):
        if T10_T11_OUTER_IS_LEFT:
            margin_right[i] = min(margin_right[i], 0.30)
            margin_left[i] = max(margin_left[i], 0.55)
        else:
            margin_left[i] = min(margin_left[i], 0.30)
            margin_right[i] = max(margin_right[i], 0.55)
    print(f"  → Turn 10–11 (Bruxelles): outward T10 exit {T10_EXIT_START}–{T10_EXIT_END} "
          f"→ wider T11 entry (apex={T11_APEX})")
    
    # ── Turn 9 (Malmedy) exit: outer-wall clearance ≥ 0.45 m ──
    # Right-hander exit → outer = left; inflate left margin, soften right
    for i in range(T9_EXIT_START, min(T9_EXIT_END + 1, N)):
        if T9_OUTER_IS_LEFT:
            margin_left[i] = max(margin_left[i], SAFETY_MARGIN_T9)
            margin_right[i] = min(margin_right[i], 0.35)
        else:
            margin_right[i] = max(margin_right[i], SAFETY_MARGIN_T9)
            margin_left[i] = min(margin_left[i], 0.35)
    print(f"  → Turn 9 (Malmedy) exit: {T9_EXIT_START}–{T9_EXIT_END}, "
          f"outer clearance ≥ {SAFETY_MARGIN_T9} m, a_x=0 until κ<{T9_KAPPA_STRAIGHT}")
    
    # ── Turn 15 (Stavelot) local safety margin override ──
    # Entry / apex / exit identified from curvature peak ~wp 738 (right-hander).
    # Outer wall at exit is LEFT — apply asymmetric margin so the QP is forced
    # inward (negative α) and cannot hug the outer boundary during exit accel.
    
    # Full corner envelope: at least SAFETY_MARGIN_T15 on both sides
    t15_zone = slice(T15_ZONE_START, T15_ZONE_END + 1)
    margin_right[t15_zone] = np.maximum(margin_right[t15_zone], SAFETY_MARGIN_T15)
    margin_left[t15_zone] = np.maximum(margin_left[t15_zone], SAFETY_MARGIN_T15)
    
    # Exit-specific: inflate outer (left) margin so path is pushed toward center/right
    t15_exit = slice(T15_EXIT_START, T15_EXIT_END + 1)
    if T15_OUTER_IS_LEFT:
        # Outer margin = safety + inward bias → distinct visual/physical gap
        outer_margin = SAFETY_MARGIN_T15 + T15_EXIT_INWARD_BIAS  # 0.70 m target
        margin_left[t15_exit] = np.maximum(margin_left[t15_exit], outer_margin)
        # Soften inner (right) margin so α can go negative when w_left is tiny
        margin_right[t15_exit] = np.minimum(margin_right[t15_exit], 0.30)
        # Narrow pinch: force path at/inside centerline (α ≤ -0.10)
        for i in range(T15_NARROW_EXIT_START, min(T15_NARROW_EXIT_END + 1, N)):
            # upper bound: stay at least SAFETY_MARGIN_T15 from outer, prefer inward
            margin_left[i] = max(margin_left[i], w_left[i] + 0.10)  # → upper ≤ -0.10
    else:
        outer_margin = SAFETY_MARGIN_T15 + T15_EXIT_INWARD_BIAS
        margin_right[t15_exit] = np.maximum(margin_right[t15_exit], outer_margin)
        margin_left[t15_exit] = np.minimum(margin_left[t15_exit], 0.30)
        for i in range(T15_NARROW_EXIT_START, min(T15_NARROW_EXIT_END + 1, N)):
            margin_right[i] = max(margin_right[i], w_right[i] + 0.10)
    
    print(f"  → Turn 15 (Stavelot): entry={T15_ENTRY}, apex={T15_APEX}, "
          f"exit={T15_EXIT_START}–{T15_EXIT_END}")
    print(f"  → T15 exit safety margin: {SAFETY_MARGIN_T15} m + {T15_EXIT_INWARD_BIAS} m inward bias "
          f"(outer={'left' if T15_OUTER_IS_LEFT else 'right'})")
    print(f"  → Turns 7–9 (Les Combes): +{COMBES_BOOST:.1f} m/s velocity boost")
    
    # ── Relative margin clamping to guarantee feasibility ──
    # Ensure combined margin does not exceed 80% of local track width (margin <= 0.40 * total_width per side on average)
    total_w = w_right + w_left
    max_combined_margin = 0.80 * total_w
    combined_margin = margin_right + margin_left
    margin_excess = combined_margin - max_combined_margin
    excess_mask = margin_excess > 0
    if np.any(excess_mask):
        excess_count = int(np.sum(excess_mask))
        print(f"  → Clamped margins at {excess_count} points where combined margin exceeded 80% of track width")
        margin_right[excess_mask] -= 0.5 * margin_excess[excess_mask]
        margin_left[excess_mask] -= 0.5 * margin_excess[excess_mask]
    
    lower = -w_right + margin_right
    upper = w_left - margin_left
    
    # ── Map-based clearance bounds (real wall geometry, sub-pixel) ──
    lo_map = hi_map = None
    if map_clearance_m and map_clearance_m > 0:
        lo_map, hi_map, n_tight_map = map_clearance_bounds(
            x_ref, y_ref, nx, ny, w_right, w_left, map_clearance_m)
        new_lower = np.maximum(lower, lo_map)
        new_upper = np.minimum(upper, hi_map)
        crossed = new_lower >= new_upper
        new_lower[crossed] = lo_map[crossed]
        new_upper[crossed] = hi_map[crossed]
        n_bind = int(np.sum((new_lower > lower + 1e-9) | (new_upper < upper - 1e-9)))
        print(f"  → Map clearance bounds ({map_clearance_m:.2f} m from real walls): "
              f"tightened {n_bind} of {N} points; {n_tight_map} points cannot reach the clearance")
        lower, upper = new_lower, new_upper
    
    # Ensure feasibility: lower must be < upper everywhere
    infeasible_mask = lower >= upper
    infeasible_count = int(np.sum(infeasible_mask))
    if infeasible_count > 0:
        infeasible_idxs = np.where(infeasible_mask)[0]
        print(f"  ⚠ {infeasible_count} points have infeasible bounds at indices: {infeasible_idxs.tolist()}")
        # Check if any in start region [N-60..N-1] U [0..60]
        start_infeasible = [idx for idx in infeasible_idxs if idx < 60 or idx > N - 60]
        if start_infeasible:
            print(f"  ⚠ Start region infeasible indices: {start_infeasible}")
        midpoint = (lower[infeasible_mask] + upper[infeasible_mask]) / 2.0
        lower[infeasible_mask] = midpoint - 0.01
        upper[infeasible_mask] = midpoint + 0.01
    else:
        print(f"  ✓ All {N} bounds strictly feasible (min corridor width: {np.min(upper - lower):.3f} m)")
    
    # Setup and solve OSQP
    prob = osqp.OSQP()
    prob.setup(
        P, q, A, lower, upper,
        warm_start=True,
        verbose=False,
        eps_abs=1e-5,
        eps_rel=1e-5,
        max_iter=10000,
        polish=True
    )
    res = prob.solve()
    
    # Validate solution
    if res.info.status != 'solved' and res.info.status != 'solved_inaccurate':
        print(f"  ✗ OSQP failed with status: {res.info.status}")
        print("  → Check track boundary data for noise or inconsistencies")
        return
    
    alpha_opt = res.x
    print(f"  ✓ Solved! Status: {res.info.status}")
    print(f"  → α range: [{alpha_opt.min():.3f}, {alpha_opt.max():.3f}] m")
    print(f"  → Mean |α|: {np.mean(np.abs(alpha_opt)):.3f} m")
    
    # ═══════════════════════════════════════════════════════════
    # 4. COMPUTE OPTIMAL PATH COORDINATES
    # ═══════════════════════════════════════════════════════════
    print("\n[5/7] Computing optimized path coordinates...")
    x_opt = x_ref + alpha_opt * nx
    y_opt = y_ref + alpha_opt * ny
    
    # ── Post-OSQP: Pointwise Euclidean wall distance enforcement ──
    print("\n  ── Enforcing pointwise Euclidean wall clearance...")
    clearance_per_point = np.full(N, MIN_WALL_CLEARANCE)
    # Official T5 crest bend: ≥ 0.45 m Euclidean clearance from right wall
    clearance_per_point[T5_EXIT_START:T5_EXIT_END + 1] = np.maximum(
        clearance_per_point[T5_EXIT_START:T5_EXIT_END + 1], T5_RIGHT_CLEARANCE_MIN
    )
    # Turn 9 exit: ≥ 0.45 m clearance from walls
    clearance_per_point[T9_EXIT_START:T9_EXIT_END + 1] = np.maximum(
        clearance_per_point[T9_EXIT_START:T9_EXIT_END + 1], SAFETY_MARGIN_T9
    )
    # Turn 15 exit: strictly require 0.45–0.50 m clearance from walls
    clearance_per_point[T15_EXIT_START:T15_EXIT_END + 1] = np.maximum(
        clearance_per_point[T15_EXIT_START:T15_EXIT_END + 1], SAFETY_MARGIN_T15
    )
    clearance_per_point[T15_ZONE_START:T15_ZONE_END + 1] = np.maximum(
        clearance_per_point[T15_ZONE_START:T15_ZONE_END + 1], MIN_WALL_CLEARANCE
    )

    (x_opt, y_opt, alpha_opt, n_violations,
     init_R, init_L, final_R, final_L) = enforce_wall_clearance(
        x_opt, y_opt, x_ref, y_ref, nx, ny, w_right, w_left, alpha_opt,
        min_clearance_arr=clearance_per_point, max_iter=8
    )
    print(f"  → Pre-clamp min clearance:  right={init_R:.3f} m, left={init_L:.3f} m")
    print(f"  → Violations found: {n_violations} points closer than local clearance target")
    print(f"  → Post-clamp min clearance: right={final_R:.3f} m, left={final_L:.3f} m")
    
    # Verify Turn 9 exit outer-wall clearance
    x_wall_R = x_ref - w_right * nx
    y_wall_R = y_ref - w_right * ny
    x_wall_L = x_ref + w_left * nx
    y_wall_L = y_ref + w_left * ny
    t9_min_outer = float('inf')
    t9_nudge = 0
    for i in range(T9_EXIT_START, min(T9_EXIT_END + 1, N)):
        dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
        dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
        outer_dist = dL if T9_OUTER_IS_LEFT else dR
        t9_min_outer = min(t9_min_outer, outer_dist)
        if outer_dist < SAFETY_MARGIN_T9:
            deficit = SAFETY_MARGIN_T9 - outer_dist
            shift = -deficit * 1.5 if T9_OUTER_IS_LEFT else deficit * 1.5
            alpha_opt[i] += shift
            alpha_opt[i] = np.clip(
                alpha_opt[i],
                -(w_right[i] - MIN_WALL_CLEARANCE),
                w_left[i] - MIN_WALL_CLEARANCE
            )
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
            t9_nudge += 1
            dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
            dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
            t9_min_outer = min(t9_min_outer, dL if T9_OUTER_IS_LEFT else dR)
    print(f"  → T9 exit outer-wall min clearance: {t9_min_outer:.3f} m "
          f"(target ≥ {SAFETY_MARGIN_T9:.2f} m, nudges={t9_nudge})")
    
    # ── Turn 15 exit: dedicated outer-wall clearance verification & nudge ──
    # When the outer half-width is narrower than SAFETY_MARGIN_T15, the symmetric
    # clamp saturates. Explicitly push exit points away from the outer wall
    # (and further inward through the narrow pinch for a distinct gap).
    x_wall_R = x_ref - w_right * nx
    y_wall_R = y_ref - w_right * ny
    x_wall_L = x_ref + w_left * nx
    y_wall_L = y_ref + w_left * ny
    t15_exit_min_outer = float('inf')
    t15_nudge_count = 0
    for i in range(T15_EXIT_START, min(T15_EXIT_END + 1, N)):
        dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
        dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
        outer_dist = dL if T15_OUTER_IS_LEFT else dR
        # Target: SAFETY_MARGIN_T15 everywhere; + inward bias in narrow pinch
        in_narrow = T15_NARROW_EXIT_START <= i <= T15_NARROW_EXIT_END
        target = SAFETY_MARGIN_T15 + (T15_EXIT_INWARD_BIAS if in_narrow else 0.0)
        # Cap target by what's geometrically available (leave MIN_WALL_CLEARANCE to inner)
        if T15_OUTER_IS_LEFT:
            max_outer = w_left[i] + w_right[i] - MIN_WALL_CLEARANCE
        else:
            max_outer = w_right[i] + w_left[i] - MIN_WALL_CLEARANCE
        target = min(target, max_outer)
        t15_exit_min_outer = min(t15_exit_min_outer, outer_dist)
        
        needs_nudge = outer_dist < target
        # Also force α ≤ -0.10 through the narrow pinch even if Euclidean is OK
        if in_narrow and T15_OUTER_IS_LEFT and alpha_opt[i] > -0.10:
            needs_nudge = True
            target = max(target, w_left[i] + 0.10)  # α ≤ -0.10
        
        if needs_nudge:
            deficit = max(0.0, target - outer_dist)
            if in_narrow and T15_OUTER_IS_LEFT and alpha_opt[i] > -0.10:
                deficit = max(deficit, alpha_opt[i] + 0.10)
            shift = -deficit * 1.5 if T15_OUTER_IS_LEFT else deficit * 1.5
            alpha_opt[i] += shift
            if T15_OUTER_IS_LEFT:
                alpha_max = w_left[i] - SAFETY_MARGIN_T15
                alpha_min = -(w_right[i] - MIN_WALL_CLEARANCE)
                if in_narrow:
                    alpha_max = min(alpha_max, -0.10)
            else:
                alpha_max = w_left[i] - MIN_WALL_CLEARANCE
                alpha_min = -(w_right[i] - SAFETY_MARGIN_T15)
                if in_narrow:
                    alpha_min = max(alpha_min, 0.10)
            alpha_opt[i] = np.clip(alpha_opt[i], alpha_min, alpha_max)
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
            t15_nudge_count += 1
    
    # Light neighbor blend on T15 exit to avoid kinks from nudges
    if t15_nudge_count > 0:
        alpha_blend = alpha_opt.copy()
        for i in range(T15_EXIT_START, min(T15_EXIT_END + 1, N)):
            prev, nxt = (i - 1) % N, (i + 1) % N
            alpha_blend[i] = 0.6 * alpha_opt[i] + 0.2 * alpha_opt[prev] + 0.2 * alpha_opt[nxt]
        for i in range(T15_EXIT_START, min(T15_EXIT_END + 1, N)):
            # Re-apply narrow pinch clamp after blend
            if T15_NARROW_EXIT_START <= i <= T15_NARROW_EXIT_END and T15_OUTER_IS_LEFT:
                alpha_blend[i] = min(alpha_blend[i], -0.10)
            alpha_opt[i] = alpha_blend[i]
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
        # Re-measure outer clearance after blend
        t15_exit_min_outer = float('inf')
        for i in range(T15_EXIT_START, min(T15_EXIT_END + 1, N)):
            dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
            dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
            outer_dist = dL if T15_OUTER_IS_LEFT else dR
            t15_exit_min_outer = min(t15_exit_min_outer, outer_dist)
            if outer_dist < MIN_WALL_CLEARANCE:
                deficit = SAFETY_MARGIN_T15 - outer_dist
                shift = -deficit * 1.5 if T15_OUTER_IS_LEFT else deficit * 1.5
                alpha_opt[i] += shift
                if T15_OUTER_IS_LEFT and T15_NARROW_EXIT_START <= i <= T15_NARROW_EXIT_END:
                    alpha_opt[i] = min(alpha_opt[i], -0.10)
                x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
                y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
                dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
                dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
                t15_exit_min_outer = min(
                    t15_exit_min_outer,
                    dL if T15_OUTER_IS_LEFT else dR
                )
    
    print(f"  → T15 exit outer-wall min clearance: {t15_exit_min_outer:.3f} m "
          f"(target ≥ {SAFETY_MARGIN_T15:.2f} m, nudges={t15_nudge_count})")
    if t15_exit_min_outer >= MIN_WALL_CLEARANCE:
        print(f"  ✓ Turn 15 exit satisfies ≥ {MIN_WALL_CLEARANCE} m outer-wall clearance")
    else:
        print(f"  ⚠ Turn 15 exit still tight (outer half-width may be < {SAFETY_MARGIN_T15} m)")
    
    # ── Turn 1 entry: post-nudge outward to delay turn-in ──
    t1_nudge = 0
    for i in range(T1_ENTRY_START, min(T1_ENTRY_END + 1, N)):
        if T1_OUTER_IS_LEFT:
            target_alpha = min(w_left[i] - MIN_WALL_CLEARANCE, alpha_opt[i] + T1_ENTRY_ALPHA_BIAS)
            # Fade bias toward apex so we still hit a late apex
            fade = 1.0 - 0.6 * (i - T1_ENTRY_START) / max(1, T1_ENTRY_END - T1_ENTRY_START)
            new_alpha = alpha_opt[i] + fade * max(0.0, target_alpha - alpha_opt[i])
            new_alpha = np.clip(new_alpha,
                               -(w_right[i] - MIN_WALL_CLEARANCE),
                               w_left[i] - MIN_WALL_CLEARANCE)
            if abs(new_alpha - alpha_opt[i]) > 1e-4:
                alpha_opt[i] = new_alpha
                x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
                y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
                t1_nudge += 1
    # Blend T1 entry to avoid kinks
    if t1_nudge > 0:
        alpha_blend = alpha_opt.copy()
        for i in range(T1_ENTRY_START, min(T1_ENTRY_END + 1, N)):
            prev, nxt = (i - 1) % N, (i + 1) % N
            alpha_blend[i] = 0.55 * alpha_opt[i] + 0.225 * alpha_opt[prev] + 0.225 * alpha_opt[nxt]
        for i in range(T1_ENTRY_START, min(T1_ENTRY_END + 1, N)):
            alpha_opt[i] = alpha_blend[i]
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
    print(f"  → Turn 1 entry outward nudges: {t1_nudge}")
    
    # ── Official T5 (Raidillon crest): force clear bilateral wall gap ──
    # Overview plots make <0.6 m look like contact — pull toward corridor
    # centre so BOTH walls show clear white space at the crest bend.
    VISUAL_GAP_T5 = T5_VISUAL_GAP
    x_wall_R = x_ref - w_right * nx
    y_wall_R = y_ref - w_right * ny
    x_wall_L = x_ref + w_left * nx
    y_wall_L = y_ref + w_left * ny
    t5_nudge = 0
    for i in range(T5_EXIT_START, min(T5_EXIT_END + 1, N)):
        total_w = w_left[i] + w_right[i]
        centre_alpha = 0.5 * (w_left[i] - w_right[i])
        if total_w >= 2.0 * VISUAL_GAP_T5:
            alpha_min_vis = -(w_right[i] - VISUAL_GAP_T5)
            alpha_max_vis = w_left[i] - VISUAL_GAP_T5
            # Strong centre bias for visible white space on the overview plot
            alpha_opt[i] = 0.30 * alpha_opt[i] + 0.70 * centre_alpha
            alpha_opt[i] = np.clip(alpha_opt[i], alpha_min_vis, alpha_max_vis)
            t5_nudge += 1
        else:
            # Narrow pinch: sit at geometric centre, respect right-wall floor
            alpha_opt[i] = max(centre_alpha, -(w_right[i] - SAFETY_MARGIN_RIGHT_T5))
            t5_nudge += 1
        x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
        y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
    # Blend then re-clamp — smoothing must not erase the visual gap
    alpha_blend = alpha_opt.copy()
    for i in range(T5_EXIT_START, min(T5_EXIT_END + 1, N)):
        prev, nxt = (i - 1) % N, (i + 1) % N
        alpha_blend[i] = 0.55 * alpha_opt[i] + 0.225 * alpha_opt[prev] + 0.225 * alpha_opt[nxt]
    t5_min_dR = float('inf')
    t5_min_both = float('inf')
    for i in range(T5_EXIT_START, min(T5_EXIT_END + 1, N)):
        total_w = w_left[i] + w_right[i]
        centre_alpha = 0.5 * (w_left[i] - w_right[i])
        if total_w >= 2.0 * VISUAL_GAP_T5:
            alpha_opt[i] = np.clip(
                alpha_blend[i],
                -(w_right[i] - VISUAL_GAP_T5),
                w_left[i] - VISUAL_GAP_T5
            )
        else:
            alpha_opt[i] = max(centre_alpha, -(w_right[i] - SAFETY_MARGIN_RIGHT_T5))
        x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
        y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
        dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
        dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
        if dR < T5_RIGHT_CLEARANCE_MIN and w_right[i] >= T5_RIGHT_CLEARANCE_MIN:
            alpha_opt[i] += (T5_RIGHT_CLEARANCE_MIN - dR) * 2.0
            if total_w >= 2.0 * VISUAL_GAP_T5:
                alpha_opt[i] = np.clip(
                    alpha_opt[i],
                    -(w_right[i] - VISUAL_GAP_T5),
                    w_left[i] - VISUAL_GAP_T5
                )
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
            dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
            dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
            t5_nudge += 1
        t5_min_dR = min(t5_min_dR, dR)
        t5_min_both = min(t5_min_both, dR, dL)
    print(f"  → T5 Raidillon-exit right-wall min clearance: {t5_min_dR:.3f} m "
          f"(target ≥ {T5_RIGHT_CLEARANCE_MIN:.2f} m, nudges={t5_nudge})")
    print(f"  → T5 crest-zone bilateral min clearance: {t5_min_both:.3f} m "
          f"(visual gap target {VISUAL_GAP_T5:.2f} m)")
    if t5_min_dR >= T5_RIGHT_CLEARANCE_MIN:
        print(f"  ✓ Official T5 satisfies ≥ {T5_RIGHT_CLEARANCE_MIN} m right-wall clearance")
    else:
        print(f"  ⚠ Official T5 still tight on right wall")
    
    # ── Turn 10 exit → T11 entry: force toward T11 outer (right) ──
    t10_nudge = 0
    for i in range(T10_EXIT_START, min(T10_EXIT_END + 1, N)):
        if T10_T11_OUTER_IS_LEFT:
            target = min(w_left[i] - MIN_WALL_CLEARANCE, alpha_opt[i] + 0.20)
            new_alpha = max(alpha_opt[i], target)
        else:
            target = max(-(w_right[i] - MIN_WALL_CLEARANCE), alpha_opt[i] - 0.20)
            new_alpha = min(alpha_opt[i], target)
        new_alpha = np.clip(new_alpha,
                           -(w_right[i] - MIN_WALL_CLEARANCE),
                           w_left[i] - MIN_WALL_CLEARANCE)
        if abs(new_alpha - alpha_opt[i]) > 1e-4:
            alpha_opt[i] = new_alpha
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
            t10_nudge += 1
    if t10_nudge > 0:
        alpha_blend = alpha_opt.copy()
        for i in range(T10_EXIT_START, min(T10_EXIT_END + 1, N)):
            prev, nxt = (i - 1) % N, (i + 1) % N
            alpha_blend[i] = 0.55 * alpha_opt[i] + 0.225 * alpha_opt[prev] + 0.225 * alpha_opt[nxt]
        for i in range(T10_EXIT_START, min(T10_EXIT_END + 1, N)):
            alpha_opt[i] = alpha_blend[i]
            x_opt[i] = x_ref[i] + alpha_opt[i] * nx[i]
            y_opt[i] = y_ref[i] + alpha_opt[i] * ny[i]
    print(f"  → Turn 10–11 outward setup nudges: {t10_nudge}")
    
    # ═══════════════════════════════════════════════════════════
    # FINAL GLOBAL WALL CLEARANCE CLAMP (NON-NEGOTIABLE)
    # Runs AFTER all local nudges so nothing can leave a point
    # closer than MIN_WALL_CLEARANCE (0.42 m) to either wall.
    # ═══════════════════════════════════════════════════════════
    print(f"\n  ── FINAL global wall clamp (≥ {MIN_WALL_CLEARANCE} m both sides)...")
    global_clearance = np.full(N, MIN_WALL_CLEARANCE)
    (x_opt, y_opt, alpha_opt, n_final_viol,
     pre_R, pre_L, final_R, final_L) = enforce_wall_clearance(
        x_opt, y_opt, x_ref, y_ref, nx, ny, w_right, w_left, alpha_opt,
        min_clearance_arr=global_clearance, max_iter=12
    )
    print(f"  → Pre-final min clearance:  right={pre_R:.3f} m, left={pre_L:.3f} m")
    print(f"  → Final-clamp violations fixed: {n_final_viol}")
    print(f"  → Post-final min clearance: right={final_R:.3f} m, left={final_L:.3f} m")
    
    # Explicit per-point verify around the T3–T6 complex (crest bend)
    x_wall_R = x_ref - w_right * nx
    y_wall_R = y_ref - w_right * ny
    x_wall_L = x_ref + w_left * nx
    y_wall_L = y_ref + w_left * ny
    t5_zone_min = float('inf')
    for i in range(T5_EXIT_START, min(T5_EXIT_END + 1, N)):
        dR = np.min(np.hypot(x_wall_R - x_opt[i], y_wall_R - y_opt[i]))
        dL = np.min(np.hypot(x_wall_L - x_opt[i], y_wall_L - y_opt[i]))
        t5_zone_min = min(t5_zone_min, dR, dL)
    print(f"  → T3–T6 / T5-zone min(wall) clearance: {t5_zone_min:.3f} m "
          f"(wp {T5_EXIT_START}–{T5_EXIT_END})")
    
    if final_R >= MIN_WALL_CLEARANCE and final_L >= MIN_WALL_CLEARANCE:
        print(f"  ✓ All points satisfy {MIN_WALL_CLEARANCE} m minimum wall distance")
    else:
        print(f"  ⚠ Some points still below {MIN_WALL_CLEARANCE} m "
              f"(local track half-width may be narrower than the floor)")
    
    # Ensure the path forms a proper closed loop for spline fitting
    # by making the last point identical to the first
    # ── Final map clearance guarantee (the nudge steps above may have moved points) ──
    if lo_map is not None:
        alpha_now = (x_opt - x_ref) * nx + (y_opt - y_ref) * ny
        alpha_fix = np.clip(alpha_now, lo_map, hi_map)
        n_fix = int(np.sum(np.abs(alpha_fix - alpha_now) > 1e-6))
        x_opt = x_opt + (alpha_fix - alpha_now) * nx
        y_opt = y_opt + (alpha_fix - alpha_now) * ny
        print(f"  → Final map-clearance clip: {n_fix} points moved "
              f"(max shift {np.max(np.abs(alpha_fix - alpha_now)):.3f} m)")
    
    x_opt_closed = np.append(x_opt, x_opt[0])
    y_opt_closed = np.append(y_opt, y_opt[0])
    
    # ═══════════════════════════════════════════════════════════
    # 5. CURVATURE & VELOCITY PROFILING
    # ═══════════════════════════════════════════════════════════
    print("\n[6/7] Computing curvature & velocity profile...")
    
    kappa, ds = compute_curvature_from_spline(x_opt_closed, y_opt_closed)
    # Remove the appended closure point — we only need N points
    kappa = np.asarray(kappa[:N], dtype=float).copy()
    ds = np.asarray(ds[:N], dtype=float).copy()
    
    print(f"  → Curvature range: [{kappa.min():.4f}, {kappa.max():.4f}] 1/m")
    print(f"  → Tightest corner radius: {1.0/kappa.max():.2f} m")
    print(f"  → Total track length: {ds.sum():.1f} m")
    
    # Waypoint continuity check around Turn 15
    t15_ds = ds[T15_ZONE_START:T15_ZONE_END]
    print(f"  → T15 spacing: min={t15_ds.min():.3f} mean={t15_ds.mean():.3f} "
          f"max={t15_ds.max():.3f} m (NaNs={np.isnan(x_opt).sum() + np.isnan(y_opt).sum()})")
    
    v_profile = compute_velocity_profile(kappa, ds)
    
    print(f"  → Speed range: [{v_profile.min():.2f}, {v_profile.max():.2f}] m/s")
    print(f"  → Mean speed: {v_profile.mean():.2f} m/s")
    n_below_floor = int(np.sum(v_profile < V_FLOOR))
    print(f"  → Waypoints below {V_FLOOR} m/s floor: {n_below_floor} (must be 0)")
    t15_v = v_profile[T15_EXIT_START:T15_EXIT_END + 1]
    print(f"  → T15 exit v: min={t15_v.min():.2f} max={t15_v.max():.2f} mean={t15_v.mean():.2f} m/s")
    
    lap_time = estimate_lap_time(v_profile, ds)
    print(f"  → Estimated lap time: {lap_time:.1f} s")
    
    constant_3_time = ds.sum() / 3.0
    print(f"  → Comparison: constant 3.0 m/s lap time: {constant_3_time:.1f} s")
    print(f"  → Improvement: {((constant_3_time - lap_time) / constant_3_time * 100):.1f}%")
    
    # ═══════════════════════════════════════════════════════════
    # 6. ROTATE SPAWN POINT & SAVE RESULTS
    # ═══════════════════════════════════════════════════════════
    # Position row 0 using metric start offset before the first track waypoint
    ref_ds = np.hypot(np.roll(x_ref, -1) - x_ref, np.roll(y_ref, -1) - y_ref)
    ref_loop_length = float(np.sum(ref_ds))
    mean_spacing = ref_loop_length / N
    START_SHIFT = (N - int(round(start_offset_m / mean_spacing))) % N
    print(f"\n[7/7] Rotating spawn point by {START_SHIFT} waypoints ({start_offset_m:.2f} m offset, mean spacing {mean_spacing:.3f} m, N={N})...")
    print(f"  → Computed START_SHIFT: {START_SHIFT}")
    print(f"  → New row 0 is at original wp {START_SHIFT} ({start_offset_m:.2f} m before wp 0)")

    x_opt_save = np.roll(x_opt, -START_SHIFT)
    y_opt_save = np.roll(y_opt, -START_SHIFT)
    v_profile_save = np.roll(v_profile, -START_SHIFT)
    kappa_save = np.roll(kappa, -START_SHIFT)
    
    df_opt = pd.DataFrame({
        'x_opt': x_opt_save,
        'y_opt': y_opt_save,
        'v_target': v_profile_save,
        'kappa': kappa_save
    })
    
    output_path = out_path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_opt.to_csv(output_path, index=False)
    print(f"  ✓ Saved to '{output_path}'")
    print(f"  → Columns: x_opt, y_opt, v_target, kappa")
    print(f"  → Spawn pose: ({x_opt_save[0]:.3f}, {y_opt_save[0]:.3f}), target speed: {v_profile_save[0]:.2f} m/s")
    
    # ── Visualization (presentation-ready: NO turn labels / markers) ──
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Left plot: track boundaries + continuous speed-colored raceline only
    ax1 = axes[0]
    # Plot-time densify via periodic cubic spline so black walls render as
    # continuous curves (no discrete polyline faceting at waypoint spacing).
    def _dense_closed_curve(xy, upsample=6):
        N = len(xy)
        t = np.linspace(0.0, 1.0, N, endpoint=False)
        # Close for periodic spline
        cs_x = CubicSpline(np.append(t, 1.0), np.append(xy[:, 0], xy[0, 0]), bc_type='periodic')
        cs_y = CubicSpline(np.append(t, 1.0), np.append(xy[:, 1], xy[0, 1]), bc_type='periodic')
        td = np.linspace(0.0, 1.0, N * upsample, endpoint=False)
        return cs_x(td), cs_y(td)

    rx, ry = _dense_closed_curve(right_bound)
    lx, ly = _dense_closed_curve(left_bound)
    ax1.plot(np.append(rx, rx[0]), np.append(ry, ry[0]),
             'k-', linewidth=1.0, label='Track Boundary', solid_capstyle='round')
    ax1.plot(np.append(lx, lx[0]), np.append(ly, ly[0]),
             'k-', linewidth=1.0, solid_capstyle='round')
    
    # Continuous colored polyline (no scatter dots / apex markers)
    pts = np.column_stack([x_opt, y_opt])
    pts_closed = np.vstack([pts, pts[0]])
    v_closed = np.append(v_profile, v_profile[0])
    segs = np.stack([pts_closed[:-1], pts_closed[1:]], axis=1)
    lc = LineCollection(segs, cmap='RdYlGn', linewidths=2.0, zorder=5)
    lc.set_array(v_closed[:-1])
    lc.set_clim(V_MIN, V_MAX)
    ax1.add_collection(lc)
    cbar = plt.colorbar(lc, ax=ax1, label='Speed [m/s]', shrink=0.8)
    ax1.plot([], [], color='green', linewidth=2.0, label='Optimal Raceline')
    ax1.plot(x_opt_save[0], y_opt_save[0], 'b*', markersize=14, label=f'Spawn (Row 0, wp {START_SHIFT})', zorder=10)
    
    ax1.set_aspect('equal')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_title('Spa-Francorchamps — Minimum Curvature Raceline')
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    # Autoscale to track extent
    ax1.set_xlim(min(x_opt.min(), right_bound[:, 0].min(), left_bound[:, 0].min()) - 2,
                 max(x_opt.max(), right_bound[:, 0].max(), left_bound[:, 0].max()) + 2)
    ax1.set_ylim(min(y_opt.min(), right_bound[:, 1].min(), left_bound[:, 1].min()) - 2,
                 max(y_opt.max(), right_bound[:, 1].max(), left_bound[:, 1].max()) + 2)
    
    # Right plot: Speed profile along track distance (no T-labels)
    ax2 = axes[1]
    s_cumulative = np.cumsum(ds)
    s_cumulative = np.insert(s_cumulative, 0, 0)[:-1]
    
    v_corner_safe = np.sqrt(MU * G / np.where(kappa < 1e-4, 1e-4, kappa))
    v_corner_safe = np.clip(v_corner_safe, V_MIN, V_MAX)
    
    ax2.fill_between(s_cumulative, v_profile, alpha=0.3, color='green', label='Velocity Profile')
    ax2.plot(s_cumulative, v_profile, 'g-', linewidth=1.5)
    ax2.plot(s_cumulative, v_corner_safe, 'r--', alpha=0.45, linewidth=0.8, label='Corner Speed Limit')
    
    ax2.set_xlabel('Track Distance [m]')
    ax2.set_ylabel('Speed [m/s]')
    ax2.set_title('Velocity Profile Along Track')
    ax2.legend(fontsize=8, loc='lower right')
    ax2.set_xlim(0, s_cumulative[-1])
    ax2.set_ylim(0, V_MAX + 1.2)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    Path(plot_out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_out_path, dpi=200, bbox_inches='tight')
    print(f"  ✓ Presentation plot saved to '{plot_out_path}'")
    plt.close()
    
    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="F1TENTH Minimum Curvature Raceline Optimizer"
    )
    parser.add_argument(
        "--start-offset-m",
        type=float,
        default=START_OFFSET_M,
        help=f"Metres before first track waypoint for spawn row (default: {START_OFFSET_M})",
    )
    parser.add_argument(
        "--map-clearance",
        type=float,
        default=MAP_CLEARANCE_M,
        help=f"Min distance to the real map wall in metres, 0 disables (default: {MAP_CLEARANCE_M})",
    )
    parser.add_argument(
        "--v-max",
        type=float,
        default=V_MAX,
        help=f"Maximum allowed speed [m/s] (default: {V_MAX})",
    )
    parser.add_argument(
        "--a-max-accel",
        type=float,
        default=A_MAX_ACCEL,
        help=f"Maximum longitudinal acceleration [m/s²] (default: {A_MAX_ACCEL})",
    )
    parser.add_argument(
        "--a-max-brake",
        type=float,
        default=A_MAX_BRAKE,
        help=f"Maximum braking deceleration [m/s²] (default: {A_MAX_BRAKE})",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="Src/Map/optimal_raceline.csv",
        help="Output raceline CSV path (default: Src/Map/optimal_raceline.csv)",
    )
    parser.add_argument(
        "--plot-out",
        type=str,
        default=None,
        help="Output analysis plot path (default: Src/Map/raceline_analysis.png)",
    )
    args = parser.parse_args()

    _default_v_max, _default_a_accel, _default_a_brake = V_MAX, A_MAX_ACCEL, A_MAX_BRAKE
    V_MAX = args.v_max
    A_MAX_ACCEL = args.a_max_accel
    A_MAX_BRAKE = args.a_max_brake
    if (V_MAX != _default_v_max or A_MAX_ACCEL != _default_a_accel
            or A_MAX_BRAKE != _default_a_brake):
        print(f"[CLI overrides] V_MAX={V_MAX} m/s  A_MAX_ACCEL={A_MAX_ACCEL} m/s²  "
              f"A_MAX_BRAKE={A_MAX_BRAKE} m/s²")

    if args.plot_out is not None:
        plot_out = args.plot_out
    elif args.out == "Src/Map/optimal_raceline.csv":
        plot_out = "Src/Map/raceline_analysis.png"
    else:
        out_p = Path(args.out)
        plot_out = str(out_p.with_name(out_p.stem + "_analysis.png"))

    main(
        start_offset_m=args.start_offset_m,
        map_clearance_m=args.map_clearance,
        out_path=args.out,
        plot_out_path=plot_out,
    )