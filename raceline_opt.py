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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import osqp
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

# =====================================================================
# VEHICLE PARAMETERS (from f1tenth_gym dynamic_models.py)
# =====================================================================
MU = 1.0489            # Tire-road friction coefficient
G = 9.81               # Gravitational acceleration [m/s²]
CAR_SAFETY_MARGIN = 0.50  # Half car width + clearance [m] (global OSQP boundary margin)
SCURVE_SAFETY_MARGIN = 0.60  # Extra margin for S-curve / Raidillon sections [m]
SCURVE_SPREAD = 8           # Spread S-curve margin to ± this many waypoints around sign-flips
V_MAX = 8.0            # Maximum allowed speed [m/s] (conservative for safety)
V_MIN = 1.5            # Minimum speed — never slower than this [m/s]
A_MAX_ACCEL = 7.0      # Maximum longitudinal acceleration [m/s²]
A_MAX_BRAKE = 12.0     # Maximum braking deceleration [m/s²] (aggressive for early braking)
BRAKE_ANTICIPATION_POINTS = 18  # Look-ahead shift for braking zones [waypoints] (~9 m, aggressive pre-corner braking)
EXIT_SMOOTH_WINDOW = 9  # Smoothing window for acceleration zone exit [waypoints]
KAPPA_MAX_THRESHOLD = 0.35  # Curvature above which acceleration is heavily restricted [1/m]
BOUNDARY_SMOOTH_WINDOW = 7  # Window size for smoothing noisy wall distances
MIN_WALL_CLEARANCE = 0.45  # Absolute minimum Euclidean distance to any wall point [m]
HAIRPIN_KAPPA_THRESHOLD = 0.35  # Curvature above which a section is classified as hairpin [1/m]
V_HAIRPIN_MAX = 3.0        # Hard speed cap for hairpin sections [m/s]
HAIRPIN_BRAKE_EXTRA = 20   # Extra braking anticipation before hairpin entry [waypoints] (~10 m)


def compute_normals(x, y):
    """
    Compute unit normal vectors perpendicular to the path tangent.
    Uses np.gradient which handles endpoints with one-sided differences.
    
    Returns:
        nx, ny: Arrays of unit normal components (pointing left of travel direction)
    """
    dx = np.gradient(x)
    dy = np.gradient(y)
    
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
    toward the centerline.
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
            min_clearance = min_clearance_arr[i]
            
            shift = 0.0
            
            if min_dR < min_clearance:
                # Too close to right wall → shift in +normal direction (toward left/center)
                deficit = min_clearance - min_dR
                shift += deficit * 1.5  # 1.5x overshoot for safety
                violations += 1
            
            if min_dL < min_clearance:
                # Too close to left wall → shift in -normal direction (toward right/center)
                deficit = min_clearance - min_dL
                shift -= deficit * 1.5
                violations += 1
            
            if shift != 0.0:
                alpha_fixed[i] += shift
                # Clamp within feasible track bounds
                alpha_max = w_left[i] - min_clearance
                alpha_min = -(w_right[i] - min_clearance)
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
        min_clearance = min_clearance_arr[i]
        dR = np.min(np.hypot(x_wall_R - x_final[i], y_wall_R - y_final[i]))
        dL = np.min(np.hypot(x_wall_L - x_final[i], y_wall_L - y_final[i]))
        
        if dR < min_clearance or dL < min_clearance:
            shift = 0.0
            if dR < min_clearance:
                shift += (min_clearance - dR) * 1.5
            if dL < min_clearance:
                shift -= (min_clearance - dL) * 1.5
            alpha_smooth[i] += shift
            alpha_max = w_left[i] - min_clearance
            alpha_min = -(w_right[i] - min_clearance)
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
    
    The manually-driven reference line often has a large gap at the
    start/finish line where the driver stopped recording. This function:
    1. Measures the closure gap (distance from last to first point)
    2. If the gap exceeds 2x the mean segment spacing, inserts
       interpolated points to fill it seamlessly
    3. Uses cubic spline interpolation with context from BOTH ends
       for smooth path continuity at the junction
    4. Linearly interpolates boundary widths for the new points
    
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
    
    # Build a spline bridge using context from BOTH ends of the track:
    # [last n_ctx points] → [GAP] → [first n_ctx points]
    n_ctx = min(15, N // 4)
    
    bridge_x = np.concatenate([x[-n_ctx:], x[:n_ctx]])
    bridge_y = np.concatenate([y[-n_ctx:], y[:n_ctx]])
    
    # Parametrize by cumulative arc length
    bridge_t = np.zeros(len(bridge_x))
    for i in range(1, len(bridge_x)):
        bridge_t[i] = bridge_t[i-1] + np.hypot(
            bridge_x[i] - bridge_x[i-1], 
            bridge_y[i] - bridge_y[i-1]
        )
    
    # Fit cubic splines through the bridge (natural boundary type)
    cs_x = CubicSpline(bridge_t, bridge_x)
    cs_y = CubicSpline(bridge_t, bridge_y)
    
    # The gap region spans from bridge_t[n_ctx-1] (= last original point x[-1])
    # to bridge_t[n_ctx] (= first original point x[0])
    t_gap_start = bridge_t[n_ctx - 1]
    t_gap_end = bridge_t[n_ctx]
    
    # Generate n_fill evenly-spaced points INSIDE the gap (exclude endpoints)
    t_fill = np.linspace(t_gap_start, t_gap_end, n_fill + 2)[1:-1]
    
    x_fill = cs_x(t_fill)
    y_fill = cs_y(t_fill)
    
    # Linearly interpolate boundary widths across the gap
    fractions = np.linspace(0, 1, n_fill + 2)[1:-1]
    w_right_fill = w_right[-1] * (1 - fractions) + w_right[0] * fractions
    w_left_fill = w_left[-1] * (1 - fractions) + w_left[0] * fractions
    
    # Assemble the closed loop: original points + fill points appended
    x_closed = np.concatenate([x, x_fill])
    y_closed = np.concatenate([y, y_fill])
    w_right_closed = np.concatenate([w_right, w_right_fill])
    w_left_closed = np.concatenate([w_left, w_left_fill])
    
    # Verify closure
    new_gap = np.hypot(x_closed[0] - x_closed[-1], y_closed[0] - y_closed[-1])
    new_ds_all = np.zeros(len(x_closed))
    for i in range(len(x_closed)):
        j = (i + 1) % len(x_closed)
        new_ds_all[i] = np.hypot(x_closed[j] - x_closed[i], y_closed[j] - y_closed[i])
    
    print(f"  → New closure gap (last→first): {new_gap:.2f} m")
    print(f"  → Segment spacing: min={new_ds_all.min():.2f}, mean={new_ds_all.mean():.2f}, max={new_ds_all.max():.2f} m")
    print(f"  → Total waypoints: {len(x_closed)} (was {N})")
    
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
        if 730 <= i <= 770:  # Turn 15 (Stavelot) exit
            # Delay acceleration aggressively while curvature unwinds
            kappa_scale = max(0.02, 1.0 - kappa_safe[i] / (KAPPA_MAX_THRESHOLD * 0.4))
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
            if 730 <= i <= 770:
                kappa_scale = max(0.02, 1.0 - kappa_safe[i] / (KAPPA_MAX_THRESHOLD * 0.4))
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
            max_increase = (v_smoothed[i] - v_smoothed[prev]) * damp
            v_smoothed[i] = v_smoothed[prev] + max_increase
    v_profile = v_smoothed
    
    # Second sequential pass to catch wrapping artifacts
    for i in range(1, N):
        prev = (i - 1) % N
        if v_profile[i] > v_profile[prev]:
            kappa_local = kappa_safe[i]
            damp = max(0.15, 1.0 - 2.4 * kappa_local)
            max_increase = (v_profile[i] - v_profile[prev]) * damp
            v_profile[i] = v_profile[prev] + max_increase
    
    # Final smooth pass to remove jagged transitions
    v_profile = uniform_filter1d(v_profile, size=EXIT_SMOOTH_WINDOW, mode='wrap')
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
    
    # Apply hard cap at hairpin points
    v_profile[hairpin_expanded] = np.minimum(v_profile[hairpin_expanded], V_HAIRPIN_MAX)
    
    # Extended braking anticipation before each hairpin entry:
    # Scan backward from each hairpin entry to pull braking further up the straight
    for i in range(N):
        if hairpin_expanded[i] and not hairpin_expanded[(i - 1) % N]:
            # This is a hairpin entry point — pull braking backward
            entry_speed = v_profile[i]
            for j in range(1, HAIRPIN_BRAKE_EXTRA + 1):
                upstream_idx = (i - j) % N
                # Braking-limited speed: v² = v_entry² + 2·a_brake·Δs_total
                ds_total = sum(ds[(i - k) % N] for k in range(1, j + 1))
                v_brake = np.sqrt(entry_speed**2 + 2.0 * A_MAX_BRAKE * ds_total)
                v_profile[upstream_idx] = min(v_profile[upstream_idx], v_brake)
    
    v_profile = np.clip(v_profile, V_MIN, V_MAX)
    
    return v_profile


def estimate_lap_time(v_profile, ds):
    """Estimate total lap time from velocity profile and segment distances."""
    # Time for each segment: Δt = Δs / v_avg
    v_avg = (v_profile + np.roll(v_profile, -1)) / 2.0
    v_avg = np.where(v_avg < 0.1, 0.1, v_avg)
    dt = ds / v_avg
    return np.sum(dt)


def main():
    print("=" * 60)
    print("F1TENTH Minimum Curvature Raceline Optimizer")
    print("Track: Spa-Francorchamps | Vehicle: F1TENTH")
    print("=" * 60)
    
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
    nx, ny = compute_normals(x_ref, y_ref)
    N = len(x_ref)
    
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
    dx = np.gradient(x_ref)
    dy = np.gradient(y_ref)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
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
    
    # Override for Turn 15 (Stavelot)
    T15_START = 730
    T15_END = 770
    margin_per_point[T15_START:T15_END] = np.maximum(margin_per_point[T15_START:T15_END], 0.50)
    
    lower = -w_right + margin_per_point
    upper = w_left - margin_per_point
    
    # Ensure feasibility: lower must be < upper everywhere
    infeasible_count = np.sum(lower >= upper)
    if infeasible_count > 0:
        print(f"  ⚠ {infeasible_count} points have infeasible bounds — widening margins")
        problem_mask = lower >= upper
        midpoint = (lower[problem_mask] + upper[problem_mask]) / 2.0
        lower[problem_mask] = midpoint - 0.01
        upper[problem_mask] = midpoint + 0.01
    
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
    clearance_per_point[T15_START:T15_END] = np.maximum(clearance_per_point[T15_START:T15_END], 0.50)

    (x_opt, y_opt, alpha_opt, n_violations,
     init_R, init_L, final_R, final_L) = enforce_wall_clearance(
        x_opt, y_opt, x_ref, y_ref, nx, ny, w_right, w_left, alpha_opt, min_clearance_arr=clearance_per_point
    )
    print(f"  → Pre-clamp min clearance:  right={init_R:.3f} m, left={init_L:.3f} m")
    print(f"  → Violations found: {n_violations} points closer than {MIN_WALL_CLEARANCE} m")
    print(f"  → Post-clamp min clearance: right={final_R:.3f} m, left={final_L:.3f} m")
    if final_R >= MIN_WALL_CLEARANCE and final_L >= MIN_WALL_CLEARANCE:
        print(f"  ✓ All points satisfy {MIN_WALL_CLEARANCE} m minimum wall distance")
    else:
        print(f"  ⚠ Some points still below threshold (track may be too narrow locally)")
    
    # Ensure the path forms a proper closed loop for spline fitting
    # by making the last point identical to the first
    x_opt_closed = np.append(x_opt, x_opt[0])
    y_opt_closed = np.append(y_opt, y_opt[0])
    
    # ═══════════════════════════════════════════════════════════
    # 5. CURVATURE & VELOCITY PROFILING
    # ═══════════════════════════════════════════════════════════
    print("\n[6/7] Computing curvature & velocity profile...")
    
    kappa, ds = compute_curvature_from_spline(x_opt_closed, y_opt_closed)
    # Remove the appended closure point — we only need N points
    kappa = kappa[:N]
    ds = ds[:N]
    
    print(f"  → Curvature range: [{kappa.min():.4f}, {kappa.max():.4f}] 1/m")
    print(f"  → Tightest corner radius: {1.0/kappa.max():.2f} m")
    print(f"  → Total track length: {ds.sum():.1f} m")
    
    v_profile = compute_velocity_profile(kappa, ds)
    
    print(f"  → Speed range: [{v_profile.min():.2f}, {v_profile.max():.2f}] m/s")
    print(f"  → Mean speed: {v_profile.mean():.2f} m/s")
    
    lap_time = estimate_lap_time(v_profile, ds)
    print(f"  → Estimated lap time: {lap_time:.1f} s")
    
    constant_3_time = ds.sum() / 3.0
    print(f"  → Comparison: constant 3.0 m/s lap time: {constant_3_time:.1f} s")
    print(f"  → Improvement: {((constant_3_time - lap_time) / constant_3_time * 100):.1f}%")
    
    # ═══════════════════════════════════════════════════════════
    # 6. SAVE RESULTS & VISUALIZE
    # ═══════════════════════════════════════════════════════════
    print("\n[7/7] Saving results...")
    
    df_opt = pd.DataFrame({
        'x_opt': x_opt,
        'y_opt': y_opt,
        'v_target': v_profile,
        'kappa': kappa
    })
    
    output_path = 'Src/Map/optimal_raceline.csv'
    df_opt.to_csv(output_path, index=False)
    print(f"  ✓ Saved to '{output_path}'")
    print(f"  → Columns: x_opt, y_opt, v_target, kappa")
    
    # ── Visualization ──
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # Left plot: Track layout with raceline
    ax1 = axes[0]
    ax1.plot(x_ref - w_right*nx, y_ref - w_right*ny, 'k-', linewidth=0.8, label='Right Wall')
    ax1.plot(x_ref + w_left*nx, y_ref + w_left*ny, 'k-', linewidth=0.8, label='Left Wall')
    ax1.plot(x_ref, y_ref, 'b--', alpha=0.4, linewidth=1, label='Manual Reference Line')
    
    # Color the raceline by speed
    scatter = ax1.scatter(x_opt, y_opt, c=v_profile, cmap='RdYlGn', s=3, 
                          vmin=V_MIN, vmax=V_MAX, label='Optimal Raceline', zorder=5)
    plt.colorbar(scatter, ax=ax1, label='Speed [m/s]', shrink=0.8)
    
    ax1.set_aspect('equal')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_title('Spa — Minimum Curvature Raceline (Color = Speed)')
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    
    # Right plot: Speed profile along track distance
    ax2 = axes[1]
    s_cumulative = np.cumsum(ds)
    s_cumulative = np.insert(s_cumulative, 0, 0)[:-1]
    
    v_corner_safe = np.sqrt(MU * G / np.where(kappa < 1e-4, 1e-4, kappa))
    v_corner_safe = np.clip(v_corner_safe, V_MIN, V_MAX)
    
    ax2.fill_between(s_cumulative, v_profile, alpha=0.3, color='green', label='Velocity Profile')
    ax2.plot(s_cumulative, v_profile, 'g-', linewidth=1.5)
    ax2.plot(s_cumulative, v_corner_safe, 'r--', alpha=0.5, linewidth=0.8, label='Corner Speed Limit')
    ax2.axhline(y=3.0, color='blue', linestyle=':', alpha=0.5, label='Old constant 3.0 m/s')
    
    ax2.set_xlabel('Track Distance [m]')
    ax2.set_ylabel('Speed [m/s]')
    ax2.set_title('Velocity Profile Along Track')
    ax2.legend(fontsize=8)
    ax2.set_xlim(0, s_cumulative[-1])
    ax2.set_ylim(0, V_MAX + 1)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('Src/Map/raceline_analysis.png', dpi=150, bbox_inches='tight')
    print("  ✓ Visualization saved to 'Src/Map/raceline_analysis.png'")
    plt.show()
    
    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()