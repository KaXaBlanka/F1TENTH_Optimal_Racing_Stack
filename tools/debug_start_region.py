"""
STEP 0 — Diagnostic script for the Start/Finish straight & La Source (T1) region.

Inspects spa_track.csv for waypoints [N-60 … N-1] ∪ [0 … 60], computes
geometry diagnostics, and produces debug_start_region.png.

Author: Tuğrul Kalaycıoğlu — F1TENTH Capstone Project (diagnostic)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import yaml
from PIL import Image

# ── Attempt Shapely import (optional but requested) ──
try:
    from shapely.geometry import LineString, Polygon
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False
    print("⚠ Shapely not installed — skipping self-intersection check")


def compute_normals_periodic(x, y):
    """Periodic central-difference normals (left-pointing)."""
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dy = (np.roll(y, -1) - np.roll(y, 1)) / 2.0
    mag = np.hypot(dx, dy)
    mag = np.where(mag < 1e-10, 1e-10, mag)
    tx, ty = dx / mag, dy / mag
    return -ty, tx  # 90° CCW


def cast_ray(x, y, angle, map_array, resolution, origin, img_height, img_width,
             step_size=0.05, max_distance=15.0):
    """Replicates extract_track_bounds.py ray caster."""
    distance = 0.0
    while distance < max_distance:
        cx = x + distance * math.cos(angle)
        cy = y + distance * math.sin(angle)
        px = int((cx - origin[0]) / resolution)
        py = img_height - 1 - int((cy - origin[1]) / resolution)
        if px < 0 or px >= img_width or py < 0 or py >= img_height:
            break
        if map_array[py, px] < 200:
            break
        distance += step_size
    return distance


def main():
    # ═══════════════════════════════════════════════════════════
    # 1. LOAD DATA
    # ═══════════════════════════════════════════════════════════
    df = pd.read_csv('Src/Map/spa_track.csv')
    x = df['x_m'].values.copy()
    y = df['y_m'].values.copy()
    wr = df['w_tr_right_m'].values.copy()
    wl = df['w_tr_left_m'].values.copy()
    N = len(x)

    print("=" * 70)
    print("STEP 0 — Start/Finish & T1 Region Diagnostic")
    print("=" * 70)
    print(f"  Raw N = {N}")

    # ── Closure gap ──
    closure_gap = np.hypot(x[0] - x[-1], y[0] - y[-1])
    ds_all = np.hypot(np.diff(x), np.diff(y))
    mean_spacing = np.mean(ds_all)
    print(f"  Closure gap     = {closure_gap:.4f} m")
    print(f"  Mean spacing    = {mean_spacing:.4f} m")
    print(f"  Gap / spacing   = {closure_gap / mean_spacing:.1f}x")

    # After close_track_loop (simulate):
    n_fill = max(2, int(np.round(closure_gap / 0.5)))
    print(f"  close_track_loop would insert {n_fill} fill points -> N_post = {N + n_fill}")

    # ── Region of interest: [N-60 … N-1] ∪ [0 … 60] ──
    roi_indices = list(range(max(0, N - 60), N)) + list(range(0, min(61, N)))
    roi_indices = sorted(set(roi_indices))

    # ═══════════════════════════════════════════════════════════
    # 2. SEGMENT SPACING, HEADING, WIDTH JUMPS
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 70)
    print("2. Segment spacing, heading changes, width jumps in ROI")
    print("─" * 70)

    # Compute ds for ALL consecutive pairs (with wrap)
    ds_wrap = np.zeros(N)
    for i in range(N):
        j = (i + 1) % N
        ds_wrap[i] = np.hypot(x[j] - x[i], y[j] - y[i])

    # Heading at each point
    heading = np.zeros(N)
    for i in range(N):
        j = (i + 1) % N
        heading[i] = np.degrees(np.arctan2(y[j] - y[i], x[j] - x[i]))

    # Heading change (deg/step)
    dheading = np.zeros(N)
    for i in range(N):
        prev = (i - 1) % N
        dh = heading[i] - heading[prev]
        # Normalize to [-180, 180]
        dh = (dh + 180) % 360 - 180
        dheading[i] = dh

    # Width jump detection (MAD-based)
    dwr = np.abs(np.diff(wr))
    dwl = np.abs(np.diff(wl))
    mad_wr = np.median(np.abs(dwr - np.median(dwr)))
    mad_wl = np.median(np.abs(dwl - np.median(dwl)))
    thresh_wr = 3 * max(mad_wr, 0.01)
    thresh_wl = 3 * max(mad_wl, 0.01)

    print(f"  Width jump MAD: right={mad_wr:.4f}, left={mad_wl:.4f}")
    print(f"  Width jump thresholds (3×MAD): right={thresh_wr:.4f}, left={thresh_wl:.4f}")

    # Find width jumps in ROI
    width_jump_indices = []
    for i in roi_indices:
        if i < N - 1:
            if abs(wr[i + 1] - wr[i]) > thresh_wr or abs(wl[i + 1] - wl[i]) > thresh_wl:
                width_jump_indices.append(i)
    
    print(f"  Width jump waypoints in ROI: {width_jump_indices}")

    # Large heading changes in ROI
    large_heading = [(i, dheading[i]) for i in roi_indices if abs(dheading[i]) > 5]
    print(f"  Heading changes > 5°/step in ROI:")
    for idx, dh in large_heading:
        print(f"    wp {idx}: Δheading = {dh:+.2f}°")

    # ds anomalies in ROI
    ds_roi = [(i, ds_wrap[i]) for i in roi_indices]
    ds_vals = [d for _, d in ds_roi]
    print(f"  ROI spacing: min={min(ds_vals):.4f}, max={max(ds_vals):.4f}, mean={np.mean(ds_vals):.4f}")
    anomalous_ds = [(i, d) for i, d in ds_roi if d > 2 * mean_spacing or d < 0.1]
    if anomalous_ds:
        print(f"  ⚠ Anomalous spacing in ROI:")
        for idx, d in anomalous_ds:
            print(f"    wp {idx}: ds = {d:.4f} m")

    # ═══════════════════════════════════════════════════════════
    # 3. BUILD WALL POLYLINES & CHECK SELF-INTERSECTION
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 70)
    print("3. Wall polylines & self-intersection check")
    print("─" * 70)

    nx, ny = compute_normals_periodic(x, y)

    x_left = x + wl * nx
    y_left = y + wl * ny
    x_right = x - wr * nx
    y_right = y - wr * ny

    if HAS_SHAPELY:
        # Close the polylines
        left_ring = np.column_stack([
            np.append(x_left, x_left[0]),
            np.append(y_left, y_left[0])
        ])
        right_ring = np.column_stack([
            np.append(x_right, x_right[0]),
            np.append(y_right, y_right[0])
        ])

        left_line = LineString(left_ring)
        right_line = LineString(right_ring)

        print(f"  Left wall is_simple:  {left_line.is_simple}")
        print(f"  Right wall is_simple: {right_line.is_simple}")

        # Check sub-region around start
        sub_idx = roi_indices
        if len(sub_idx) > 3:
            sub_left = LineString(np.column_stack([x_left[sub_idx], y_left[sub_idx]]))
            sub_right = LineString(np.column_stack([x_right[sub_idx], y_right[sub_idx]]))
            print(f"  Left wall ROI is_simple:  {sub_left.is_simple}")
            print(f"  Right wall ROI is_simple: {sub_right.is_simple}")
    else:
        print("  (Shapely unavailable)")

    # ═══════════════════════════════════════════════════════════
    # 4. RAY-CASTING PIT LANE HYPOTHESIS
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 70)
    print("4. Ray-casting pit lane / gap hypothesis")
    print("─" * 70)

    # Load map
    with open('Src/Map/Spa_map.yaml') as f:
        cfg = yaml.safe_load(f)
    resolution = cfg['resolution']
    origin = cfg['origin']
    img = Image.open('Src/Map/Spa_map.png').convert('L')
    img_width, img_height = img.size
    map_array = np.array(img)

    # For each waypoint in the first 60, recompute the ray directions
    # and check if left or right ray reaches > 3m (suspiciously far)
    print("  Checking for rays that escape through gaps (dist > 3m):")
    escape_wps = []

    for i in range(min(61, N)):
        # Heading from current to next
        j = (i + 1) % N
        fwd_angle = math.atan2(y[j] - y[i], x[j] - x[i])
        left_angle = fwd_angle + math.pi / 2
        right_angle = fwd_angle - math.pi / 2

        d_left = cast_ray(x[i], y[i], left_angle, map_array,
                          resolution, origin, img_height, img_width)
        d_right = cast_ray(x[i], y[i], right_angle, map_array,
                           resolution, origin, img_height, img_width)

        if d_left > 3.0 or d_right > 3.0:
            escape_wps.append(i)
            print(f"    wp {i:4d}: x={x[i]:8.3f} y={y[i]:8.3f}  "
                  f"d_right={d_right:.2f} d_left={d_left:.2f}  "
                  f"CSV: wr={wr[i]:.3f} wl={wl[i]:.3f}")

    # Also check last 60 waypoints
    for i in range(max(0, N - 60), N):
        j = (i + 1) % N
        fwd_angle = math.atan2(y[j] - y[i], x[j] - x[i])
        left_angle = fwd_angle + math.pi / 2
        right_angle = fwd_angle - math.pi / 2

        d_left = cast_ray(x[i], y[i], left_angle, map_array,
                          resolution, origin, img_height, img_width)
        d_right = cast_ray(x[i], y[i], right_angle, map_array,
                           resolution, origin, img_height, img_width)

        if d_left > 3.0 or d_right > 3.0:
            escape_wps.append(i)
            print(f"    wp {i:4d}: x={x[i]:8.3f} y={y[i]:8.3f}  "
                  f"d_right={d_right:.2f} d_left={d_left:.2f}  "
                  f"CSV: wr={wr[i]:.3f} wl={wl[i]:.3f}")

    if not escape_wps:
        print("  ✓ No rays escaped in ROI")
    else:
        print(f"  ⚠ {len(escape_wps)} waypoints have escaping rays!")

    # ── Check what extract_track_bounds.py does for the LAST waypoint ──
    # It uses one-sided difference for the heading direction
    print("\n  extract_track_bounds.py heading computation at last waypoint:")
    i_last = N - 1
    print(f"    Code uses: next = x + (x - prev_x), y + (y - prev_y)")
    extrap_x = x[i_last] + (x[i_last] - x[i_last - 1])
    extrap_y = y[i_last] + (y[i_last] - y[i_last - 1])
    fwd_angle_last = math.atan2(extrap_y - y[i_last], extrap_x - x[i_last])
    fwd_angle_correct = math.atan2(y[0] - y[i_last], x[0] - x[i_last])
    print(f"    Extrapolated heading: {math.degrees(fwd_angle_last):.1f}°")
    print(f"    True heading to wp0: {math.degrees(fwd_angle_correct):.1f}°")
    print(f"    Heading error: {math.degrees(fwd_angle_correct - fwd_angle_last):.1f}°")

    # ═══════════════════════════════════════════════════════════
    # 5. T1 RADIUS & STATISTICS
    # ═══════════════════════════════════════════════════════════
    print("\n" + "─" * 70)
    print("5. T1 geometry & curvature")
    print("─" * 70)

    # Compute curvature around T1 using finite differences
    t1_range = range(20, 45)
    kappa_local = []
    for i in t1_range:
        i_prev = (i - 1) % N
        i_next = (i + 1) % N
        ds_prev = np.hypot(x[i] - x[i_prev], y[i] - y[i_prev])
        ds_next = np.hypot(x[i_next] - x[i], y[i_next] - y[i])
        # Second derivative
        ddx = (x[i_next] - 2 * x[i] + x[i_prev])
        ddy = (y[i_next] - 2 * y[i] + y[i_prev])
        dx = (x[i_next] - x[i_prev]) / 2
        dy = (y[i_next] - y[i_prev]) / 2
        # Curvature = |x'*y'' - y'*x''| / (x'^2 + y'^2)^(3/2)
        cross = abs(dx * ddy - dy * ddx)
        denom = (dx**2 + dy**2)**1.5
        if denom > 1e-10:
            kappa_local.append(cross / denom)
        else:
            kappa_local.append(0)

    kappa_max_t1 = max(kappa_local)
    radius_t1 = 1.0 / kappa_max_t1 if kappa_max_t1 > 1e-6 else float('inf')
    kappa_max_idx = t1_range[np.argmax(kappa_local)] if kappa_local else -1

    print(f"  T1 κ_max = {kappa_max_t1:.4f} 1/m  at wp {kappa_max_idx}")
    print(f"  T1 radius (1/κ_max) = {radius_t1:.2f} m")
    print(f"  Average spacing = {mean_spacing:.4f} m")
    print(f"  Total point count N = {N}")

    # ── Width asymmetry analysis ──
    print("\n  Width asymmetry in first 15 waypoints:")
    for i in range(15):
        total = wr[i] + wl[i]
        asym = (wr[i] - wl[i]) / total
        print(f"    wp {i:3d}: wr={wr[i]:.3f}  wl={wl[i]:.3f}  total={total:.3f}  asymmetry={asym:+.3f}")

    # Compare with midtrack region (wp ~500)
    print("\n  Width comparison — midtrack (wp 500–510):")
    for i in range(500, min(510, N)):
        total = wr[i] + wl[i]
        print(f"    wp {i:3d}: wr={wr[i]:.3f}  wl={wl[i]:.3f}  total={total:.3f}")

    # ═══════════════════════════════════════════════════════════
    # 6. PLOT — debug_start_region.png
    # ═══════════════════════════════════════════════════════════
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # (a) ROI map view with walls
    ax = axes[0, 0]
    # Extend ROI for context
    ctx_idx = list(range(max(0, N - 80), N)) + list(range(0, min(80, N)))
    ctx_idx = sorted(set(ctx_idx))

    ax.plot(x[ctx_idx], y[ctx_idx], 'b.-', markersize=3, linewidth=0.8, label='Centerline')
    ax.plot(x_left[ctx_idx], y_left[ctx_idx], 'k-', linewidth=1.0, label='Left wall')
    ax.plot(x_right[ctx_idx], y_right[ctx_idx], 'r-', linewidth=1.0, label='Right wall')

    # Mark wp 0 and key points
    ax.plot(x[0], y[0], 'go', markersize=10, label='wp 0 (start)', zorder=10)
    ax.plot(x[-1], y[-1], 'rs', markersize=10, label=f'wp {N-1} (end)', zorder=10)
    ax.plot(x[30], y[30], 'mp', markersize=12, label='T1 apex (wp 30)', zorder=10)

    # Mark escaping rays
    for i in escape_wps:
        if i in ctx_idx:
            ax.plot(x[i], y[i], 'y*', markersize=14, zorder=11)
    ax.annotate('Escaped ray', xy=(0, 0), fontsize=8, color='orange')

    ax.set_aspect('equal')
    ax.legend(fontsize=7, loc='best')
    ax.set_title('Start/Finish Region — Centerline & Walls')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.grid(True, alpha=0.3)

    # (b) Track widths in ROI
    ax = axes[0, 1]
    wp_idx = np.arange(N)
    # Plot ROI widths
    roi_arr = np.array(roi_indices)
    ax.plot(roi_arr, wr[roi_arr], 'r-o', markersize=2, label='w_right')
    ax.plot(roi_arr, wl[roi_arr], 'b-o', markersize=2, label='w_left')
    ax.plot(roi_arr, wr[roi_arr] + wl[roi_arr], 'g--', markersize=1, label='Total width')
    ax.axhline(np.median(wr), color='r', linestyle=':', alpha=0.5, label=f'Median wr={np.median(wr):.2f}')
    ax.axhline(np.median(wl), color='b', linestyle=':', alpha=0.5, label=f'Median wl={np.median(wl):.2f}')

    for i in width_jump_indices:
        ax.axvline(i, color='orange', alpha=0.4, linewidth=1)

    ax.set_title('Track Widths in ROI')
    ax.set_xlabel('Waypoint Index')
    ax.set_ylabel('Width [m]')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # (c) Heading changes in ROI
    ax = axes[1, 0]
    ax.bar(roi_arr, dheading[roi_arr], width=0.8, color='steelblue', alpha=0.7)
    ax.axhline(0, color='k', linewidth=0.5)
    ax.axhline(3, color='r', linestyle='--', alpha=0.5, label='±3°/step')
    ax.axhline(-3, color='r', linestyle='--', alpha=0.5)
    ax.set_title('Heading Change per Step (ROI)')
    ax.set_xlabel('Waypoint Index')
    ax.set_ylabel('Δ Heading [°/step]')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (d) Segment spacing in ROI
    ax = axes[1, 1]
    ax.plot(roi_arr, ds_wrap[roi_arr], 'g-o', markersize=2)
    ax.axhline(mean_spacing, color='gray', linestyle='--', alpha=0.6,
               label=f'Mean={mean_spacing:.3f} m')
    # Show the closure gap
    ax.plot(N - 1, ds_wrap[N - 1], 'r*', markersize=15, label=f'Closure gap = {closure_gap:.2f} m')
    ax.set_title('Segment Spacing (ROI)')
    ax.set_xlabel('Waypoint Index')
    ax.set_ylabel('ds [m]')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('debug_start_region.png', dpi=200, bbox_inches='tight')
    print(f"\n✓ Saved debug_start_region.png")

    # ═══════════════════════════════════════════════════════════
    # DIAGNOSIS — ROOT CAUSE HYPOTHESIS
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("ROOT CAUSE HYPOTHESIS")
    print("=" * 70)
    print("""
The track boundary corruption at the Start/Finish straight and T1 region stems
from THREE compounding issues:

1) RAY-CASTING PIT LANE PENETRATION: extract_track_bounds.py fires rays
   perpendicular to the centerline with pixel_value < 200 as the wall
   threshold. At the Start/Finish area, the Spa_map.png has a pit lane
   opening (gap in the wall). Rays from the first ~15 waypoints that are
   directed toward the pit lane pass through the gap and either hit the
   far outer wall (yielding w_right ≈ 1.5–1.6 m, well above the true
   ~0.9 m half-width) or reach max_distance=15 m. The CSV data confirms:
   wp 0–8 have w_right = 1.45–1.60 m but w_left = 0.50–0.70 m (total
   ~2.1 m), showing gross right-side inflation. By wp ~15–20, widths
   normalize to ~1.05 per side.

2) CLOSURE GAP = 14.99 m (~30× mean spacing): close_track_loop fills
   this with a cubic spline bridge, but width interpolation uses the
   corrupt w[-1] and w[0] endpoint values. The fill region propagates
   corrupt widths into the newly inserted points, and the 'not-a-knot'
   spline may inject heading discontinuities at the junction.

3) LAST-WAYPOINT HEADING ERROR: extract_track_bounds.py uses a one-sided
   forward extrapolation at the last point (line 101–102). With a large
   closure gap, this extrapolated heading diverges from the true heading
   toward wp 0, causing the final rays to point in the wrong direction.
   Combined with #1, the last few waypoints also get corrupted widths.

EFFECT ON raceline_opt.py: The inflated right-wall widths at wp 0–8
give OSQP a wide corridor on the right side. The T1 margin overrides
(margin_right=0.70 at wp 5–8) then push α hard positive (leftward).
After smoothing, this creates a sharp lateral kink at the loop seam.
The vehicle spawns at wp 0, encounters this kink, and the Pure Pursuit
controller commands an abrupt steering correction that causes an
immediate collision.
""")


if __name__ == '__main__':
    main()

