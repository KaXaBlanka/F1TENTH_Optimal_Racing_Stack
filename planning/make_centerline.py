"""
F1TENTH Centerline Baseline Generator
=====================================

Generates a baseline raceline CSV along the smoothed track centre line
(alpha = 0, no QP, no nudges, no clamps) using the exact same track loading,
boundary smoothing, curvature spline, velocity profiling, and spawn-point
rotation rules as planning/raceline_opt.py.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_PLANNING_DIR = str(Path(__file__).resolve().parent)
if _PLANNING_DIR not in sys.path:
    sys.path.insert(0, _PLANNING_DIR)

from raceline_opt import (
    START_OFFSET_M,
    close_track_loop,
    compute_curvature_from_spline,
    compute_velocity_profile,
    estimate_lap_time,
    smooth_boundaries,
    smooth_track_boundaries_xy,
)


def main(out_path='Src/Map/centerline_raceline.csv', start_offset_m=START_OFFSET_M):
    # Steps 1-3: load track, close loop, smooth boundaries & compute normals
    df = pd.read_csv('Src/Map/spa_track.csv')
    x_ref = df['x_m'].values
    y_ref = df['y_m'].values
    w_right = df['w_tr_right_m'].values
    w_left = df['w_tr_left_m'].values

    x_ref, y_ref, w_right, w_left = close_track_loop(x_ref, y_ref, w_right, w_left)
    w_right, w_left = smooth_boundaries(w_right, w_left)
    x_ref, y_ref, _nx, _ny, _w_right, _w_left, _left_b, _right_b = (
        smooth_track_boundaries_xy(x_ref, y_ref, w_right, w_left)
    )
    N = len(x_ref)

    # Path is the smoothed centre line (alpha = 0)
    x_opt = x_ref
    y_opt = y_ref

    # Step 6: spline curvature & velocity profile (inline closure/slicing from main())
    x_opt_closed = np.append(x_opt, x_opt[0])
    y_opt_closed = np.append(y_opt, y_opt[0])
    kappa, ds = compute_curvature_from_spline(x_opt_closed, y_opt_closed)
    kappa = np.asarray(kappa[:N], dtype=float).copy()
    ds = np.asarray(ds[:N], dtype=float).copy()

    v_profile = compute_velocity_profile(kappa, ds)
    lap_time = estimate_lap_time(v_profile, ds)

    # Step 7: metric START_SHIFT rotation & CSV export (inline glue from main())
    ref_ds = np.hypot(np.roll(x_ref, -1) - x_ref, np.roll(y_ref, -1) - y_ref)
    ref_loop_length = float(np.sum(ref_ds))
    mean_spacing = ref_loop_length / N
    start_shift = (N - int(round(start_offset_m / mean_spacing))) % N

    df_out = pd.DataFrame({
        'x_opt': np.roll(x_opt, -start_shift),
        'y_opt': np.roll(y_opt, -start_shift),
        'v_target': np.roll(v_profile, -start_shift),
        'kappa': np.roll(kappa, -start_shift),
    })

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_file, index=False)

    print(f"Estimated lap time: {lap_time:.2f} s")
    print(f"Computed START_SHIFT: {start_shift} (offset={start_offset_m:.2f} m, mean_spacing={mean_spacing:.3f} m, N={N})")
    print(f"Saved {N} rows to {out_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="F1TENTH Centerline Baseline Raceline Generator"
    )
    parser.add_argument(
        '--out',
        type=str,
        default='Src/Map/centerline_raceline.csv',
        help="Output CSV path (default: Src/Map/centerline_raceline.csv)",
    )
    parser.add_argument(
        '--start-offset-m',
        type=float,
        default=START_OFFSET_M,
        help=f"Metres before first track waypoint for spawn row (default: {START_OFFSET_M})",
    )
    args = parser.parse_args()
    main(out_path=args.out, start_offset_m=args.start_offset_m)

