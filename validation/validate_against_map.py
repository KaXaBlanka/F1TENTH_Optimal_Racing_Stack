"""
validate_against_map.py — Quick raceline sanity check
Reports: min wall distance, points violating friction circle (v^2*kappa > mu*g).
"""
import numpy as np
import pandas as pd
import math

MU = 1.0489
G = 9.81

def compute_normals(x, y):
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dy = (np.roll(y, -1) - np.roll(y, 1)) / 2.0
    mag = np.hypot(dx, dy)
    mag = np.where(mag < 1e-10, 1e-10, mag)
    return -dy / mag, dx / mag

def main():
    track = pd.read_csv("Src/Map/spa_track.csv")
    race = pd.read_csv("Src/Map/optimal_raceline.csv")

    x_ref = track['x_m'].values
    y_ref = track['y_m'].values
    wr = track['w_tr_right_m'].values
    wl = track['w_tr_left_m'].values

    # Build wall polylines from raw track (approximate; uses track normals)
    nx, ny = compute_normals(x_ref, y_ref)
    right_wall = np.column_stack([x_ref - wr * nx, y_ref - wr * ny])
    left_wall  = np.column_stack([x_ref + wl * nx, y_ref + wl * ny])

    x_opt = race['x_opt'].values
    y_opt = race['y_opt'].values
    v_opt = race['v_target'].values
    kappa = race['kappa'].values
    N = len(x_opt)

    # Min wall distance (point-to-polyline, approximate via nearest wall point)
    min_dist_global = float('inf')
    min_dist_idx = 0
    for i in range(N):
        dr = np.min(np.hypot(right_wall[:, 0] - x_opt[i],
                             right_wall[:, 1] - y_opt[i]))
        dl = np.min(np.hypot(left_wall[:, 0] - x_opt[i],
                             left_wall[:, 1] - y_opt[i]))
        d = min(dr, dl)
        if d < min_dist_global:
            min_dist_global = d
            min_dist_idx = i

    # Friction circle violations
    lat_accel = v_opt**2 * np.abs(kappa)
    limit = MU * G
    n_violations = int(np.sum(lat_accel > limit))
    worst = np.max(lat_accel)

    print("=" * 60)
    print("RACELINE vs MAP VALIDATION")
    print("=" * 60)
    print(f"  Raceline points:   {N}")
    print(f"  Min wall distance: {min_dist_global:.3f} m  (at wp {min_dist_idx})")
    print(f"  Friction limit:    mu*g = {limit:.3f} m/s²")
    print(f"  Max v²·κ:          {worst:.3f} m/s²")
    print(f"  Points v²·κ > mu·g: {n_violations}")
    if n_violations == 0 and min_dist_global >= 0.30:
        print("  ✓ PASS")
    else:
        print("  ⚠ CHECK NEEDED")

if __name__ == '__main__':
    main()

