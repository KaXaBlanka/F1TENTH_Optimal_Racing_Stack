#!/usr/bin/env python3
"""
Regression check for the F1TENTH raceline planner + Pure Pursuit controller.

Usage (from project root):
    python3 validation/regress_planner.py [--regen] [--no-drive] [--scales 0.6 0.8 1.0]

Deps: numpy, pandas, scipy, PIL (Pillow), yaml (PyYAML), stdlib only.
Python 3.9 compatible — no match statements, no X | Y type hints.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.signal import savgol_filter

# ── Project root ──
ROOT = Path(__file__).resolve().parent.parent

# ── Reference times (controller-v1) ──
REF_TIMES = {0.6: 152.00, 0.8: 114.46, 1.0: 93.74}

# ── Physics ──
MU = 1.0489
G = 9.81
MU_G = MU * G


# =====================================================================
# Wall-distance field from occupancy-grid map
# =====================================================================
class WallDistanceField:
    """EDT-based wall distance field on the Spa map image."""

    def __init__(self, map_dir):
        # type: (Path) -> None
        yaml_path = map_dir / "Spa_map.yaml"
        with open(str(yaml_path), "r") as f:
            meta = yaml.safe_load(f)
        self.resolution = float(meta["resolution"])
        self.ox = float(meta["origin"][0])
        self.oy = float(meta["origin"][1])

        img = np.array(Image.open(str(map_dir / "Spa_map.png")).convert("L"))
        self.H, self.W = img.shape
        # distance_transform_edt on free-space mask, scaled to metres
        self.free = img >= 200
        self.dist = distance_transform_edt(self.free) * self.resolution

    def query(self, x, y):
        # type: (np.ndarray, np.ndarray) -> np.ndarray
        """Return wall distance at world coordinates (x, y) via bilinear interpolation."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        row = (self.H - 1) - (y - self.oy) / self.resolution
        col = (x - self.ox) / self.resolution
        coords = np.vstack([row, col])
        return map_coordinates(self.dist, coords, order=1, mode="nearest")

    def precise_point(self, x, y, K=8, R=30):
        # type: (float, float, int, int) -> float
        """Sub-pixel distance from (x, y) to the nearest occupied pixel area.
        The free mask around the point is upsampled K times, so the half-pixel
        bias of the pixel-centre EDT used by query() disappears.
        Returns NaN if the point is outside the map or no wall is inside the window."""
        res = self.resolution
        c = int(np.floor((x - self.ox) / res))
        r = int(np.floor(self.H - (y - self.oy) / res))
        r0, r1 = max(r - R, 0), min(r + R + 1, self.H)
        c0, c1 = max(c - R, 0), min(c + R + 1, self.W)
        if r1 <= r0 or c1 <= c0:
            return float("nan")
        up = np.kron(self.free[r0:r1, c0:c1], np.ones((K, K), dtype=bool))
        if up.all():
            return float("nan")
        du = distance_transform_edt(up) * (res / K)
        row = ((self.H - (y - self.oy) / res) - r0) * K - 0.5
        col = (((x - self.ox) / res) - c0) * K - 0.5
        return float(map_coordinates(du, [[row], [col]], order=1, mode="nearest")[0])

    def refine(self, x, y, thresh=0.65):
        # type: (np.ndarray, np.ndarray, float) -> np.ndarray
        """query() values, with the sub-pixel value used wherever the coarse
        value is below thresh (far from walls the coarse value is kept)."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = self.query(x, y).copy()
        for i in np.where(out < thresh)[0]:
            p = self.precise_point(float(x[i]), float(y[i]))
            if p == p:
                out[i] = p
        return out


# =====================================================================
# Planned-line analysis
# =====================================================================
def analyse_planned_line(csv_path, wdf):
    # type: (Path, WallDistanceField) -> Dict[str, Any]
    """Compute planned-line metrics from optimal_raceline.csv."""
    df = pd.read_csv(str(csv_path))
    x = df["x_opt"].values
    y = df["y_opt"].values
    v = df["v_target"].values
    kappa = df["kappa"].values
    N = len(df)

    # Wall distances: coarse (pixel-centre EDT) and precise (sub-pixel)
    wall_coarse = wdf.query(x, y)
    wall_d = wdf.refine(x, y, thresh=0.65)
    min_wall = float(np.min(wall_d))
    min_wall_wp = int(np.argmin(wall_d))
    min_wall_coarse = float(np.min(wall_coarse))
    min_wall_coarse_wp = int(np.argmin(wall_coarse))

    # Friction violation count: v^2 * |kappa| > mu * g
    lat_accel = v ** 2 * np.abs(kappa)
    n_friction_violations = int(np.sum(lat_accel > MU_G))

    # Estimated lap time: sum(ds / v) over the closed loop
    dx = np.diff(x, append=x[0])
    dy = np.diff(y, append=y[0])
    ds = np.sqrt(dx ** 2 + dy ** 2)
    # guard against zero-speed waypoints
    v_safe = np.maximum(v, 0.5)
    lap_time_est = float(np.sum(ds / v_safe))

    # Critical zones: clusters of consecutive wp with wall_d < 0.45 m
    critical_mask = wall_d < 0.45
    critical_zones = _find_clusters(critical_mask, wall_d, gap_tol=5)
    # sort by minimum distance, take 6 worst
    critical_zones.sort(key=lambda z: z[2])
    worst_6 = critical_zones[:6]

    return {
        "n_waypoints": N,
        "min_wall_dist": round(min_wall, 4),
        "min_wall_wp": min_wall_wp,
        "min_wall_dist_coarse": round(min_wall_coarse, 4),
        "min_wall_coarse_wp": min_wall_coarse_wp,
        "n_friction_violations": n_friction_violations,
        "est_lap_time_s": round(lap_time_est, 2),
        "critical_zones": worst_6,
    }


def _find_clusters(mask, values, gap_tol=5):
    # type: (np.ndarray, np.ndarray, int) -> List[Tuple[int, int, float]]
    """Find clusters of True in mask, merging gaps <= gap_tol.
    Returns list of (start_wp, end_wp, min_value_in_cluster)."""
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return []
    clusters = []  # type: List[Tuple[int, int, float]]
    start = indices[0]
    prev = indices[0]
    for idx in indices[1:]:
        if idx - prev > gap_tol:
            clusters.append((int(start), int(prev), float(np.min(values[start:prev + 1]))))
            start = idx
        prev = idx
    clusters.append((int(start), int(prev), float(np.min(values[start:prev + 1]))))
    return clusters


# =====================================================================
# Drive test: run pure_pursuit.py and parse output
# =====================================================================
def run_drive_test(scale, project_root):
    # type: (float, Path) -> Dict[str, Any]
    """Run pure_pursuit.py at the given speed scale, parse LAP COMPLETED line."""
    cmd = [
        sys.executable,
        str(project_root / "Src" / "pure_pursuit.py"),
        "--speed-scale", str(scale),
        "--headless",
        "--laps", "1",
        "--log-all",
    ]
    print(f"  Running: {' '.join(cmd)}")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=600,
        )
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired:
        return {"status": "CRASH", "reason": "timeout (600s)"}

    # Parse LAP COMPLETED line
    lap_match = re.search(
        r"LAP COMPLETED\s+lap=\d+\s+sim_time=([\d.]+)s\s+"
        r"max_v=([\d.]+)\s+mean_v=([\d.]+)\s+"
        r"max_\|CTE\|=([\d.]+)",
        stdout,
    )

    # Parse Full run log path
    log_match = re.search(r"Full run log\s*:\s*(\S+)", stdout)

    if lap_match is None:
        # Dump last 20 lines for debugging
        all_lines = stdout.splitlines()
        tail = "\n".join(all_lines[-20:])
        err_tail = "\n".join((stderr or "").splitlines()[-10:])
        print(f"    CRASH — no LAP COMPLETED found")
        if err_tail.strip():
            print(f"    stderr tail:\n{err_tail}")
        if tail.strip():
            print(f"    stdout tail:\n{tail}")
        return {"status": "CRASH", "reason": "no LAP COMPLETED", "stdout_tail": tail}

    sim_time = float(lap_match.group(1))
    max_cte = float(lap_match.group(4))
    log_path = log_match.group(1) if log_match else None

    return {
        "status": "OK",
        "sim_time": sim_time,
        "max_cte": max_cte,
        "log_path": log_path,
    }


def analyse_drive_log(log_path, wdf, planned_wall_d):
    # type: (str, WallDistanceField, np.ndarray) -> Dict[str, Any]
    """Analyse a drive log CSV: min wall distance, planned distance at that wp,
    and measured max lateral acceleration (copied from batch_metrics.py)."""
    df = pd.read_csv(log_path)

    need = {"sim_t", "x", "y", "v", "delta", "closest_idx"}
    if not need <= set(df.columns):
        return {"error": "missing columns: " + str(need - set(df.columns))}

    # ── Min wall distance of car centre ──
    car_x = df["x"].values
    car_y = df["y"].values
    car_wall_coarse = wdf.query(car_x, car_y)
    car_wall_d = wdf.refine(car_x, car_y, thresh=float(np.min(car_wall_coarse)) + 0.15)
    min_wall_idx = int(np.argmin(car_wall_d))
    min_wall = float(car_wall_d[min_wall_idx])
    closest_wp_at_min = int(df["closest_idx"].iloc[min_wall_idx])

    # Planned wall distance at that waypoint
    planned_at_wp = float(planned_wall_d[closest_wp_at_min]) if closest_wp_at_min < len(planned_wall_d) else float("nan")

    # ── Max lateral acceleration (EXACT copy from batch_metrics.py) ──
    dt = float(np.median(np.diff(df["sim_t"].values)))
    x_sg = savgol_filter(df["x"].values, 15, 3)
    y_sg = savgol_filter(df["y"].values, 15, 3)
    vx = np.gradient(x_sg, dt)
    vy = np.gradient(y_sg, dt)
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    alat = np.abs(vx * ay - vy * ax) / (np.hypot(vx, vy) + 1e-6)
    max_lat_accel = float(alat.max())

    return {
        "min_wall_dist": round(min_wall, 3),
        "min_wall_dist_coarse": round(float(np.min(car_wall_coarse)), 3),
        "min_wall_wp": closest_wp_at_min,
        "planned_dist_at_wp": round(planned_at_wp, 3),
        "max_lat_accel": round(max_lat_accel, 1),
    }


# =====================================================================
# Summary table formatting
# =====================================================================
def print_summary(planned, drive_results, scales):
    # type: (Dict[str, Any], Dict[float, Dict[str, Any]], List[float]) -> None
    """Print the summary table."""
    print("\n" + "=" * 90)
    print("REGRESSION SUMMARY")
    print("=" * 90)

    # Planned line stats
    print("\n── Planned Raceline ──")
    print(f"  Waypoints          : {planned['n_waypoints']}")
    print(f"  Min wall (precise) : {planned['min_wall_dist']:.4f} m  @ wp {planned['min_wall_wp']}")
    print(f"  Min wall (coarse)  : {planned['min_wall_dist_coarse']:.4f} m  @ wp {planned['min_wall_coarse_wp']}  (pixel-centre EDT, for reference)")
    print(f"  Friction violations: {planned['n_friction_violations']}  (v²|κ| > μg = {MU_G:.2f})")
    print(f"  Est. lap time      : {planned['est_lap_time_s']:.2f} s")
    if planned["critical_zones"]:
        print(f"  Critical zones (wall < 0.45 m), 6 worst:")
        for wp_s, wp_e, md in planned["critical_zones"]:
            print(f"    wp {wp_s:4d}–{wp_e:4d}  min_dist = {md:.4f} m")

    # Per-scale drive results
    if drive_results:
        print("\n── Drive Tests ──")
        header = f"{'Scale':>6s} {'SimTime':>8s} {'Δ ref':>8s} {'MaxCTE':>7s} {'DrvWall':>8s} {'@wp':>5s} {'PlnDst':>7s} {'MaxAlat':>8s} {'Status':>8s}"
        print(header)
        print("-" * len(header))
        for s in scales:
            dr = drive_results.get(s, {})
            if dr.get("status") == "OK":
                ref = REF_TIMES.get(s, 0.0)
                delta = dr["sim_time"] - ref
                log_m = dr.get("log_metrics", {})
                print(
                    f"{s:6.1f} "
                    f"{dr['sim_time']:8.2f} "
                    f"{delta:+8.2f} "
                    f"{dr['max_cte']:7.3f} "
                    f"{log_m.get('min_wall_dist', float('nan')):8.3f} "
                    f"{log_m.get('min_wall_wp', '?'):>5s} "
                    f"{log_m.get('planned_dist_at_wp', float('nan')):7.3f} "
                    f"{log_m.get('max_lat_accel', float('nan')):8.1f} "
                    f"{'OK':>8s}"
                )
            else:
                reason = dr.get("reason", "unknown")
                print(f"{s:6.1f} {'—':>8s} {'—':>8s} {'—':>7s} {'—':>8s} {'—':>5s} {'—':>7s} {'—':>8s} {'CRASH':>8s}  ({reason})")

    print("=" * 90)


# =====================================================================
# Check logic
# =====================================================================
def run_checks(planned, drive_results, scales):
    # type: (Dict[str, Any], Dict[float, Dict[str, Any]], List[float]) -> Tuple[List[str], List[str]]
    """Return (hard_failures, warnings)."""
    hard = []  # type: List[str]
    warn = []  # type: List[str]

    # Planned checks
    if planned["min_wall_dist"] < 0.40:
        warn.append(f"WARN: planned min wall {planned['min_wall_dist']:.3f} m < 0.40 m target")

    for s in scales:
        dr = drive_results.get(s, {})
        if dr.get("status") != "OK":
            hard.append(f"HARD FAIL: scale {s} — no lap completed (CRASH)")
            continue

        log_m = dr.get("log_metrics", {})
        if "max_lat_accel" not in log_m or "min_wall_dist" not in log_m:
            hard.append("HARD FAIL: scale %s - log metrics missing (%s)" % (s, log_m.get("error", "no log")))
            continue

        # HARD: lap completed — already OK
        # HARD: scale 1.0 time <= 96.6 s
        if s == 1.0 and dr["sim_time"] > 96.6:
            hard.append(f"HARD FAIL: scale 1.0 time {dr['sim_time']:.2f} s > 96.6 s")

        # HARD: max CTE <= 0.15 m
        if dr["max_cte"] > 0.15:
            hard.append(f"HARD FAIL: scale {s} max CTE {dr['max_cte']:.3f} m > 0.15 m")

        # HARD: measured lat accel <= 10.3
        max_alat = log_m.get("max_lat_accel", float("nan"))
        if max_alat > 10.3:
            hard.append(f"HARD FAIL: scale {s} max lat accel {max_alat:.1f} > 10.3 m/s²")

        # HARD: driven min wall >= 0.25 m
        drv_wall = log_m.get("min_wall_dist", float("nan"))
        if drv_wall < 0.25:
            hard.append(f"HARD FAIL: scale {s} driven min wall {drv_wall:.3f} m < 0.25 m")

        # WARN: driven min wall >= 0.33 m
        if drv_wall < 0.33:
            warn.append(f"WARN: scale {s} driven min wall {drv_wall:.3f} m < 0.33 m target")

        # WARN: time more than 2% above reference at 0.6/0.8
        if s in (0.6, 0.8):
            ref = REF_TIMES.get(s, 0.0)
            if ref > 0 and dr["sim_time"] > ref * 1.02:
                pct = (dr["sim_time"] / ref - 1.0) * 100
                warn.append(f"WARN: scale {s} time {dr['sim_time']:.2f} s is {pct:.1f}% above reference {ref:.2f} s")

    return hard, warn


# =====================================================================
# Main
# =====================================================================
def main():
    # type: () -> None
    parser = argparse.ArgumentParser(
        description="Regression check for the F1TENTH raceline planner + controller"
    )
    parser.add_argument("--regen", action="store_true",
                        help="Re-run fix_track_recenter.py and raceline_opt.py before testing")
    parser.add_argument("--no-drive", action="store_true",
                        help="Skip controller drive tests")
    parser.add_argument("--scales", nargs="+", type=float, default=[0.6, 0.8, 1.0],
                        help="Speed scales to test (default: 0.6 0.8 1.0)")
    args = parser.parse_args()

    project_root = ROOT
    map_dir = project_root / "Src" / "Map"
    raceline_csv = map_dir / "optimal_raceline.csv"

    print(f"Project root: {project_root}")
    print(f"Raceline CSV: {raceline_csv}")

    # ── Step 0: optional regeneration ──
    if args.regen:
        print("\n── Regenerating raceline (--regen) ──")
        # Find fix_track_recenter.py
        fix_script = project_root / "planning" / "fix_track_recenter.py"
        if not fix_script.exists():
            # fall back to find
            result = subprocess.run(
                ["find", str(project_root), "-name", "fix_track_recenter.py", "-type", "f"],
                capture_output=True, text=True
            )
            candidates = result.stdout.strip().splitlines()
            if candidates:
                fix_script = Path(candidates[0])
            else:
                print("ERROR: fix_track_recenter.py not found")
                sys.exit(1)

        print(f"  Running: {fix_script}")
        proc = subprocess.run(
            [sys.executable, str(fix_script)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            print(f"  fix_track_recenter.py FAILED (exit {proc.returncode})")
            print(proc.stderr[-500:] if proc.stderr else "")
            sys.exit(1)
        print("  fix_track_recenter.py OK")

        raceline_script = project_root / "planning" / "raceline_opt.py"
        print(f"  Running: {raceline_script}")
        proc = subprocess.run(
            [sys.executable, str(raceline_script)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            print(f"  raceline_opt.py FAILED (exit {proc.returncode})")
            print(proc.stderr[-500:] if proc.stderr else "")
            sys.exit(1)
        print("  raceline_opt.py OK")

    # ── Step 1: verify raceline CSV exists ──
    if not raceline_csv.exists():
        print(f"ERROR: {raceline_csv} does not exist. Use --regen to generate it.")
        sys.exit(1)

    # ── Step 2: build wall distance field ──
    print("\n── Loading wall distance field ──")
    wdf = WallDistanceField(map_dir)
    print(f"  Map: {wdf.H}x{wdf.W}, resolution={wdf.resolution}, origin=({wdf.ox}, {wdf.oy})")

    # ── Step 3: planned line analysis ──
    print("\n── Analysing planned raceline ──")
    planned = analyse_planned_line(raceline_csv, wdf)

    # Pre-compute planned wall distances for cross-referencing with drive logs
    df_plan = pd.read_csv(str(raceline_csv))
    planned_wall_d = wdf.refine(df_plan["x_opt"].values, df_plan["y_opt"].values, thresh=0.65)

    # ── Step 4: drive tests ──
    drive_results = {}  # type: Dict[float, Dict[str, Any]]
    if not args.no_drive:
        print("\n── Drive tests ──")
        for s in args.scales:
            print(f"\n  Scale {s}:")
            dr = run_drive_test(s, project_root)
            if dr.get("status") == "OK" and dr.get("log_path"):
                log_path = os.path.join(str(project_root), dr["log_path"])
                if os.path.exists(log_path):
                    log_m = analyse_drive_log(log_path, wdf, planned_wall_d)
                    dr["log_metrics"] = log_m
                    # format wp as string for display
                    if "min_wall_wp" in log_m:
                        log_m["min_wall_wp"] = str(log_m["min_wall_wp"])
                else:
                    dr["log_metrics"] = {"error": f"log file not found: {log_path}"}
            drive_results[s] = dr

    # ── Step 5: summary ──
    print_summary(planned, drive_results, args.scales)

    # ── Step 6: checks ──
    check_scales = args.scales if not args.no_drive else []
    hard, warn = run_checks(planned, drive_results, check_scales)

    if warn:
        print("\n⚠️  Warnings:")
        for w in warn:
            print(f"  {w}")

    if hard:
        print("\n❌ HARD FAILURES:")
        for h in hard:
            print(f"  {h}")

    # ── Step 7: save JSON ──
    results_dir = project_root / "results"
    results_dir.mkdir(exist_ok=True)
    json_path = results_dir / "regress_latest.json"

    # Build serialisable output
    output = {
        "planned": planned,
        "drive": {},
        "hard_failures": hard,
        "warnings": warn,
    }
    for s in args.scales:
        dr = drive_results.get(s, {})
        entry = dict(dr)
        # remove non-serialisable bits
        entry.pop("stdout_tail", None)
        output["drive"][str(s)] = entry

    with open(str(json_path), "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {json_path}")

    # ── Exit code ──
    if hard:
        print("\nExit code: 1 (HARD failures)")
        sys.exit(1)
    else:
        print("\nExit code: 0 (all HARD checks passed)")
        sys.exit(0)


if __name__ == "__main__":
    main()
