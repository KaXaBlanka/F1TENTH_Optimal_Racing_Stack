"""
Sweep Pure Pursuit controller parameters across closed-loop runs on a fixed raceline.
"""

import argparse
import csv
import itertools
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_VALIDATION_DIR = str(_ROOT / "validation")
_ANALYSIS_DIR = str(_ROOT / "analysis")
for _d in (_VALIDATION_DIR, _ANALYSIS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from regress_planner import WallDistanceField
from make_report_figures import compute_max_lat_accel, compute_steering_metrics

CSV_COLUMNS = [
    "k_lookahead",
    "v_window_pts",
    "speed_smoothing",
    "fric_preview",
    "fric_safety",
    "scale",
    "sim_time_s",
    "max_abs_cte_m",
    "max_lat_accel_mps2",
    "min_wall_precise_m",
    "steer_sign_changes",
    "status",
    "reasons",
]


def _combo_key(k_la, v_win, spd_sm, fric_prev, fric_safe, scale):
    # type: (float, int, float, float, float, float) -> Tuple[float, int, float, float, float, float]
    return (
        round(float(k_la), 6),
        int(v_win),
        round(float(spd_sm), 6),
        round(float(fric_prev), 6),
        round(float(fric_safe), 6),
        round(float(scale), 6),
    )


def _load_existing_keys(csv_path):
    # type: (Path) -> Set[Tuple[float, int, float, float, float, float]]
    keys = set()  # type: Set[Tuple[float, int, float, float, float, float]]
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return keys
    df = pd.read_csv(str(csv_path))
    for _, row in df.iterrows():
        try:
            keys.add(_combo_key(
                row["k_lookahead"],
                int(row["v_window_pts"]),
                row["speed_smoothing"],
                row["fric_preview"],
                row["fric_safety"],
                row["scale"],
            ))
        except Exception:
            continue
    return keys


def _append_row(csv_path, row):
    # type: (Path, Dict[str, Any]) -> None
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(str(csv_path), "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def _run_combo(ref_path, scale, k_la, v_win, spd_sm, fric_prev, fric_safe, wdf):
    # type: (Path, float, float, int, float, float, float, WallDistanceField) -> Dict[str, Any]
    row = {
        "k_lookahead": k_la,
        "v_window_pts": v_win,
        "speed_smoothing": spd_sm,
        "fric_preview": fric_prev,
        "fric_safety": fric_safe,
        "scale": scale,
        "sim_time_s": "",
        "max_abs_cte_m": "",
        "max_lat_accel_mps2": "",
        "min_wall_precise_m": "",
        "steer_sign_changes": "",
        "status": "FAIL",
        "reasons": "",
    }

    drive_cmd = [
        sys.executable,
        str(_ROOT / "Src" / "pure_pursuit.py"),
        "--ref", str(ref_path),
        "--speed-scale", str(scale),
        "--k-lookahead", str(k_la),
        "--v-window-pts", str(v_win),
        "--speed-smoothing", str(spd_sm),
        "--fric-preview", str(fric_prev),
        "--fric-safety", str(fric_safe),
        "--headless",
        "--laps", "1",
        "--log-all",
    ]

    try:
        proc = subprocess.run(
            drive_cmd, cwd=str(_ROOT), capture_output=True, text=True, timeout=600
        )
        stdout = proc.stdout
    except subprocess.TimeoutExpired:
        row["reasons"] = "timeout (600s)"
        return row
    except Exception as e:
        row["reasons"] = "drive error: {}".format(e)
        return row

    lap_match = re.search(
        r"LAP COMPLETED\s+lap=\d+\s+sim_time=([\d.]+)s\s+"
        r"max_v=([\d.]+)\s+mean_v=([\d.]+)\s+"
        r"max_\|CTE\|=([\d.]+)",
        stdout,
    )
    log_match = re.search(r"Full run log\s*:\s*(\S+)", stdout)

    if lap_match is None:
        row["reasons"] = "crash (no LAP COMPLETED)"
        if log_match:
            crash_log = _ROOT / log_match.group(1) if not Path(log_match.group(1)).is_absolute() else Path(log_match.group(1))
            if crash_log.exists():
                try:
                    crash_log.unlink()
                except Exception:
                    pass
        return row

    sim_time = float(lap_match.group(1))
    max_cte = float(lap_match.group(4))
    row["sim_time_s"] = round(sim_time, 3)
    row["max_abs_cte_m"] = round(max_cte, 4)

    log_path_str = log_match.group(1) if log_match else ""
    if not log_path_str:
        row["reasons"] = "missing full run log path"
        return row

    full_log = _ROOT / log_path_str if not Path(log_path_str).is_absolute() else Path(log_path_str)
    if not full_log.exists():
        row["reasons"] = "log file not found: {}".format(log_path_str)
        return row

    try:
        df = pd.read_csv(str(full_log))
        car_x = df["x"].values
        car_y = df["y"].values
        coarse = wdf.query(car_x, car_y)
        precise = wdf.refine(car_x, car_y, thresh=float(np.min(coarse)) + 0.15)
        min_wall = float(np.min(precise))
        max_lat = compute_max_lat_accel(df)
        sign_changes, _ = compute_steering_metrics(df)
    finally:
        try:
            full_log.unlink()
        except Exception:
            pass

    row["min_wall_precise_m"] = round(min_wall, 4)
    row["max_lat_accel_mps2"] = round(max_lat, 3)
    row["steer_sign_changes"] = int(sign_changes)

    fail_reasons = []  # type: List[str]
    if max_cte > 0.15:
        fail_reasons.append("max_cte {:.3f} > 0.15".format(max_cte))
    if max_lat > 10.3:
        fail_reasons.append("max_lat {:.1f} > 10.3".format(max_lat))
    if min_wall < 0.25:
        fail_reasons.append("min_wall {:.3f} < 0.25".format(min_wall))

    if fail_reasons:
        row["status"] = "FAIL"
        row["reasons"] = "; ".join(fail_reasons)
    elif min_wall < 0.33:
        row["status"] = "WARN"
        row["reasons"] = "min_wall {:.3f} < 0.33".format(min_wall)
    else:
        row["status"] = "PASS"
        row["reasons"] = ""

    return row


def main():
    # type: () -> None
    parser = argparse.ArgumentParser(
        description="Sweep Pure Pursuit controller parameters sequentially."
    )
    parser.add_argument(
        "--ref", type=str, default="results/sweep/v9_a8_b9_f0.9.csv",
        help="Reference raceline CSV (default: results/sweep/v9_a8_b9_f0.9.csv)",
    )
    parser.add_argument(
        "--scale", type=float, default=1.0,
        help="Speed scale (default: 1.0)",
    )
    parser.add_argument(
        "--k-lookahead", nargs="+", type=float, default=[0.10, 0.15, 0.20],
        help="List of k_lookahead values (default: 0.10 0.15 0.20)",
    )
    parser.add_argument(
        "--v-window-pts", nargs="+", type=int, default=[3, 5, 8],
        help="List of v_window_pts values (default: 3 5 8)",
    )
    parser.add_argument(
        "--speed-smoothing", nargs="+", type=float, default=[0.2, 0.3, 0.5],
        help="List of speed_smoothing values (default: 0.2 0.3 0.5)",
    )
    parser.add_argument(
        "--fric-preview", nargs="+", type=float, default=[3.0, 5.0, 8.0],
        help="List of fric_preview values (default: 3 5 8)",
    )
    parser.add_argument(
        "--fric-safety", nargs="+", type=float, default=[0.9, 0.95],
        help="List of fric_safety values (default: 0.9 0.95)",
    )
    parser.add_argument(
        "--out-dir", type=str, default="results/sweep_ctrl",
        help="Output directory (default: results/sweep_ctrl)",
    )
    args = parser.parse_args()

    ref_path = Path(args.ref)
    if not ref_path.is_absolute():
        ref_path = _ROOT / ref_path

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "sweep_controller.csv"

    combos = list(itertools.product(
        args.k_lookahead,
        args.v_window_pts,
        args.speed_smoothing,
        args.fric_preview,
        args.fric_safety,
    ))
    nominal = (0.15, 5, 0.3, 5.0, 0.9)
    if nominal in combos:
        combos.remove(nominal)
        combos.insert(0, nominal)

    existing_keys = _load_existing_keys(out_csv)
    wdf = WallDistanceField(_ROOT / "Src" / "Map")

    total = len(combos)
    for idx, (k_la, v_win, spd_sm, fric_prev, fric_safe) in enumerate(combos, start=1):
        key = _combo_key(k_la, v_win, spd_sm, fric_prev, fric_safe, args.scale)
        if key in existing_keys:
            print("[{}/{}] SKIP k={} vw={} sm={} fp={} fs={} (already in CSV)".format(
                idx, total, k_la, v_win, spd_sm, fric_prev, fric_safe
            ))
            continue

        try:
            row = _run_combo(
                ref_path, args.scale, k_la, v_win, spd_sm, fric_prev, fric_safe, wdf
            )
        except Exception as e:
            row = {
                "k_lookahead": k_la,
                "v_window_pts": v_win,
                "speed_smoothing": spd_sm,
                "fric_preview": fric_prev,
                "fric_safety": fric_safe,
                "scale": args.scale,
                "sim_time_s": "",
                "max_abs_cte_m": "",
                "max_lat_accel_mps2": "",
                "min_wall_precise_m": "",
                "steer_sign_changes": "",
                "status": "FAIL",
                "reasons": "unexpected error: {}".format(e),
            }

        _append_row(out_csv, row)
        existing_keys.add(key)

        t_str = "{}s".format(row["sim_time_s"]) if row["sim_time_s"] != "" else "CRASH"
        cte_str = "{}".format(row["max_abs_cte_m"]) if row["max_abs_cte_m"] != "" else "-"
        wall_str = "{}".format(row["min_wall_precise_m"]) if row["min_wall_precise_m"] != "" else "-"
        print("[{}/{}] k={} vw={} sm={} fp={} fs={} -> {} time={} cte={} wall={}".format(
            idx, total, k_la, v_win, spd_sm, fric_prev, fric_safe,
            row["status"], t_str, cte_str, wall_str
        ))

    if out_csv.exists() and out_csv.stat().st_size > 0:
        df_all = pd.read_csv(str(out_csv))
        counts = df_all["status"].value_counts().to_dict()
        n_pass = int(counts.get("PASS", 0))
        n_warn = int(counts.get("WARN", 0))
        n_fail = int(counts.get("FAIL", 0))

        df_pass = df_all[df_all["status"] == "PASS"].copy()
        df_pass = df_pass.sort_values(by=["sim_time_s"], ascending=[True]).head(10)

        print("\n=== Top 10 Fastest PASS Rows ===")
        if len(df_pass) > 0:
            print(df_pass.to_string(index=False))
        else:
            print("(none)")
        print("\nCounts: PASS={}  WARN={}  FAIL={}".format(n_pass, n_warn, n_fail))
        print("Saved sweep results to {}".format(out_csv))


if __name__ == "__main__":
    main()

