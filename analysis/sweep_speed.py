"""
Sweep planner speed/acceleration limits and controller friction safety across closed-loop runs.
"""

import argparse
import itertools
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_VALIDATION_DIR = str(_ROOT / "validation")
_ANALYSIS_DIR = str(_ROOT / "analysis")
for _d in (_VALIDATION_DIR, _ANALYSIS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from regress_planner import WallDistanceField
from make_report_figures import compute_max_lat_accel


def _make_tag(v_max, a_accel, a_brake, fric):
    # type: (float, float, float, float) -> str
    return "v{:g}_a{:g}_b{:g}_f{:g}".format(v_max, a_accel, a_brake, fric)


def _run_variant(v_max, a_accel, a_brake, fric, scale, out_dir, wdf):
    # type: (float, float, float, float, float, Path, WallDistanceField) -> Dict[str, Any]
    tag = _make_tag(v_max, a_accel, a_brake, fric)
    csv_path = out_dir / "{}.csv".format(tag)

    row = {
        "tag": tag,
        "v_max": v_max,
        "a_accel": a_accel,
        "a_brake": a_brake,
        "fric_safety": fric,
        "scale": scale,
        "planned_est_time_s": float("nan"),
        "sim_time_s": float("nan"),
        "delta_vs_nominal_s": float("nan"),
        "max_abs_cte_m": float("nan"),
        "max_lat_accel_mps2": float("nan"),
        "min_wall_precise_m": float("nan"),
        "status": "FAIL",
        "reasons": "",
    }

    # 1. Run planner
    plan_cmd = [
        sys.executable,
        str(_ROOT / "planning" / "raceline_opt.py"),
        "--v-max", str(v_max),
        "--a-max-accel", str(a_accel),
        "--a-max-brake", str(a_brake),
        "--out", str(csv_path),
    ]
    try:
        p_plan = subprocess.run(
            plan_cmd, cwd=str(_ROOT), capture_output=True, text=True, timeout=300
        )
        m_est = re.search(r"Estimated lap time:\s*([\d.]+)\s*s", p_plan.stdout)
        if m_est:
            row["planned_est_time_s"] = round(float(m_est.group(1)), 2)
        if p_plan.returncode != 0 or not csv_path.exists():
            row["reasons"] = "planner failed (rc={})".format(p_plan.returncode)
            return row
    except Exception as e:
        row["reasons"] = "planner error: {}".format(e)
        return row

    # 2. Run Pure Pursuit
    drive_cmd = [
        sys.executable,
        str(_ROOT / "Src" / "pure_pursuit.py"),
        "--ref", str(csv_path),
        "--speed-scale", str(scale),
        "--fric-safety", str(fric),
        "--headless",
        "--laps", "1",
        "--log-all",
    ]
    try:
        p_drv = subprocess.run(
            drive_cmd, cwd=str(_ROOT), capture_output=True, text=True, timeout=600
        )
        stdout = p_drv.stdout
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
        return row

    sim_time = float(lap_match.group(1))
    max_cte = float(lap_match.group(4))
    row["sim_time_s"] = round(sim_time, 3)
    row["max_abs_cte_m"] = round(max_cte, 4)

    log_path = log_match.group(1) if log_match else ""
    if not log_path:
        row["reasons"] = "missing full run log path"
        return row

    full_log = _ROOT / log_path if not Path(log_path).is_absolute() else Path(log_path)
    if not full_log.exists():
        row["reasons"] = "log file not found: {}".format(log_path)
        return row

    df = pd.read_csv(str(full_log))
    car_x = df["x"].values
    car_y = df["y"].values
    coarse = wdf.query(car_x, car_y)
    precise = wdf.refine(car_x, car_y, thresh=float(np.min(coarse)) + 0.15)
    min_wall = float(np.min(precise))
    max_lat = compute_max_lat_accel(df)

    row["min_wall_precise_m"] = round(min_wall, 4)
    row["max_lat_accel_mps2"] = round(max_lat, 3)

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
        description="Sweep planner V_MAX/A_MAX_ACCEL/A_MAX_BRAKE and controller fric-safety."
    )
    parser.add_argument("--vmax", nargs="+", type=float, default=[8.0, 9.0, 10.0],
                        help="List of V_MAX values (default: 8 9 10)")
    parser.add_argument("--a-accel", nargs="+", type=float, default=[7.0, 8.0],
                        help="List of A_MAX_ACCEL values (default: 7 8)")
    parser.add_argument("--a-brake", nargs="+", type=float, default=[8.0, 9.0],
                        help="List of A_MAX_BRAKE values (default: 8 9)")
    parser.add_argument("--fric-safety", nargs="+", type=float, default=[0.9],
                        help="List of fric-safety values (default: 0.9)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Speed scale (default: 1.0)")
    parser.add_argument("--out-dir", type=str, default="results/sweep",
                        help="Output directory (default: results/sweep)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(args.vmax, args.a_accel, args.a_brake, args.fric_safety))
    nominal = (8.0, 7.0, 8.0, 0.9)
    if nominal in combos:
        combos.remove(nominal)
        combos.insert(0, nominal)

    wdf = WallDistanceField(_ROOT / "Src" / "Map")

    rows = []  # type: List[Dict[str, Any]]
    for v_max, a_accel, a_brake, fric in combos:
        try:
            row = _run_variant(v_max, a_accel, a_brake, fric, args.scale, out_dir, wdf)
        except Exception as e:
            row = {
                "tag": _make_tag(v_max, a_accel, a_brake, fric),
                "v_max": v_max,
                "a_accel": a_accel,
                "a_brake": a_brake,
                "fric_safety": fric,
                "scale": args.scale,
                "planned_est_time_s": float("nan"),
                "sim_time_s": float("nan"),
                "delta_vs_nominal_s": float("nan"),
                "max_abs_cte_m": float("nan"),
                "max_lat_accel_mps2": float("nan"),
                "min_wall_precise_m": float("nan"),
                "status": "FAIL",
                "reasons": "unexpected error: {}".format(e),
            }
        rows.append(row)

    nominal_tag = _make_tag(*nominal)
    nominal_time = None  # type: Optional[float]
    for r in rows:
        if r["tag"] == nominal_tag and np.isfinite(r["sim_time_s"]):
            nominal_time = float(r["sim_time_s"])
            break

    if nominal_time is not None:
        for r in rows:
            if np.isfinite(r["sim_time_s"]):
                r["delta_vs_nominal_s"] = round(float(r["sim_time_s"]) - nominal_time, 3)

    df_out = pd.DataFrame(rows)
    out_csv = out_dir / "sweep_speed.csv"
    df_out.to_csv(str(out_csv), index=False)

    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    df_print = df_out.copy()
    df_print["_rank"] = df_print["status"].map(lambda s: rank.get(s, 3))
    df_print = df_print.sort_values(
        by=["_rank", "sim_time_s"], ascending=[True, True], na_position="last"
    ).drop(columns=["_rank"])

    print("\n=== Speed Limit Sweep Summary (scale={}) ===".format(args.scale))
    print(df_print.to_string(index=False))
    print("\nSaved sweep results to {}".format(out_csv))


if __name__ == "__main__":
    main()

