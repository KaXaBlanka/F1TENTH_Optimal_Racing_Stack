"""
Run perturbed-spawn robustness experiments for Pure Pursuit.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_VALIDATION_DIR = str(_ROOT / "validation")
if _VALIDATION_DIR not in sys.path:
    sys.path.insert(0, _VALIDATION_DIR)

from regress_planner import WallDistanceField


def run_single(scale, ref, offset_m, yaw_deg, wdf):
    # type: (float, str, float, float, WallDistanceField) -> Dict[str, Any]
    cmd = [
        sys.executable,
        str(_ROOT / "Src" / "pure_pursuit.py"),
        "--speed-scale", str(scale),
        "--headless",
        "--laps", "1",
        "--log-all",
        "--ref", ref,
        "--spawn-offset", str(offset_m),
        "--spawn-yaw-deg", str(yaw_deg),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
        stdout = proc.stdout
    except subprocess.TimeoutExpired:
        return {
            "status": "CRASH",
            "sim_time_s": float("nan"),
            "max_abs_cte_m": float("nan"),
            "min_wall_precise_m": float("nan"),
            "log_path": "",
        }

    lap_match = re.search(
        r"LAP COMPLETED\s+lap=\d+\s+sim_time=([\d.]+)s\s+"
        r"max_v=([\d.]+)\s+mean_v=([\d.]+)\s+"
        r"max_\|CTE\|=([\d.]+)",
        stdout,
    )
    log_match = re.search(r"Full run log\s*:\s*(\S+)", stdout)
    log_path = log_match.group(1) if log_match else ""

    if lap_match is None:
        return {
            "status": "CRASH",
            "sim_time_s": float("nan"),
            "max_abs_cte_m": float("nan"),
            "min_wall_precise_m": float("nan"),
            "log_path": log_path,
        }

    sim_time_s = float(lap_match.group(1))
    max_abs_cte_m = float(lap_match.group(4))
    min_wall_precise_m = float("nan")

    if log_path:
        full_log = _ROOT / log_path if not Path(log_path).is_absolute() else Path(log_path)
        if full_log.exists():
            df = pd.read_csv(str(full_log))
            car_x = df["x"].values
            car_y = df["y"].values
            coarse = wdf.query(car_x, car_y)
            precise = wdf.refine(car_x, car_y, thresh=float(np.min(coarse)) + 0.15)
            min_wall_precise_m = float(np.min(precise))

    return {
        "status": "OK",
        "sim_time_s": sim_time_s,
        "max_abs_cte_m": max_abs_cte_m,
        "min_wall_precise_m": min_wall_precise_m,
        "log_path": log_path,
    }


def main():
    # type: () -> None
    parser = argparse.ArgumentParser(
        description="Run spawn-perturbation robustness experiments for Pure Pursuit."
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Speed scale (default: 1.0)")
    parser.add_argument("--n", type=int, default=5, help="Number of runs including nominal i=0 (default: 5)")
    parser.add_argument("--ref", type=str, default="Src/Map/optimal_raceline.csv",
                        help="Raceline CSV path (default: Src/Map/optimal_raceline.csv)")
    parser.add_argument("--max-offset", type=float, default=0.15,
                        help="Max lateral spawn offset in metres (default: 0.15)")
    parser.add_argument("--max-yaw-deg", type=float, default=5.0,
                        help="Max spawn yaw perturbation in degrees (default: 5.0)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    parser.add_argument("--tag", type=str, default="race", help="Output tag (default: race)")
    args = parser.parse_args()

    wdf = WallDistanceField(_ROOT / "Src" / "Map")
    rng = np.random.default_rng(args.seed)

    rows = []  # type: List[Dict[str, Any]]
    for i in range(args.n):
        if i == 0:
            offset_m = 0.0
            yaw_deg = 0.0
        else:
            offset_m = float(rng.uniform(-args.max_offset, args.max_offset))
            yaw_deg = float(rng.uniform(-args.max_yaw_deg, args.max_yaw_deg))

        res = run_single(args.scale, args.ref, offset_m, yaw_deg, wdf)
        rows.append({
            "run": i,
            "offset_m": round(offset_m, 4),
            "yaw_deg": round(yaw_deg, 3),
            "status": res["status"],
            "sim_time_s": round(res["sim_time_s"], 3) if np.isfinite(res["sim_time_s"]) else float("nan"),
            "max_abs_cte_m": round(res["max_abs_cte_m"], 4) if np.isfinite(res["max_abs_cte_m"]) else float("nan"),
            "min_wall_precise_m": round(res["min_wall_precise_m"], 4) if np.isfinite(res["min_wall_precise_m"]) else float("nan"),
            "log_path": res["log_path"],
        })

    out_dir = _ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "robustness_{}_s{}.csv".format(args.tag, args.scale)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(str(out_csv), index=False)

    print("\n=== Robustness Summary (tag={}, scale={}) ===".format(args.tag, args.scale))
    print(df_out.to_string(index=False))

    ok_times = df_out.loc[df_out["status"] == "OK", "sim_time_s"].dropna().values
    n_crashes = int((df_out["status"] != "OK").sum())
    if len(ok_times) > 0:
        print(
            "\nCompleted: {}/{} | Crashes: {} | sim_time_s: mean={:.3f}, std={:.3f}, min={:.3f}, max={:.3f}".format(
                len(ok_times),
                args.n,
                n_crashes,
                float(np.mean(ok_times)),
                float(np.std(ok_times)),
                float(np.min(ok_times)),
                float(np.max(ok_times)),
            )
        )
    else:
        print("\nCompleted: 0/{} | Crashes: {} | No completed runs.".format(args.n, n_crashes))
    print("Saved results to {}".format(out_csv))


if __name__ == "__main__":
    main()

