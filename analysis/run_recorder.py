"""
Per-run telemetry, parameters, summary metrics, and 2x2 plot recorder.
"""

import argparse
import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_VALIDATION_DIR = str(_ROOT / "validation")
_ANALYSIS_DIR = str(_ROOT / "analysis")
for _d in (_VALIDATION_DIR, _ANALYSIS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from regress_planner import WallDistanceField
from make_report_figures import (
    compute_arc_length,
    compute_max_lat_accel,
    compute_steering_metrics,
)


def _extract_timestamp(log_path):
    # type: (Path) -> str
    m = re.search(r"(\d{8}_\d{6})", log_path.name)
    if m:
        return m.group(1)
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _extract_scale(log_path, args_dict):
    # type: (Path, Dict[str, Any]) -> str
    for key in ("speed_scale", "scale"):
        if key in args_dict and args_dict[key] is not None:
            return str(args_dict[key])
    m = re.search(r"_s([\d.]+)", log_path.name)
    if m:
        return m.group(1)
    return "unknown"


def _git_info():
    # type: () -> Dict[str, Any]
    commit = "unknown"
    dirty = None
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0:
            commit = p.stdout.strip()
        s = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if s.returncode == 0:
            dirty = bool(s.stdout.strip())
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def save_run(log_path, args_dict, ref_path, status, runs_dir="results/runs"):
    # type: (str, Dict[str, Any], str, str, str) -> Optional[str]
    log_p = Path(log_path)
    args_dict = dict(args_dict or {})
    ts = _extract_timestamp(log_p)
    ref_stem = Path(ref_path).stem if ref_path else "unknown"
    scale_str = _extract_scale(log_p, args_dict)

    base_runs = Path(runs_dir)
    if not base_runs.is_absolute():
        base_runs = _ROOT / base_runs
    run_dir = base_runs / "{}_{}_s{}".format(ts, ref_stem, scale_str)

    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print("WARNING: could not create run directory {}: {}".format(run_dir, e))
        return None

    # 1. telemetry.csv
    try:
        shutil.copy2(str(log_p), str(run_dir / "telemetry.csv"))
    except Exception as e:
        print("WARNING: failed to copy telemetry.csv: {}".format(e))

    # 2. params.json
    try:
        git_meta = _git_info()
        params_payload = {
            "timestamp": ts,
            "ref_path": str(ref_path),
            "python_version": sys.version,
            "git_commit": git_meta["git_commit"],
            "git_dirty": git_meta["git_dirty"],
            "args": args_dict,
        }
        with open(str(run_dir / "params.json"), "w") as f:
            json.dump(params_payload, f, indent=2, default=str)
    except Exception as e:
        print("WARNING: failed to write params.json: {}".format(e))

    # Load telemetry for summary + plot
    df = None
    s = None
    wall_d = None
    try:
        df = pd.read_csv(str(log_p))
        s = compute_arc_length(df["x"].values, df["y"].values)
        map_dir = _ROOT / "Src" / "Map"
        wdf = WallDistanceField(map_dir)
        coarse = wdf.query(df["x"].values, df["y"].values)
        wall_d = wdf.refine(df["x"].values, df["y"].values, thresh=float(np.min(coarse)) + 0.15)
    except Exception as e:
        print("WARNING: failed to load telemetry/wall distances: {}".format(e))

    # 3. summary.json
    try:
        if df is not None and len(df) > 0:
            acte = np.abs(df["cte_signed"].values)
            lap_time_s = float(df["sim_t"].iloc[-1])
            max_lat = compute_max_lat_accel(df) if len(df) >= 15 else float("nan")
            sign_changes, mean_rate = compute_steering_metrics(df)
            min_wall = float(np.min(wall_d)) if wall_d is not None else float("nan")
            summary_payload = {
                "status": str(status),
                "lap_time_s": round(lap_time_s, 4),
                "max_abs_cte_m": round(float(np.max(acte)), 4),
                "mean_abs_cte_m": round(float(np.mean(acte)), 4),
                "p95_abs_cte_m": round(float(np.percentile(acte, 95)), 4),
                "min_wall_precise_m": round(min_wall, 4) if np.isfinite(min_wall) else None,
                "max_lat_accel_mps2": round(max_lat, 3) if np.isfinite(max_lat) else None,
                "steer_sign_changes": int(sign_changes),
                "mean_abs_steer_rate_radps": round(mean_rate, 4),
            }
            if "lap" in df.columns:
                lap_times_s = []
                per_lap = {}
                prev_end_t = 0.0
                for lap_val in sorted(df["lap"].dropna().unique()):
                    mask = (df["lap"].values == lap_val)
                    df_lap = df.loc[mask]
                    if len(df_lap) == 0:
                        continue
                    end_t = float(df_lap["sim_t"].iloc[-1])
                    lap_dur = end_t - prev_end_t
                    prev_end_t = end_t
                    lap_times_s.append(round(lap_dur, 4))

                    acte_lap = np.abs(df_lap["cte_signed"].values)
                    min_wall_lap = float(np.min(wall_d[mask])) if wall_d is not None else float("nan")
                    max_lat_lap = compute_max_lat_accel(df_lap) if len(df_lap) >= 15 else float("nan")
                    per_lap[str(int(lap_val))] = {
                        "max_abs_cte_m": round(float(np.max(acte_lap)), 4),
                        "mean_abs_cte_m": round(float(np.mean(acte_lap)), 4),
                        "min_wall_precise_m": round(min_wall_lap, 4) if np.isfinite(min_wall_lap) else None,
                        "max_lat_accel_mps2": round(max_lat_lap, 3) if np.isfinite(max_lat_lap) else None,
                    }
                summary_payload["lap_times_s"] = lap_times_s
                summary_payload["flying_lap_time_s"] = lap_times_s[1] if len(lap_times_s) >= 2 else None
                summary_payload["per_lap"] = per_lap
        else:
            summary_payload = {"status": str(status)}
        with open(str(run_dir / "summary.json"), "w") as f:
            json.dump(summary_payload, f, indent=2)
    except Exception as e:
        print("WARNING: failed to write summary.json: {}".format(e))

    # 4. run.png (2x2 summary)
    try:
        if df is not None and s is not None and len(df) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

            axes[0, 0].plot(s, df["v_target"].values, "--", color="#ff7f0e", lw=1.1, label="v_target")
            axes[0, 0].plot(s, df["v"].values, color="#2ca02c", lw=1.2, label="v")
            axes[0, 0].set_title("Speed Profile")
            axes[0, 0].set_xlabel("Arc Length [m]")
            axes[0, 0].set_ylabel("Speed [m/s]")
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].legend(loc="lower right", fontsize=8)

            axes[0, 1].plot(s, df["cte_signed"].values, color="#1f77b4", lw=1.1)
            axes[0, 1].axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
            axes[0, 1].set_title("Signed Cross-Track Error")
            axes[0, 1].set_xlabel("Arc Length [m]")
            axes[0, 1].set_ylabel("Signed CTE [m]")
            axes[0, 1].grid(True, alpha=0.3)

            if wall_d is not None:
                axes[1, 0].plot(s, wall_d, color="#1f77b4", lw=1.1)
                axes[1, 0].axhline(0.25, color="#d62728", ls="--", lw=1.0, label="0.25 m")
                axes[1, 0].axhline(0.33, color="#ff7f0e", ls=":", lw=1.1, label="0.33 m")
                axes[1, 0].legend(loc="upper right", fontsize=8)
            axes[1, 0].set_title("Wall Clearance (Car Centre)")
            axes[1, 0].set_xlabel("Arc Length [m]")
            axes[1, 0].set_ylabel("Wall Distance [m]")
            axes[1, 0].grid(True, alpha=0.3)

            axes[1, 1].plot(df["sim_t"].values, df["delta"].values, color="#9467bd", lw=1.0)
            axes[1, 1].axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
            axes[1, 1].set_title("Steering Angle")
            axes[1, 1].set_xlabel("Time [s]")
            axes[1, 1].set_ylabel("delta [rad]")
            axes[1, 1].grid(True, alpha=0.3)

            fig.suptitle("Run Summary: {} ({})".format(run_dir.name, status), fontsize=12)
            fig.tight_layout()
            fig.savefig(str(run_dir / "run.png"), dpi=150)
            plt.close(fig)
    except Exception as e:
        print("WARNING: failed to save run.png: {}".format(e))

    return str(run_dir)


def main():
    # type: () -> None
    parser = argparse.ArgumentParser(description="Back-fill a recorded run bundle from a log CSV.")
    parser.add_argument("--log", required=True, help="Path to run log CSV")
    parser.add_argument("--ref", required=True, help="Path to reference raceline CSV")
    parser.add_argument("--scale", type=float, default=None, help="Speed scale (optional)")
    parser.add_argument("--runs-dir", default="results/runs", help="Output runs directory (default: results/runs)")
    parser.add_argument("--status", default="OK", help="Run status OK or CRASH (default: OK)")
    args = parser.parse_args()

    args_dict = vars(args).copy()
    if args.scale is not None:
        args_dict["speed_scale"] = args.scale

    out = save_run(args.log, args_dict, args.ref, args.status, runs_dir=args.runs_dir)
    if out:
        print("Recorded run bundle: {}".format(out))


if __name__ == "__main__":
    main()

