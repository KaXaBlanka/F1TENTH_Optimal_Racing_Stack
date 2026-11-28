"""
Flying-lap table: run 2-lap experiments across raceline variants and speed
scales, then produce a CSV summary and grouped-bar figure comparing
standing-start vs flying-lap times.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from make_report_figures import compute_max_lat_accel


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def parse_line_spec(spec):
    # type: (str) -> Tuple[str, str, float]
    """Parse NAME=CSV[:FRIC_SAFETY] -> (name, csv_path, fric_safety)."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            "Expected NAME=CSV[:FRIC_SAFETY], got: {}".format(spec)
        )
    name, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 1)
    csv_path = parts[0]
    fric_safety = float(parts[1]) if len(parts) > 1 else 0.9
    return name.strip(), csv_path.strip(), fric_safety


def build_parser():
    # type: () -> argparse.ArgumentParser
    parser = argparse.ArgumentParser(
        description="Run 2-lap experiments and build a flying-lap comparison table."
    )
    parser.add_argument(
        "--line",
        action="append",
        default=[],
        help=(
            "NAME=CSV[:FRIC_SAFETY] (repeatable). "
            "Default: raceline=Src/Map/optimal_raceline.csv, "
            "midline=Src/Map/midline_raceline.csv, "
            "fast=Src/Map/fast_raceline.csv:0.95"
        ),
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[0.6, 0.8, 1.0],
        help="Speed scales to sweep (default: 0.6 0.8 1.0)",
    )
    parser.add_argument(
        "--out-csv",
        default="docs/flying_lap_table.csv",
        help="Output CSV path (default: docs/flying_lap_table.csv)",
    )
    parser.add_argument(
        "--out-fig",
        default="docs/figures/fig_flying_lap.png",
        help="Output figure path (default: docs/figures/fig_flying_lap.png)",
    )
    return parser


DEFAULT_LINES = [
    ("raceline", "Src/Map/optimal_raceline.csv", 0.9),
    ("midline", "Src/Map/midline_raceline.csv", 0.9),
    ("fast", "Src/Map/fast_raceline.csv", 0.95),
]


# ------------------------------------------------------------------
# Run one 2-lap experiment
# ------------------------------------------------------------------
def run_experiment(ref_csv, scale, fric_safety, project_root):
    # type: (str, float, float, Path) -> Dict[str, Any]
    """Run pure_pursuit.py --laps 2 and parse the two LAP COMPLETED lines."""
    cmd = [
        sys.executable,
        str(project_root / "Src" / "pure_pursuit.py"),
        "--ref", str(ref_csv),
        "--speed-scale", str(scale),
        "--fric-safety", str(fric_safety),
        "--headless",
        "--laps", "2",
        "--log-all",
    ]
    print("  CMD: {}".format(" ".join(cmd)))
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=900,
        )
        stdout = proc.stdout
    except subprocess.TimeoutExpired:
        return {"status": "CRASH", "reason": "timeout"}

    # Parse the two LAP COMPLETED lines
    lap_pattern = re.compile(
        r"LAP COMPLETED\s+lap=(\d+)\s+sim_time=([\d.]+)s\s+"
        r"max_v=([\d.]+)\s+mean_v=([\d.]+)\s+"
        r"max_\|CTE\|=([\d.]+)\s+mean_\|CTE\|=([\d.]+).*?"
        r"lap_time=([\d.]+)s"
    )
    lap_matches = lap_pattern.findall(stdout)
    if len(lap_matches) < 2:
        tail = "\n".join(stdout.splitlines()[-15:])
        print("    CRASH — found {} LAP COMPLETED lines".format(len(lap_matches)))
        if tail.strip():
            print("    stdout tail:\n{}".format(tail))
        return {"status": "CRASH", "reason": "fewer than 2 LAP COMPLETED lines"}

    # lap_matches[i] = (lap_num, sim_time, max_v, mean_v, max_cte, mean_cte, lap_time)
    lap1_time = float(lap_matches[0][6])
    lap2_time = float(lap_matches[1][6])

    # Parse full run log path
    log_match = re.search(r"Full run log\s*:\s*(\S+)", stdout)
    log_path = log_match.group(1) if log_match else None

    return {
        "status": "OK",
        "lap1_time": lap1_time,
        "lap2_time": lap2_time,
        "log_path": log_path,
    }


# ------------------------------------------------------------------
# Per-lap metrics from the full log
# ------------------------------------------------------------------
def compute_per_lap_metrics(log_path, wdf, project_root):
    # type: (str, WallDistanceField, Path) -> Dict[str, Any]
    """
    Read the full log CSV (which has a 'lap' column for --laps 2 runs).
    Return per-lap max |CTE|, mean |CTE|, max lateral accel,
    and whole-run min wall distance (precise).
    """
    full_path = log_path
    if not os.path.isabs(full_path):
        full_path = str(project_root / full_path)
    if not os.path.exists(full_path):
        return {"error": "log not found: {}".format(full_path)}

    df = pd.read_csv(full_path)
    if "lap" not in df.columns:
        return {"error": "no 'lap' column in log"}

    # Whole-run wall distance
    coarse = wdf.query(df["x"].values, df["y"].values)
    thresh = float(np.min(coarse)) + 0.15
    wall_d = wdf.refine(df["x"].values, df["y"].values, thresh=thresh)
    min_wall = float(np.min(wall_d))

    per_lap = {}  # type: Dict[int, Dict[str, float]]
    for lap_val in sorted(df["lap"].dropna().unique()):
        lap_int = int(lap_val)
        mask = df["lap"].values == lap_val
        df_lap = df.loc[mask]
        if len(df_lap) == 0:
            continue
        acte = np.abs(df_lap["cte_signed"].values)
        max_cte = float(np.max(acte))
        mean_cte = float(np.mean(acte))
        max_lat = compute_max_lat_accel(df_lap) if len(df_lap) >= 15 else float("nan")
        per_lap[lap_int] = {
            "max_abs_cte_m": round(max_cte, 4),
            "mean_abs_cte_m": round(mean_cte, 4),
            "max_lat_accel_mps2": round(max_lat, 3) if np.isfinite(max_lat) else None,
        }

    return {
        "min_wall_precise_m": round(min_wall, 4),
        "per_lap": per_lap,
    }


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    # type: () -> None
    parser = build_parser()
    args = parser.parse_args()

    # Resolve line specs
    if args.line:
        lines = [parse_line_spec(s) for s in args.line]
    else:
        lines = list(DEFAULT_LINES)

    project_root = _ROOT
    map_dir = project_root / "Src" / "Map"
    wdf = WallDistanceField(map_dir)

    rows = []  # type: List[Dict[str, Any]]

    for line_name, csv_path, fric_safety in lines:
        for scale in args.scales:
            tag = "{}_s{}".format(line_name, scale)
            print("\n── {} ──".format(tag))
            result = run_experiment(csv_path, scale, fric_safety, project_root)

            if result["status"] != "OK":
                rows.append({
                    "line": line_name,
                    "scale": scale,
                    "fric_safety": fric_safety,
                    "status": "CRASH",
                    "lap1_time_s": None,
                    "lap2_flying_s": None,
                    "delta_s": None,
                    "lap1_max_cte_m": None,
                    "lap2_max_cte_m": None,
                    "lap1_mean_cte_m": None,
                    "lap2_mean_cte_m": None,
                    "lap1_max_lat_accel": None,
                    "lap2_max_lat_accel": None,
                    "min_wall_precise_m": None,
                })
                continue

            lap1 = result["lap1_time"]
            lap2 = result["lap2_time"]
            delta = lap1 - lap2

            # Per-lap metrics
            metrics = {}  # type: Dict[str, Any]
            if result.get("log_path"):
                metrics = compute_per_lap_metrics(
                    result["log_path"], wdf, project_root
                )

            per_lap = metrics.get("per_lap", {})
            lap1_m = per_lap.get(1, {})
            lap2_m = per_lap.get(2, {})

            # Status: PASS if max CTE < 0.15 for both laps, else FAIL
            lap1_max_cte = lap1_m.get("max_abs_cte_m")
            lap2_max_cte = lap2_m.get("max_abs_cte_m")
            status = "PASS"
            if lap1_max_cte is not None and lap1_max_cte > 0.15:
                status = "FAIL"
            if lap2_max_cte is not None and lap2_max_cte > 0.15:
                status = "FAIL"

            rows.append({
                "line": line_name,
                "scale": scale,
                "fric_safety": fric_safety,
                "status": status,
                "lap1_time_s": round(lap1, 4),
                "lap2_flying_s": round(lap2, 4),
                "delta_s": round(delta, 4),
                "lap1_max_cte_m": lap1_m.get("max_abs_cte_m"),
                "lap2_max_cte_m": lap2_m.get("max_abs_cte_m"),
                "lap1_mean_cte_m": lap1_m.get("mean_abs_cte_m"),
                "lap2_mean_cte_m": lap2_m.get("mean_abs_cte_m"),
                "lap1_max_lat_accel": lap1_m.get("max_lat_accel_mps2"),
                "lap2_max_lat_accel": lap2_m.get("max_lat_accel_mps2"),
                "min_wall_precise_m": metrics.get("min_wall_precise_m"),
            })
            print("    lap1={:.2f}s  lap2={:.2f}s  delta={:.2f}s  status={}".format(
                lap1, lap2, delta, status
            ))

    # ── Write CSV ──
    df_out = pd.DataFrame(rows)
    csv_cols = [
        "line", "scale", "fric_safety", "status",
        "lap1_time_s", "lap2_flying_s", "delta_s",
        "lap1_max_cte_m", "lap2_max_cte_m",
        "lap1_mean_cte_m", "lap2_mean_cte_m",
        "lap1_max_lat_accel", "lap2_max_lat_accel",
        "min_wall_precise_m",
    ]
    # Reorder, keeping only columns that exist
    out_cols = [c for c in csv_cols if c in df_out.columns]
    df_out = df_out[out_cols]

    out_csv = Path(args.out_csv)
    if not out_csv.is_absolute():
        out_csv = project_root / out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(str(out_csv), index=False)
    print("\nSaved CSV: {}".format(out_csv))

    # ── Figure: grouped bar chart ──
    out_fig = Path(args.out_fig)
    if not out_fig.is_absolute():
        out_fig = project_root / out_fig
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    _make_figure(df_out, out_fig)
    print("Saved figure: {}".format(out_fig))

    # ── Print summary table ──
    print("\n" + "=" * 80)
    print("FLYING LAP TABLE")
    print("=" * 80)
    header = "{:<10s} {:>5s} {:>5s} {:>8s} {:>8s} {:>8s} {:>6s}".format(
        "Line", "Scale", "Fric", "Lap1", "Lap2(F)", "Delta", "Status"
    )
    print(header)
    print("-" * len(header))
    for _, row in df_out.iterrows():
        t1 = "{:.2f}".format(row["lap1_time_s"]) if pd.notna(row.get("lap1_time_s")) else "—"
        t2 = "{:.2f}".format(row["lap2_flying_s"]) if pd.notna(row.get("lap2_flying_s")) else "—"
        dt = "{:.2f}".format(row["delta_s"]) if pd.notna(row.get("delta_s")) else "—"
        print("{:<10s} {:>5.1f} {:>5.2f} {:>8s} {:>8s} {:>8s} {:>6s}".format(
            str(row["line"]), float(row["scale"]), float(row["fric_safety"]),
            t1, t2, dt, str(row["status"]),
        ))
    print("=" * 80)


# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------
def _make_figure(df, out_path):
    # type: (pd.DataFrame, Path) -> None
    """Grouped bar chart: standing-start lap vs flying lap, grouped by line, faceted by scale."""
    fig, ax = plt.subplots(figsize=(13, 5.5))

    line_names = list(df["line"].unique())
    scales = sorted(df["scale"].unique())
    n_lines = len(line_names)
    n_scales = len(scales)

    # Group width and bar width
    group_width = 0.75
    bar_width = group_width / (2 * n_scales) if n_scales > 0 else 0.15

    colors_lap1 = plt.cm.Set2(np.linspace(0.0, 0.5, n_scales))
    colors_lap2 = plt.cm.Set2(np.linspace(0.5, 1.0, n_scales))

    x_base = np.arange(n_lines, dtype=float)
    legend_entries = {}  # type: Dict[str, Any]

    for si, scale in enumerate(scales):
        for li, line_name in enumerate(line_names):
            mask = (df["line"] == line_name) & (df["scale"] == scale)
            subset = df.loc[mask]
            if len(subset) == 0:
                continue
            row = subset.iloc[0]

            # Position: each scale gets two bars (lap1, lap2)
            offset = (si - (n_scales - 1) / 2.0) * (2 * bar_width + 0.02)
            x1 = x_base[li] + offset - bar_width / 2
            x2 = x_base[li] + offset + bar_width / 2

            t1 = row.get("lap1_time_s")
            t2 = row.get("lap2_flying_s")

            if pd.notna(t1):
                b1 = ax.bar(x1, t1, bar_width, color=colors_lap1[si],
                            edgecolor="white", linewidth=0.5)
                label1 = "s={} lap1".format(scale)
                if label1 not in legend_entries:
                    legend_entries[label1] = b1
            if pd.notna(t2):
                b2 = ax.bar(x2, t2, bar_width, color=colors_lap2[si],
                            edgecolor="white", linewidth=0.5)
                label2 = "s={} lap2 (fly)".format(scale)
                if label2 not in legend_entries:
                    legend_entries[label2] = b2

            # Annotate delta
            if pd.notna(t1) and pd.notna(t2):
                delta = t1 - t2
                top = max(t1, t2)
                ax.text(
                    x_base[li] + offset, top + 0.6,
                    "{:+.1f}s".format(-delta) if delta > 0 else "{:+.1f}s".format(-delta),
                    ha="center", va="bottom", fontsize=7, fontweight="bold",
                    color="#333333",
                )

            # Mark CRASH / FAIL
            if str(row.get("status", "")).upper() in ("CRASH", "FAIL"):
                ax.text(
                    x_base[li] + offset, 1.0,
                    str(row["status"]),
                    ha="center", va="bottom", fontsize=7,
                    color="red", fontweight="bold",
                )

    ax.set_xticks(x_base)
    ax.set_xticklabels(line_names, fontsize=10)
    ax.set_xlabel("Raceline", fontsize=11)
    ax.set_ylabel("Lap Time [s]", fontsize=11)
    ax.set_title("Standing-Start Lap vs Flying Lap", fontsize=13)
    ax.grid(True, axis="y", alpha=0.3)

    if legend_entries:
        ax.legend(
            legend_entries.values(),
            legend_entries.keys(),
            loc="upper right",
            fontsize=8,
            ncol=2,
            framealpha=0.9,
        )

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

