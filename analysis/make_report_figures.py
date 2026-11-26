"""
Generate report figures and summary metrics CSV from simulation run logs.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import savgol_filter
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_VALIDATION_DIR = str(_ROOT / "validation")
if _VALIDATION_DIR not in sys.path:
    sys.path.insert(0, _VALIDATION_DIR)

from regress_planner import WallDistanceField


def parse_run_arg(spec):
    # type: (str) -> Tuple[str, Path]
    if "=" not in spec:
        raise ValueError("Expected NAME=LOGPATH, got: {}".format(spec))
    name, path_str = spec.split("=", 1)
    return name.strip(), Path(path_str.strip())


def split_run_name(name):
    # type: (str) -> Tuple[str, str]
    if "_" in name:
        line, scale = name.rsplit("_", 1)
        return line, scale
    return name, ""


def compute_arc_length(x, y):
    # type: (np.ndarray, np.ndarray) -> np.ndarray
    if len(x) <= 1:
        return np.zeros(len(x), dtype=np.float64)
    ds = np.hypot(np.diff(x), np.diff(y))
    return np.concatenate([np.array([0.0]), np.cumsum(ds)])


def compute_max_lat_accel(df):
    # type: (pd.DataFrame) -> float
    """Same Savitzky-Golay + gradient curvature acceleration method as batch_metrics.py."""
    t = df["sim_t"].values
    dt = float(np.median(np.diff(t)))
    x = savgol_filter(df["x"].values, 15, 3)
    y = savgol_filter(df["y"].values, 15, 3)
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    alat = np.abs(vx * ay - vy * ax) / (np.hypot(vx, vy) + 1e-6)
    return float(np.max(alat))


def compute_steering_metrics(df):
    # type: (pd.DataFrame) -> Tuple[int, float]
    t = df["sim_t"].values
    dt = float(np.median(np.diff(t)))
    dl = df["delta"].values
    sg = np.sign(dl[np.abs(dl) > 0.02])
    sign_changes = int((np.diff(sg) != 0).sum()) if len(sg) > 1 else 0
    mean_rate = float(np.mean(np.abs(np.diff(dl))) / dt) if len(dl) > 1 and dt > 0 else 0.0
    return sign_changes, mean_rate


def load_runs(run_specs, wdf):
    # type: (List[str], WallDistanceField) -> Tuple[Dict[str, Dict], pd.DataFrame]
    runs = {}
    rows = []
    for spec in run_specs:
        name, path = parse_run_arg(spec)
        df = pd.read_csv(str(path))
        line, scale = split_run_name(name)
        s = compute_arc_length(df["x"].values, df["y"].values)
        wall_d = wdf.refine(df["x"].values, df["y"].values)
        wall_coarse = wdf.query(df["x"].values, df["y"].values)
        wall_d_min = wdf.refine(
            df["x"].values, df["y"].values, thresh=float(np.min(wall_coarse)) + 0.15
        )
        acte = np.abs(df["cte_signed"].values)
        lap_time = float(df["sim_t"].iloc[-1])
        max_lat = compute_max_lat_accel(df)
        sign_changes, mean_rate = compute_steering_metrics(df)
        min_wall = float(np.min(wall_d_min))

        runs[name] = {
            "name": name,
            "line": line,
            "scale": scale,
            "df": df,
            "s": s,
            "wall_d": wall_d,
            "lap_time_s": lap_time,
            "steer_sign_changes": sign_changes,
            "mean_abs_steer_rate_radps": mean_rate,
        }
        rows.append({
            "name": name,
            "scale": scale,
            "line": line,
            "lap_time_s": round(lap_time, 3),
            "max_abs_cte_m": round(float(np.max(acte)), 4),
            "mean_abs_cte_m": round(float(np.mean(acte)), 4),
            "p95_abs_cte_m": round(float(np.percentile(acte, 95)), 4),
            "min_wall_precise_m": round(min_wall, 4),
            "max_lat_accel_mps2": round(max_lat, 3),
            "steer_sign_changes": sign_changes,
            "mean_abs_steer_rate_radps": round(mean_rate, 4),
        })
    return runs, pd.DataFrame(rows)


def make_fig_track_lines(raceline_path, centerline_path, corners_path, map_dir, out_path):
    # type: (Path, Path, Path, Path, Path) -> None
    df_race = pd.read_csv(str(raceline_path))
    df_cent = pd.read_csv(str(centerline_path))
    df_corn = pd.read_csv(str(corners_path))

    with open(str(map_dir / "Spa_map.yaml"), "r") as f:
        meta = yaml.safe_load(f)
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    img = np.array(Image.open(str(map_dir / "Spa_map.png")).convert("L"))
    H, W = img.shape

    xr, yr, vr = df_race["x_opt"].values, df_race["y_opt"].values, df_race["v_target"].values
    xc, yc = df_cent["x_opt"].values, df_cent["y_opt"].values

    xmin = min(float(xr.min()), float(xc.min())) - 5.0
    xmax = max(float(xr.max()), float(xc.max())) + 5.0
    ymin = min(float(yr.min()), float(yc.min())) - 5.0
    ymax = max(float(yr.max()), float(yc.max())) + 5.0

    c0 = max(0, int(np.floor((xmin - ox) / res)))
    c1 = min(W, int(np.ceil((xmax - ox) / res)))
    r0 = max(0, int(np.floor(H - (ymax - oy) / res)))
    r1 = min(H, int(np.ceil(H - (ymin - oy) / res)))

    crop = img[r0:r1, c0:c1]
    extent = [
        ox + c0 * res,
        ox + c1 * res,
        oy + (H - r1) * res,
        oy + (H - r0) * res,
    ]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(crop, cmap="gray", origin="upper", extent=extent, alpha=0.85, zorder=1)

    xc_closed = np.append(xc, xc[0])
    yc_closed = np.append(yc, yc[0])
    ax.plot(xc_closed, yc_closed, color="#4d4d4d", linewidth=1.2, linestyle="-",
            label="Centreline", zorder=3)

    pts = np.column_stack([xr, yr])
    pts_closed = np.vstack([pts, pts[0]])
    segs = np.stack([pts_closed[:-1], pts_closed[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", linewidths=3.0, zorder=4)
    lc.set_array(vr)
    lc.set_clim(float(vr.min()), float(vr.max()))
    ax.add_collection(lc)
    cbar = fig.colorbar(lc, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Target Speed v_target [m/s]", fontsize=10)
    ax.plot([], [], color=plt.cm.viridis(0.75), linewidth=3.0, label="Optimal Raceline")

    ax.plot(xr[0], yr[0], marker="*", color="red", markersize=12, zorder=6, label="Start (row 0)")

    corner_pts = []
    for _, row in df_corn.iterrows():
        idx = int(row["apex_row"]) % len(xr)
        corner_pts.append((str(row["corner_id"]), float(xr[idx]), float(yr[idx])))

    offsets = [[0.0, 0.0] for _ in corner_pts]
    has_leader = [False] * len(corner_pts)
    for i in range(len(corner_pts)):
        for j in range(i + 1, len(corner_pts)):
            dx = corner_pts[j][1] - corner_pts[i][1]
            dy = corner_pts[j][2] - corner_pts[i][2]
            dist = float(np.hypot(dx, dy))
            if dist < 6.0:
                if dist > 1e-6:
                    ux, uy = dx / dist, dy / dist
                else:
                    ux, uy = 1.0, 0.0
                offsets[i][0] -= 2.5 * ux
                offsets[i][1] -= 2.5 * uy
                offsets[j][0] += 2.5 * ux
                offsets[j][1] += 2.5 * uy
                has_leader[i] = True
                has_leader[j] = True

    for i, (cid, cx, cy) in enumerate(corner_pts):
        ax.plot(cx, cy, "o", color="white", markeredgecolor="black",
                markersize=4.5, zorder=5)
        if has_leader[i]:
            ax.annotate(
                cid,
                xy=(cx, cy),
                xytext=(cx + offsets[i][0], cy + offsets[i][1]),
                textcoords="data",
                fontsize=8,
                fontweight="bold",
                color="black",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color="black", lw=0.7),
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
                zorder=7,
            )
        else:
            ax.annotate(
                cid,
                xy=(cx, cy),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
                zorder=7,
            )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_title("Spa-Francorchamps: Optimal Raceline vs Centreline", fontsize=12)
    ax.set_xlabel("X [m]", fontsize=10)
    ax.set_ylabel("Y [m]", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.09), ncol=3, fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig_cte_vs_distance(runs, out_path):
    # type: (Dict[str, Dict], Path) -> None
    if "race_1.0" not in runs or "center_1.0" not in runs:
        print("Skipping fig_cte_vs_distance.png: requires both race_1.0 and center_1.0.")
        return

    r_run = runs["race_1.0"]
    c_run = runs["center_1.0"]
    r_cte = r_run["df"]["cte_signed"].values
    c_cte = c_run["df"]["cte_signed"].values
    ymax = max(float(np.max(np.abs(r_cte))), float(np.max(np.abs(c_cte)))) * 1.1
    ymax = max(ymax, 0.05)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=False, sharey=True)
    for ax, run, title, color in [
        (axes[0], r_run, "Optimal Raceline (scale 1.0)", "#1f77b4"),
        (axes[1], c_run, "Centreline Baseline (scale 1.0)", "#d62728"),
    ]:
        ax.plot(run["s"], run["df"]["cte_signed"].values, color=color, linewidth=1.1, label="Signed CTE")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_ylim(-ymax, ymax)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Signed CTE [m]", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9)

    axes[1].set_xlabel("Arc Length [m]", fontsize=10)
    fig.suptitle("Cross-Track Error Along Lap (Scale 1.0)", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def make_fig_speed_profile(runs, out_path):
    # type: (Dict[str, Dict], Path) -> None
    if "race_1.0" not in runs or "center_1.0" not in runs:
        print("Skipping fig_speed_profile.png: requires both race_1.0 and center_1.0.")
        return

    r_run = runs["race_1.0"]
    c_run = runs["center_1.0"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharey=True)
    for ax, run, title in [
        (axes[0], r_run, "Optimal Raceline (scale 1.0)"),
        (axes[1], c_run, "Centreline Baseline (scale 1.0)"),
    ]:
        df = run["df"]
        ax.plot(run["s"], df["v_target"].values, color="#ff7f0e", linestyle="--",
                linewidth=1.2, label="v_target [m/s]")
        ax.plot(run["s"], df["v"].values, color="#2ca02c", linewidth=1.2, label="v actual [m/s]")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Speed [m/s]", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)

    axes[1].set_xlabel("Arc Length [m]", fontsize=10)
    fig.suptitle("Speed Tracking Profile Along Lap (Scale 1.0)", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def _sorted_scales(runs):
    # type: (Dict[str, Dict]) -> List[str]
    scales = {r["scale"] for r in runs.values() if r["scale"]}
    def _key(s):
        try:
            return (0, float(s))
        except ValueError:
            return (1, 0.0)
    return sorted(scales, key=_key)


def make_fig_laptime_by_scale(runs, out_path):
    # type: (Dict[str, Dict], Path) -> None
    scales = _sorted_scales(runs)
    if not scales:
        print("Skipping fig_laptime_by_scale.png: no runs with scale suffix provided.")
        return

    race_vals = [runs["race_" + s]["lap_time_s"] if ("race_" + s) in runs else np.nan for s in scales]
    cent_vals = [runs["center_" + s]["lap_time_s"] if ("center_" + s) in runs else np.nan for s in scales]

    x = np.arange(len(scales))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars_r = ax.bar(x - width / 2, race_vals, width, label="Optimal Raceline", color="#1f77b4")
    bars_c = ax.bar(x + width / 2, cent_vals, width, label="Centreline Baseline", color="#7f7f7f")

    finite_vals = [v for v in race_vals + cent_vals if np.isfinite(v)]
    max_h = max(finite_vals) if finite_vals else 1.0

    for bar in list(bars_r) + list(bars_c):
        h = bar.get_height()
        if np.isfinite(h):
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012 * max_h,
                    "{:.2f} s".format(h), ha="center", va="bottom", fontsize=8.5)

    for i, (rt, ct) in enumerate(zip(race_vals, cent_vals)):
        if np.isfinite(rt) and np.isfinite(ct) and ct > 0:
            pct = (rt - ct) / ct * 100.0
            top = max(rt, ct) + 0.065 * max_h
            ax.text(x[i], top, "{:+.1f} %".format(pct),
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color="#222222")

    if finite_vals:
        ax.set_ylim(0, max_h * 1.18)

    ax.set_xticks(x)
    ax.set_xticklabels(["Scale {}".format(s) for s in scales], fontsize=10)
    ax.set_ylabel("Lap Time [s]", fontsize=10)
    ax.set_xlabel("Speed Scale", fontsize=10)
    ax.set_title("Lap Time by Speed Scale: Raceline vs Centreline", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def make_fig_wall_clearance(runs, out_path):
    # type: (Dict[str, Dict], Path) -> None
    if "race_1.0" not in runs or "center_1.0" not in runs:
        print("Skipping fig_wall_clearance.png: requires both race_1.0 and center_1.0.")
        return

    r_run = runs["race_1.0"]
    c_run = runs["center_1.0"]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(r_run["s"], r_run["wall_d"], color="#1f77b4", linewidth=1.2, label="Optimal Raceline (1.0)")
    ax.plot(c_run["s"], c_run["wall_d"], color="#7f7f7f", linewidth=1.1, alpha=0.85,
            label="Centreline Baseline (1.0)")
    ax.axhline(0.25, color="#d62728", linestyle="--", linewidth=1.2, label="Hard Threshold (0.25 m)")
    ax.axhline(0.33, color="#ff7f0e", linestyle=":", linewidth=1.3, label="Target Clearance (0.33 m)")

    ax.set_title("Precise Wall Clearance of Car Centre Along Lap (Scale 1.0)", fontsize=12)
    ax.set_xlabel("Arc Length [m]", fontsize=10)
    ax.set_ylabel("Wall Distance [m]", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=9, frameon=True)
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig_steering_activity(runs, out_path):
    # type: (Dict[str, Dict], Path) -> None
    scales = _sorted_scales(runs)
    if not scales:
        print("Skipping fig_steering_activity.png: no runs with scale suffix provided.")
        return

    r_sign = [runs["race_" + s]["steer_sign_changes"] if ("race_" + s) in runs else np.nan for s in scales]
    c_sign = [runs["center_" + s]["steer_sign_changes"] if ("center_" + s) in runs else np.nan for s in scales]
    r_rate = [runs["race_" + s]["mean_abs_steer_rate_radps"] if ("race_" + s) in runs else np.nan for s in scales]
    c_rate = [runs["center_" + s]["mean_abs_steer_rate_radps"] if ("center_" + s) in runs else np.nan for s in scales]

    x = np.arange(len(scales))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # Panel 1: Sign changes
    b1 = axes[0].bar(x - width / 2, r_sign, width, label="Optimal Raceline", color="#1f77b4")
    b2 = axes[0].bar(x + width / 2, c_sign, width, label="Centreline Baseline", color="#7f7f7f")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if np.isfinite(h):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, h,
                         "{:d}".format(int(round(h))), ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Scale {}".format(s) for s in scales], fontsize=9.5)
    axes[0].set_ylabel("Steering Sign Changes [count]", fontsize=10)
    axes[0].set_xlabel("Speed Scale", fontsize=10)
    axes[0].set_title("Steering Reversals (|delta| > 0.02 rad)", fontsize=11)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel 2: Mean |d delta / dt|
    b3 = axes[1].bar(x - width / 2, r_rate, width, label="Optimal Raceline", color="#1f77b4")
    b4 = axes[1].bar(x + width / 2, c_rate, width, label="Centreline Baseline", color="#7f7f7f")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        if np.isfinite(h):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, h,
                         "{:.3f}".format(h), ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Scale {}".format(s) for s in scales], fontsize=9.5)
    axes[1].set_ylabel("Mean |d delta / dt| [rad/s]", fontsize=10)
    axes[1].set_xlabel("Speed Scale", fontsize=10)
    axes[1].set_title("Mean Steering Rate", fontsize=11)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Steering Activity by Speed Scale", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Generate report figures and summary CSV from simulation logs."
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Run log in NAME=LOGPATH format (repeatable, e.g. race_1.0=results/run.csv)",
    )
    parser.add_argument(
        "--raceline",
        type=str,
        default="Src/Map/optimal_raceline.csv",
        help="Optimal raceline CSV (default: Src/Map/optimal_raceline.csv)",
    )
    parser.add_argument(
        "--centerline",
        type=str,
        default="Src/Map/centerline_raceline.csv",
        help="Centerline raceline CSV (default: Src/Map/centerline_raceline.csv)",
    )
    parser.add_argument(
        "--corners",
        type=str,
        default="Src/Map/corners.csv",
        help="Corners CSV (default: Src/Map/corners.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="docs/figures",
        help="Output directory for figures and figure_data.csv (default: docs/figures)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    map_dir = _ROOT / "Src" / "Map"
    if not map_dir.exists():
        map_dir = Path("Src/Map")

    wdf = WallDistanceField(map_dir)
    runs, df_summary = load_runs(args.run, wdf)

    csv_out = out_dir / "figure_data.csv"
    df_summary.to_csv(str(csv_out), index=False)
    print("Saved summary metrics to {}".format(csv_out))

    make_fig_track_lines(
        Path(args.raceline),
        Path(args.centerline),
        Path(args.corners),
        map_dir,
        out_dir / "fig_track_lines.png",
    )
    make_fig_cte_vs_distance(runs, out_dir / "fig_cte_vs_distance.png")
    make_fig_speed_profile(runs, out_dir / "fig_speed_profile.png")
    make_fig_laptime_by_scale(runs, out_dir / "fig_laptime_by_scale.png")
    make_fig_wall_clearance(runs, out_dir / "fig_wall_clearance.png")
    make_fig_steering_activity(runs, out_dir / "fig_steering_activity.png")


if __name__ == "__main__":
    main()

