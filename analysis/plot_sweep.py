"""
Plot speed-limit sweep tradeoff figure (lap time vs max |CTE| and max lateral acceleration).
"""

import argparse
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def _marker_for_fric(fric):
    # type: (float) -> str
    if abs(fric - 0.9) < 1e-4:
        return "o"
    if abs(fric - 0.95) < 1e-4:
        return "^"
    return "s"


def main():
    # type: () -> None
    parser = argparse.ArgumentParser(
        description="Plot speed-limit sweep tradeoff figure from sweep CSVs."
    )
    parser.add_argument(
        "--csv",
        action="append",
        default=None,
        help="Input sweep CSV (repeatable; default: docs/sweep_speed_coarse.csv and docs/sweep_speed_fine.csv)",
    )
    parser.add_argument(
        "--nominal-time",
        type=float,
        default=93.92,
        help="Nominal lap time reference [s] (default: 93.92)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="docs/figures/fig_speed_tradeoff.png",
        help="Output figure path (default: docs/figures/fig_speed_tradeoff.png)",
    )
    args = parser.parse_args()

    csv_paths = args.csv if args.csv else [
        "docs/sweep_speed_coarse.csv",
        "docs/sweep_speed_fine.csv",
    ]  # type: List[str]

    frames = []
    for p in csv_paths:
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["tag"], keep="first").reset_index(drop=True)

    df_pass = df[df["status"] == "PASS"].sort_values("sim_time_s", ascending=True)
    print("=== PASS Variants (sorted by sim_time_s) ===")
    cols = [
        "tag", "v_max", "a_accel", "a_brake", "fric_safety",
        "sim_time_s", "max_abs_cte_m", "max_lat_accel_mps2", "min_wall_precise_m",
    ]
    show_cols = [c for c in cols if c in df_pass.columns]
    if len(df_pass) > 0:
        print(df_pass[show_cols].to_string(index=False))
    else:
        print("(no PASS variants)")

    df_plot = df[np.isfinite(df["sim_time_s"])].copy()
    vmin = float(df_plot["v_max"].min()) if len(df_plot) > 0 else 8.0
    vmax = float(df_plot["v_max"].max()) if len(df_plot) > 0 else 10.0
    if vmin == vmax:
        vmax = vmin + 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), sharey=True, constrained_layout=False)
    ax_l, ax_r = axes

    for _, row in df_plot.iterrows():
        color = cmap(norm(float(row["v_max"])))
        marker = _marker_for_fric(float(row["fric_safety"]))
        is_fail = str(row["status"]) == "FAIL"
        fc = "none" if is_fail else color
        ec = color if is_fail else "black"
        lw = 1.4 if is_fail else 0.7

        ax_l.scatter(
            row["max_abs_cte_m"], row["sim_time_s"],
            marker=marker, s=75, facecolors=fc, edgecolors=ec, linewidths=lw, zorder=4,
        )
        ax_r.scatter(
            row["max_lat_accel_mps2"], row["sim_time_s"],
            marker=marker, s=75, facecolors=fc, edgecolors=ec, linewidths=lw, zorder=4,
        )

        if str(row["status"]) == "PASS" and float(row["sim_time_s"]) < args.nominal_time - 0.5:
            ax_l.annotate(
                str(row["tag"]),
                xy=(float(row["max_abs_cte_m"]), float(row["sim_time_s"])),
                xytext=(10, 8),
                textcoords="offset points",
                fontsize=7,
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="grey", lw=0.5),
                zorder=5,
            )

    ax_l.axvline(0.15, color="#d62728", linestyle="--", linewidth=1.3)
    ax_l.annotate(
        "CTE limit",
        xy=(0.15, 0.96),
        xycoords=ax_l.get_xaxis_transform(),
        xytext=(-4, 0),
        textcoords="offset points",
        rotation=90,
        va="top",
        ha="right",
        fontsize=8,
        color="#d62728",
    )
    ax_l.axhline(args.nominal_time, color="#2ca02c", linestyle=":", linewidth=1.4)
    ax_l.set_xlabel("Max |CTE| [m]", fontsize=10)
    ax_l.set_ylabel("Lap time [s]", fontsize=10)
    ax_l.set_title("Lap Time vs Max Cross-Track Error", fontsize=11)
    ax_l.grid(True, alpha=0.3)

    ax_r.axvline(10.3, color="#d62728", linestyle="--", linewidth=1.3)
    ax_r.annotate(
        "friction limit (mu g = 10.3)",
        xy=(10.3, 0.96),
        xycoords=ax_r.get_xaxis_transform(),
        xytext=(-4, 0),
        textcoords="offset points",
        rotation=90,
        va="top",
        ha="right",
        fontsize=8,
        color="#d62728",
    )
    ax_r.axhline(args.nominal_time, color="#2ca02c", linestyle=":", linewidth=1.4)
    ax_r.set_xlabel("Max lateral acceleration [m/s²]", fontsize=10)
    ax_r.set_title("Lap Time vs Max Lateral Acceleration", fontsize=11)
    ax_r.grid(True, alpha=0.3)

    fig.subplots_adjust(left=0.06, right=0.90, top=0.88, bottom=0.20, wspace=0.22)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.92, 0.28, 0.012, 0.55])
    fig.colorbar(sm, cax=cax, label="V_MAX [m/s]")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="fric_safety = 0.9",
               markerfacecolor="#666666", markeredgecolor="black", markersize=8),
        Line2D([0], [0], marker="^", color="w", label="fric_safety = 0.95",
               markerfacecolor="#666666", markeredgecolor="black", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="PASS / WARN (filled)",
               markerfacecolor="#444444", markeredgecolor="black", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="FAIL (hollow)",
               markerfacecolor="none", markeredgecolor="#444444", markeredgewidth=1.4, markersize=8),
        Line2D([0], [0], color="#2ca02c", linestyle=":", lw=1.4, label="planner-v2 nominal"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.48, 0.02),
        ncol=5,
        fontsize=8.5,
        frameon=True,
    )

    fig.suptitle(
        "Speed-limit sweep (scale 1.0): lap time vs tracking error and lateral acceleration",
        fontsize=12.5,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    print("\nSaved figure to {}".format(out_path))


if __name__ == "__main__":
    main()

