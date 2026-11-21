#!/usr/bin/env python3
"""
Track-Agnostic Corner Detection for F1TENTH Racelines.

Detects corners using Gaussian-smoothed signed curvature and hysteresis
filtering around a closed loop.

Python 3.9 compatible (no match statements, no X | Y type hints).
Deps: numpy, pandas, scipy, matplotlib (plot only), stdlib.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def detect_corners(
    x,  # type: np.ndarray
    y,  # type: np.ndarray
    v=None,  # type: Optional[np.ndarray]
    sigma_m=0.5,  # type: float
    k_in=0.06,  # type: float
    k_out=0.03,  # type: float
    min_peak=0.12,  # type: float
    min_len_m=1.5,  # type: float
    merge_gap_m=6.0,  # type: float
):
    # type: (...) -> Tuple[pd.DataFrame, Dict[str, Any]]
    """
    Detect corners along a closed raceline loop.

    Parameters:
        x, y: Array-like coordinates of closed raceline loop (uniform spacing).
        v: Optional array-like target velocities at each waypoint.
        sigma_m: Gaussian smoothing filter sigma in meters.
        k_in: Curvature threshold to enter corner run.
        k_out: Curvature threshold to exit corner run.
        min_peak: Minimum peak curvature to keep a corner.
        min_len_m: Minimum corner length in meters.
        merge_gap_m: Maximum gap in meters to merge neighbouring same-sign corners.

    Returns:
        corners_df: pd.DataFrame of detected corners (C1.. ordered by apex row).
        info_dict: Dictionary containing metadata, parameters, and curvature arrays.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    v_arr = np.asarray(v, dtype=float) if v is not None else None
    N = len(x_arr)
    if N < 3:
        raise ValueError("Raceline must contain at least 3 points.")

    # 1) Arc length s from point distances on the closed loop, L = total length
    dx = np.roll(x_arr, -1) - x_arr
    dy = np.roll(y_arr, -1) - y_arr
    ds = np.hypot(dx, dy)
    L = float(np.sum(ds))
    mean_ds = L / N
    s = np.zeros(N, dtype=float)
    s[1:] = np.cumsum(ds[:-1])

    # 2) Smooth x,y with gaussian_filter1d(mode='wrap', sigma = sigma_m / mean spacing).
    # Signed curvature k = (x'y'' - y'x'') / (x'^2+y'^2)^1.5 from central differences with np.roll
    # (per-index derivatives, no extra scaling). Positive = left turn.
    sigma = sigma_m / mean_ds
    xs = gaussian_filter1d(x_arr, sigma=sigma, mode="wrap")
    ys = gaussian_filter1d(y_arr, sigma=sigma, mode="wrap")

    xp = (np.roll(xs, -1) - np.roll(xs, 1)) / 2.0
    yp = (np.roll(ys, -1) - np.roll(ys, 1)) / 2.0
    xpp = np.roll(xs, -1) - 2.0 * xs + np.roll(xs, 1)
    ypp = np.roll(ys, -1) - 2.0 * ys + np.roll(ys, 1)

    denom = (xp**2 + yp**2) ** 1.5
    k = (xp * ypp - yp * xpp) / np.maximum(denom, 1e-12)

    # 3) Hysteresis on |k| around the loop:
    # Start scanning at the index of minimum |k|; run starts when |k| > k_in and ends when |k| <= k_out.
    abs_k = np.abs(k)
    start_idx = int(np.argmin(abs_k))

    runs = []  # type: List[List[int]]
    in_run = False
    curr_run = []  # type: List[int]

    for step in range(N):
        idx = (start_idx + step) % N
        if not in_run:
            if abs_k[idx] > k_in:
                in_run = True
                curr_run = [idx]
        else:
            if abs_k[idx] <= k_out:
                in_run = False
                runs.append(curr_run)
                curr_run = []
            else:
                curr_run.append(idx)
    if in_run and curr_run:
        runs.append(curr_run)

    # Helper: forward arc distance from idx1 to idx2 along closed loop
    def arc_dist(idx1, idx2):
        # type: (int, int) -> float
        if idx2 >= idx1:
            return float(s[idx2] - s[idx1])
        return float((L - s[idx1]) + s[idx2])

    def run_sign(r):
        # type: (List[int]) -> float
        peak_idx = r[int(np.argmax(np.abs(k[r])))]
        return float(np.sign(k[peak_idx]))

    # 4) Split every run where sign(k) changes
    split_runs = []  # type: List[List[int]]
    for r in runs:
        sub = [r[0]]
        for idx in r[1:]:
            prev_idx = sub[-1]
            if np.sign(k[idx]) != np.sign(k[prev_idx]):
                split_runs.append(sub)
                sub = [idx]
            else:
                sub.append(idx)
        if sub:
            split_runs.append(sub)

    # Merge neighbouring runs of the same sign whose gap in s is < merge_gap_m
    merged = list(split_runs)
    while True:
        did_merge = False
        new_merged = []
        i = 0
        while i < len(merged):
            curr = merged[i]
            if len(merged) > 1:
                nxt = merged[(i + 1) % len(merged)]
                gap = arc_dist(curr[-1], nxt[0])
                if run_sign(curr) == run_sign(nxt) and gap < merge_gap_m:
                    step_count = (nxt[0] - curr[-1]) % N
                    fill = [(curr[-1] + st) % N for st in range(1, step_count)]
                    merged_run = curr + fill + nxt
                    new_merged.append(merged_run)
                    did_merge = True
                    i += 2
                    if i == len(merged) + 1:
                        # Wrapped merge with head element
                        new_merged[0] = merged_run
                        new_merged.pop()
                    continue
            new_merged.append(curr)
            i += 1
        merged = new_merged
        if not did_merge:
            break

    # Drop runs with peak |k| < min_peak or length < min_len_m
    filtered = []  # type: List[List[int]]
    for r in merged:
        peak_k = float(np.max(np.abs(k[r])))
        rlen = float(arc_dist(r[0], r[-1]))
        if peak_k >= min_peak and rlen >= min_len_m:
            filtered.append(r)

    # 5) Per corner data extraction
    corner_candidates = []
    for r in filtered:
        peak_local = int(np.argmax(np.abs(k[r])))
        apex_idx = int(r[peak_local])
        sgn = np.sign(k[apex_idx])
        direction = "L" if sgn > 0 else "R"
        entry_idx = int(r[0])
        exit_idx = int(r[-1])
        entry_s = float(s[entry_idx])
        apex_s = float(s[apex_idx])
        exit_s = float(s[exit_idx])
        length_m = float(arc_dist(entry_idx, exit_idx))
        kappa_max = float(np.max(np.abs(k[r])))
        r_min_m = float(1.0 / kappa_max) if kappa_max > 1e-12 else float("inf")

        if kappa_max >= 0.6:
            c_type = "hairpin"
        elif kappa_max >= 0.25:
            c_type = "medium"
        else:
            c_type = "fast"

        wraps_start = bool(entry_idx > exit_idx or (0 in r and entry_idx != 0 and exit_idx != 0))

        v_min = float(np.min(v_arr[r])) if v_arr is not None else None

        corner_candidates.append({
            "direction": direction,
            "entry_row": entry_idx,
            "apex_row": apex_idx,
            "exit_row": exit_idx,
            "entry_s_m": round(entry_s, 3),
            "apex_s_m": round(apex_s, 3),
            "exit_s_m": round(exit_s, 3),
            "length_m": round(length_m, 3),
            "kappa_max": round(kappa_max, 4),
            "r_min_m": round(r_min_m, 3),
            "v_min_target": round(v_min, 3) if v_arr is not None else None,
            "type": c_type,
            "wraps_start": wraps_start,
            "indices": r,
        })

    # Order by apex row ascending
    corner_candidates.sort(key=lambda c: c["apex_row"])

    # Assign IDs C1, C2, ...
    rows = []
    for i, c in enumerate(corner_candidates, start=1):
        c["corner_id"] = f"C{i}"
        row_dict = {
            "corner_id": c["corner_id"],
            "direction": c["direction"],
            "entry_row": c["entry_row"],
            "apex_row": c["apex_row"],
            "exit_row": c["exit_row"],
            "entry_s_m": c["entry_s_m"],
            "apex_s_m": c["apex_s_m"],
            "exit_s_m": c["exit_s_m"],
            "length_m": c["length_m"],
            "kappa_max": c["kappa_max"],
            "r_min_m": c["r_min_m"],
        }
        if v_arr is not None:
            row_dict["v_min_target"] = c["v_min_target"]
        row_dict["type"] = c["type"]
        row_dict["wraps_start"] = c["wraps_start"]
        rows.append(row_dict)

    corners_df = pd.DataFrame(rows)

    # First corner after spawn (spawn is at row 0)
    candidates_after_spawn = [c for c in corner_candidates if c["entry_row"] > 0]
    if candidates_after_spawn:
        candidates_after_spawn.sort(key=lambda c: s[c["entry_row"]])
        first_after = candidates_after_spawn[0]
        first_corner_dict = {
            "corner_id": first_after["corner_id"],
            "entry_row": int(first_after["entry_row"]),
            "distance_from_spawn_m": round(float(s[first_after["entry_row"]]), 3),
        }
    else:
        first_corner_dict = None

    # Longest straight: longest run with |k| < k_out
    is_straight = abs_k < k_out
    longest_straight_dict = {"start_row": 0, "end_row": 0, "length_m": 0.0}
    if np.any(is_straight):
        if np.all(is_straight):
            longest_straight_dict = {"start_row": 0, "end_row": N - 1, "length_m": round(L, 3)}
        else:
            start_search = int(np.where(~is_straight)[0][0])
            straight_runs = []
            curr_st = []
            for step in range(N):
                idx = (start_search + step) % N
                if is_straight[idx]:
                    curr_st.append(idx)
                else:
                    if curr_st:
                        straight_runs.append(curr_st)
                        curr_st = []
            if curr_st:
                straight_runs.append(curr_st)

            best_len = -1.0
            best_st = None
            for st in straight_runs:
                st_len = arc_dist(st[0], st[-1])
                if st_len > best_len:
                    best_len = st_len
                    best_st = st
            if best_st is not None:
                longest_straight_dict = {
                    "start_row": int(best_st[0]),
                    "end_row": int(best_st[-1]),
                    "length_m": round(float(best_len), 3),
                }

    spawn_heading = float(np.arctan2(y_arr[1] - y_arr[0], x_arr[1] - x_arr[0]))

    info_dict = {
        "n_points": int(N),
        "lap_length_m": round(L, 3),
        "mean_spacing_m": round(mean_ds, 3),
        "params": {
            "sigma_m": float(sigma_m),
            "k_in": float(k_in),
            "k_out": float(k_out),
            "min_peak": float(min_peak),
            "min_len_m": float(min_len_m),
            "merge_gap_m": float(merge_gap_m),
        },
        "spawn": {
            "row": 0,
            "x": float(x_arr[0]),
            "y": float(y_arr[0]),
            "heading_rad": round(spawn_heading, 6),
        },
        "n_corners": int(len(corners_df)),
        "first_corner_after_spawn": first_corner_dict,
        "longest_straight": longest_straight_dict,
        "k": k,
        "s": s,
        "max_recomputed_k": float(np.max(abs_k)),
        "corner_candidates": corner_candidates,
    }

    return corners_df, info_dict


def plot_corners(x, y, corners_df, corner_candidates, plot_path):
    # type: (np.ndarray, np.ndarray, pd.DataFrame, List[Dict[str, Any]], str) -> None
    """Generate and save PNG visualising detected corners on raceline path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 10))

    # Base track raceline
    x_closed = np.append(x, x[0])
    y_closed = np.append(y, y[0])
    ax.plot(x_closed, y_closed, color="#d3d3d3", linewidth=2.5, zorder=1, label="Raceline Center")

    # Distinct colors for corners
    cmap = plt.cm.get_cmap("tab20", len(corner_candidates) + 1)

    for i, c in enumerate(corner_candidates):
        c_id = c["corner_id"]
        idxs = c["indices"]
        color = cmap(i)

        # Plot segment
        if c["wraps_start"]:
            # Plot in two pieces to avoid line cutting across the track
            break_idx = None
            for k in range(len(idxs) - 1):
                if idxs[k] > idxs[k + 1]:
                    break_idx = k + 1
                    break
            if break_idx is not None:
                part1 = idxs[:break_idx]
                part2 = idxs[break_idx:]
                ax.plot(x[part1], y[part1], color=color, linewidth=4.0, zorder=3)
                ax.plot(x[part2], y[part2], color=color, linewidth=4.0, zorder=3, label=f"{c_id} ({c['direction']})")
            else:
                ax.plot(x[idxs], y[idxs], color=color, linewidth=4.0, zorder=3, label=f"{c_id} ({c['direction']})")
        else:
            ax.plot(x[idxs], y[idxs], color=color, linewidth=4.0, zorder=3, label=f"{c_id} ({c['direction']})")

        # Apex point & label
        apex = c["apex_row"]
        ax.scatter(x[apex], y[apex], color=color, edgecolor="black", s=70, zorder=5)

        # Text label with slight offset
        ax.annotate(
            f"{c_id} ({c['direction']})",
            (x[apex], y[apex]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="gray"),
            zorder=6,
        )

    # Spawn marker
    ax.scatter(x[0], y[0], color="lime", edgecolor="black", s=110, marker="P", zorder=7, label="Spawn (Row 0)")

    ax.set_aspect("equal", "datalim")
    ax.set_title(f"Raceline Corner Detection — {len(corner_candidates)} Corners Detected", fontsize=14, fontweight="bold")
    ax.set_xlabel("X [m]", fontsize=11)
    ax.set_ylabel("Y [m]", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0, fontsize=8, ncol=1)

    os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"✓ Plot saved to: {plot_path}")


def main():
    # type: () -> None
    parser = argparse.ArgumentParser(
        description="Track-Agnostic Raceline Corner Detection"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="Src/Map/optimal_raceline.csv",
        help="Input raceline CSV path (default: Src/Map/optimal_raceline.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="Src/Map",
        help="Directory to write corners.csv and raceline_meta.json (default: Src/Map)",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default=None,
        help="Path to save visual corner analysis PNG",
    )
    parser.add_argument(
        "--sigma-m",
        "--sigma_m",
        type=float,
        default=0.5,
        dest="sigma_m",
        help="Gaussian filter sigma in meters (default: 0.5)",
    )
    parser.add_argument(
        "--k-in",
        "--k_in",
        type=float,
        default=0.06,
        dest="k_in",
        help="Curvature threshold to enter corner run (default: 0.06)",
    )
    parser.add_argument(
        "--k-out",
        "--k_out",
        type=float,
        default=0.03,
        dest="k_out",
        help="Curvature threshold to exit corner run (default: 0.03)",
    )
    parser.add_argument(
        "--min-peak",
        "--min_peak",
        type=float,
        default=0.12,
        dest="min_peak",
        help="Minimum peak curvature to keep corner run (default: 0.12)",
    )
    parser.add_argument(
        "--min-len-m",
        "--min_len_m",
        type=float,
        default=1.5,
        dest="min_len_m",
        help="Minimum corner length in meters (default: 1.5)",
    )
    parser.add_argument(
        "--merge-gap-m",
        "--merge_gap_m",
        type=float,
        default=6.0,
        dest="merge_gap_m",
        help="Max gap in meters to merge neighbouring same-sign corners (default: 6.0)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"ERROR: Input CSV not found: {args.csv}")
        sys.exit(1)

    df = pd.read_csv(args.csv)
    x_col = "x_opt" if "x_opt" in df.columns else "x"
    y_col = "y_opt" if "y_opt" in df.columns else "y"
    v_col = "v_target" if "v_target" in df.columns else ("v" if "v" in df.columns else None)

    if x_col not in df.columns or y_col not in df.columns:
        print(f"ERROR: Columns {x_col}, {y_col} not found in {args.csv}")
        sys.exit(1)

    x = df[x_col].values
    y = df[y_col].values
    v = df[v_col].values if v_col is not None else None

    corners_df, info_dict = detect_corners(
        x=x,
        y=y,
        v=v,
        sigma_m=args.sigma_m,
        k_in=args.k_in,
        k_out=args.k_out,
        min_peak=args.min_peak,
        min_len_m=args.min_len_m,
        merge_gap_m=args.merge_gap_m,
    )

    # Recomputed curvature diagnostics
    max_k = float(info_dict["max_recomputed_k"])
    print(f"Recomputed curvature: max |k| = {max_k:.4f}")
    if "kappa" in df.columns:
        mean_diff = float(np.mean(np.abs(np.abs(info_dict["k"]) - df["kappa"].values)))
        print(f"Mean absolute difference to CSV kappa = {mean_diff:.4f}")

    # Write corners.csv
    os.makedirs(args.out_dir, exist_ok=True)
    corners_path = os.path.join(args.out_dir, "corners.csv")
    corners_df.to_csv(corners_path, index=False)
    print(f"✓ Saved corners table to: {corners_path}")

    # Write raceline_meta.json
    meta_json_data = {
        "n_points": info_dict["n_points"],
        "lap_length_m": info_dict["lap_length_m"],
        "params": info_dict["params"],
        "spawn": info_dict["spawn"],
        "n_corners": info_dict["n_corners"],
        "first_corner_after_spawn": info_dict["first_corner_after_spawn"],
        "longest_straight": info_dict["longest_straight"],
    }
    meta_path = os.path.join(args.out_dir, "raceline_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta_json_data, f, indent=2)
    print(f"✓ Saved raceline metadata to: {meta_path}")

    # Optional plot
    if args.plot:
        plot_corners(x, y, corners_df, info_dict["corner_candidates"], args.plot)


if __name__ == "__main__":
    main()

