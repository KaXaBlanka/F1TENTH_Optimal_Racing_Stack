"""
Live telemetry panel process for interactive Pure Pursuit runs (macOS / Python 3.9).
"""

import collections
import math
import multiprocessing
from pathlib import Path
from queue import Empty
import sys
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import yaml

_ROOT = Path(__file__).resolve().parent.parent


def _panel_worker(ref_csv, scale, queue, laps=1):
    # type: (str, float, Any, int) -> None
    import matplotlib
    for backend in ("MacOSX", "TkAgg"):
        try:
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as plt
            from matplotlib.collections import LineCollection
            break
        except Exception:
            continue
    else:
        return

    validation_dir = str(_ROOT / "validation")
    if validation_dir not in sys.path:
        sys.path.insert(0, validation_dir)
    from regress_planner import WallDistanceField

    df_ref = pd.read_csv(str(ref_csv))
    xr = df_ref["x_opt"].values
    yr = df_ref["y_opt"].values
    vr = df_ref["v_target"].values
    N = len(xr)
    vmax = max(float(np.max(vr)) * float(scale) * 1.1, 2.0)

    map_dir = _ROOT / "Src" / "Map"
    wdf = WallDistanceField(map_dir)
    with open(str(map_dir / "Spa_map.yaml"), "r") as f:
        meta = yaml.safe_load(f)
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    img = np.array(Image.open(str(map_dir / "Spa_map.png")).convert("L"))
    H, W = img.shape

    xmin = float(xr.min()) - 5.0
    xmax = float(xr.max()) + 5.0
    ymin = float(yr.min()) - 5.0
    ymax = float(yr.max()) + 5.0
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

    fig = plt.figure(figsize=(12, 6.8))
    try:
        fig.canvas.manager.set_window_title("F1TENTH live telemetry")
    except Exception:
        pass

    gs = fig.add_gridspec(
        2, 3, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1.25, 0.85]
    )
    fig.subplots_adjust(
        left=0.06, right=0.92, top=0.94, bottom=0.10, wspace=0.40, hspace=0.45
    )
    ax_text = fig.add_subplot(gs[0, 0:2])
    ax_map = fig.add_subplot(gs[0, 2])
    ax_v = fig.add_subplot(gs[1, 0])
    ax_cte = fig.add_subplot(gs[1, 1])
    ax_steer = fig.add_subplot(gs[1, 2])

    # (a) Text block
    ax_text.axis("off")
    status_artist = ax_text.text(
        0.0, 0.98, "RUNNING",
        va="top", ha="left", fontsize=16, fontweight="bold", color="green",
        family="monospace", clip_on=False, transform=ax_text.transAxes,
    )
    text_artist = ax_text.text(
        0.0, 0.84, "Waiting for telemetry...",
        va="top", ha="left", fontsize=12, family="monospace",
        linespacing=1.6, clip_on=False, transform=ax_text.transAxes,
    )

    # (b) Track map
    ax_map.imshow(crop, cmap="gray", origin="upper", extent=extent, alpha=0.85, zorder=1)
    ax_map.plot(np.append(xr, xr[0]), np.append(yr, yr[0]),
                color="#7f7f7f", lw=1.0, zorder=2, label="Raceline")
    trail_lc = LineCollection([], cmap="viridis", linewidths=2.5, zorder=4)
    trail_lc.set_clim(0.0, vmax)
    ax_map.add_collection(trail_lc)
    car_dot, = ax_map.plot([], [], "ro", markersize=7, zorder=5, label="Car")
    ax_map.set_xlim(xmin, xmax)
    ax_map.set_ylim(ymin, ymax)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_anchor("C")
    ax_map.tick_params(labelsize=8)
    cbar = fig.colorbar(trail_lc, ax=ax_map, fraction=0.05, pad=0.03, label="m/s")
    cbar.ax.tick_params(labelsize=8)

    # (c) Rolling 20 s plots
    line_vt, = ax_v.plot([], [], "--", color="#ff7f0e", lw=1.2, label="v_target")
    line_v, = ax_v.plot([], [], color="#2ca02c", lw=1.4, label="v")
    ax_v.set_title("Speed [m/s]", fontsize=11, pad=6)
    ax_v.set_xlabel("time [s]", fontsize=9)
    ax_v.set_ylim(0.0, vmax)
    ax_v.tick_params(labelsize=8)
    ax_v.grid(True, alpha=0.3)
    ax_v.legend(loc="lower left", fontsize=8, framealpha=0.8)

    line_cte, = ax_cte.plot([], [], color="#1f77b4", lw=1.3)
    ax_cte.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.5)
    ax_cte.set_title("Signed CTE [m]", fontsize=11, pad=6)
    ax_cte.set_xlabel("time [s]", fontsize=9)
    ax_cte.set_ylim(-0.35, 0.35)
    ax_cte.tick_params(labelsize=8)
    ax_cte.grid(True, alpha=0.3)

    line_delta, = ax_steer.plot([], [], color="#9467bd", lw=1.3)
    ax_steer.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.5)
    ax_steer.set_title("Steering [deg]", fontsize=11, pad=6)
    ax_steer.set_xlabel("time [s]", fontsize=9)
    ax_steer.set_ylim(-26.0, 26.0)
    ax_steer.tick_params(labelsize=8)
    ax_steer.grid(True, alpha=0.3)

    history = collections.deque()  # type: Deque[Dict[str, float]]
    state = {
        "status": "RUNNING",
        "summary": "",
        "lap": 1,
        "lap_start_t": 0.0,
        "lap1_time": None,
    }

    def _on_key(event):
        if event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", _on_key)

    def _on_timer():
        updated = False
        while True:
            try:
                msg = queue.get_nowait()
            except Empty:
                break
            except Exception:
                break
            updated = True
            if msg.get("__final__"):
                state["status"] = str(msg.get("status", "DONE"))
                state["summary"] = str(msg.get("summary", ""))
            else:
                msg_lap = int(msg.get("lap", 1))
                if msg_lap > state["lap"]:
                    if state["lap"] == 1 and history:
                        state["lap1_time"] = float(history[-1]["sim_t"]) - state["lap_start_t"]
                    state["lap_start_t"] = float(history[-1]["sim_t"]) if history else float(msg["sim_t"])
                    state["lap"] = msg_lap
                history.append(msg)

        if not updated or not history:
            return

        latest = history[-1]
        t_now = float(latest["sim_t"])
        while history and (t_now - float(history[0]["sim_t"])) > 20.0:
            history.popleft()

        ts = np.array([h["sim_t"] for h in history], dtype=float)
        xs = np.array([h["x"] for h in history], dtype=float)
        ys = np.array([h["y"] for h in history], dtype=float)
        vs = np.array([h["v"] for h in history], dtype=float)
        vts = np.array([h["v_target"] for h in history], dtype=float)
        ctes = np.array([h["cte"] for h in history], dtype=float)
        deltas_deg = np.degrees(np.array([h["delta"] for h in history], dtype=float))

        wall_d = float(wdf.query([latest["x"]], [latest["y"]])[0])
        prog_pct = 100.0 * float(latest["closest_idx"]) / max(1, N)

        status_color = {
            "RUNNING": "green",
            "LAP COMPLETED": "blue",
            "CRASH": "red",
        }.get(state["status"], "black")
        status_artist.set_text(state["status"])
        status_artist.set_color(status_color)

        lap_t_display = max(0.0, t_now - state["lap_start_t"]) if int(laps) > 1 else t_now
        lines = []
        if int(laps) > 1:
            lines.append("Lap      : {} / {}".format(state["lap"], int(laps)))
        lines.extend([
            "Lap time : {:.2f} s".format(lap_t_display),
            "Speed    : {:.2f} / {:.2f} m/s".format(float(latest["v"]), float(latest["v_target"])),
            "Scale    : {:.2f}".format(float(scale)),
            "Progress : {:.1f} % ({}/{})".format(prog_pct, int(latest["closest_idx"]), N),
            "CTE      : {:+.3f} m".format(float(latest["cte"])),
            "Steering : {:+.1f} deg".format(math.degrees(float(latest["delta"]))),
            "Wall dist: {:.2f} m (approx.)".format(wall_d),
        ])
        if int(laps) > 1 and state["lap1_time"] is not None:
            lines.append("Lap 1    : {:.2f} s (standing start)".format(state["lap1_time"]))
        if state["summary"]:
            for part in state["summary"].split(",", 1):
                lines.append(part.strip()[:34])
        text_artist.set_text("\n".join(lines))

        # 15 s speed-colored trail
        mask15 = (t_now - ts) <= 15.0
        tx, ty, tv = xs[mask15], ys[mask15], vs[mask15]
        if len(tx) >= 2:
            pts = np.column_stack([tx, ty])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            trail_lc.set_segments(segs)
            trail_lc.set_array(tv[:-1])
        car_dot.set_data([latest["x"]], [latest["y"]])

        # Rolling 20 s plots
        t_lo = max(0.0, t_now - 20.0)
        t_hi = max(20.0, t_now)
        line_v.set_data(ts, vs)
        line_vt.set_data(ts, vts)
        ax_v.set_xlim(t_lo, t_hi)

        line_cte.set_data(ts, ctes)
        ax_cte.set_xlim(t_lo, t_hi)
        cte_max = max(0.35, float(np.max(np.abs(ctes))) * 1.15)
        ax_cte.set_ylim(-cte_max, cte_max)

        line_delta.set_data(ts, deltas_deg)
        ax_steer.set_xlim(t_lo, t_hi)

        try:
            fig.canvas.draw_idle()
        except Exception:
            pass

    timer = fig.canvas.new_timer(interval=100)
    timer.add_callback(_on_timer)
    timer.start()
    plt.show()


def start_panel(ref_csv, scale, laps=1):
    # type: (str, float, int) -> Tuple[Any, Any]
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue(maxsize=256)
    proc = ctx.Process(
        target=_panel_worker,
        args=(str(ref_csv), float(scale), queue, int(laps)),
        daemon=False,
    )
    proc.start()
    return proc, queue


def stop_panel(process, queue, final_status, summary_text):
    # type: (Any, Any, str, str) -> None
    if queue is None:
        return
    msg = {
        "__final__": True,
        "status": str(final_status),
        "summary": str(summary_text),
    }
    try:
        queue.put_nowait(msg)
    except Exception:
        try:
            queue.get_nowait()
        except Exception:
            pass
        try:
            queue.put_nowait(msg)
        except Exception:
            pass

