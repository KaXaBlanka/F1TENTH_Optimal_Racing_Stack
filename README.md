# F1TENTH Optimal Racing Stack

Optimal trajectory planning and Pure Pursuit path tracking for autonomous racing on the F1TENTH platform, evaluated in the F1TENTH Gym simulator on a **scaled-down Spa-Francorchamps track layout** (not real-world scale). The stack combines minimum-curvature quadratic programming (OSQP), friction-limited forward-backward velocity profiling, track-agnostic corner detection, and curvature-adaptive Pure Pursuit control.

## Project Structure

- `planning/` — Track preprocessing, raceline optimization, baseline generation, and corner detection:
  - `planning/fix_track_recenter.py` — Measures true left/right wall clearances on `Src/Map/Spa_map.png` along track normals, recenters the start/finish region in `Src/Map/spa_track_raw.csv`, and clamps widths to real map bounds to produce `Src/Map/spa_track.csv`.
  - `planning/raceline_opt.py` — Solves the periodic minimum-curvature QP (OSQP) with map-clearance constraints, computes spline curvature and friction-limited velocity profiles, rotates row 0 by `--start-offset-m` (default `25.35` m), and writes `Src/Map/optimal_raceline.csv` and `Src/Map/raceline_analysis.png`.
  - `planning/make_centerline.py` — Generates baseline trajectories using the same boundary smoothing, curvature, velocity profiling, and spawn-offset rules without QP optimization: either the smoothed reference line (`Src/Map/centerline_raceline.csv`) or the geometric corridor midline with `--midline` (`Src/Map/midline_raceline.csv`).
  - `planning/corner_detect.py` — Track-agnostic corner detector using Gaussian-smoothed signed curvature and hysteresis filtering around a closed loop (`--csv`, `--out-dir`, `--plot`), writing `corners.csv` and `raceline_meta.json`.
- `Src/` — Online controller and track assets:
  - `Src/pure_pursuit.py` — Adaptive Pure Pursuit controller in F1TENTH Gym with curvature-aware lookahead, friction-circle speed capping, command smoothing, optional spawn perturbations (`--spawn-offset`, `--spawn-yaw-deg`), and per-step CSV logging (`--log-all`).
  - `Src/Map/` — Occupancy map (`Spa_map.png`, `Spa_map.yaml`), track CSVs, generated racelines, and corner metadata.
- `validation/` — Automated planner and closed-loop regression checks:
  - `validation/regress_planner.py` — Evaluates planned-line metrics (sub-pixel `WallDistanceField.refine()` wall clearance and friction budget) and runs closed-loop headless Pure Pursuit laps across `--scales` (default `0.6 0.8 1.0`), exporting `results/regress_latest.json`.
- `analysis/` — Post-processing, plotting, and robustness experiments:
  - `analysis/batch_metrics.py` — Aggregates all `results/run_*.csv` logs into `results/metrics_summary.csv` (lap time, CTE percentiles, wall clearance, measured/estimated lateral acceleration, steering activity).
  - `analysis/analyze_run.py` — Single-run diagnostic script that prints the worst CTE peaks, waypoint-binned metrics, and minimum map wall clearance, and saves a per-run analysis PNG.
  - `analysis/make_report_figures.py` — Generates publication-ready report figures (`fig_track_lines.png`, `fig_cte_vs_distance.png`, `fig_speed_profile.png`, `fig_laptime_by_scale.png`, `fig_wall_clearance.png`, `fig_steering_activity.png`) and `figure_data.csv` from `--run NAME=LOGPATH` inputs.
  - `analysis/robustness_runs.py` — Runs `n` Pure Pursuit laps with uniform random lateral (`--max-offset`) and yaw (`--max-yaw-deg`) spawn perturbations around a nominal run (`i=0`), writing `results/robustness_<tag>_s<scale>.csv`.
- `results/` — Simulation run logs, regression reports, and summary CSVs.
- `docs/` — Report assets and generated figures (`docs/figures/`).

## Setup

Create and activate the `f1tenth` conda environment, install F1TENTH Gym from your local clone in editable mode, and install the Python dependencies:

```bash
conda create -n f1tenth python=3.9 -y
conda activate f1tenth
pip install -e /path/to/f1tenth_gym
pip install -r requirements.txt
```

## Reproduce the Results

Run the following commands from the project root in order:

```bash
python3 planning/fix_track_recenter.py
python3 planning/raceline_opt.py
python3 planning/corner_detect.py
python3 planning/make_centerline.py --midline
python3 validation/regress_planner.py
python3 Src/pure_pursuit.py --speed-scale 1.0 --headless --laps 1 --log-all
python3 analysis/make_report_figures.py \
  --run race_0.6=results/<race_0.6_log>.csv \
  --run race_0.8=results/<race_0.8_log>.csv \
  --run race_1.0=results/<race_1.0_log>.csv \
  --run center_0.6=results/<center_0.6_log>.csv \
  --run center_0.8=results/<center_0.8_log>.csv \
  --run center_1.0=results/<center_1.0_log>.csv
```

## Limitations

- **Idealized simulation:** F1TENTH Gym runs without sensor noise, localization drift, or steering/throttle actuation latency.
- **Scaled single-track scope:** All results are evaluated on a single **scaled-down Spa-Francorchamps track layout** (not real-world scale).
- **Standing-start single-lap metrics:** Logged runs measure a single lap starting from standstill (`v = 0` at row 0) rather than flying-lap steady-state pacing.


**Planner scope.** The controller and the corner detector contain no track-specific constants. The planner (`planning/raceline_opt.py`) and the track recentering script (`planning/fix_track_recenter.py`) still contain Spa-specific rules (corner margins, speed rules and waypoint indices), so porting to another track requires adapting them. Wall clearance is enforced against the occupancy map (`Src/Map/Spa_map.png`), so a map of the new track is required.

**Speed extension (optional).** A faster variant of the raceline can be generated with `python3 planning/raceline_opt.py --v-max 8.5 --a-max-accel 8 --a-max-brake 9 --out Src/Map/fast_raceline.csv` and driven with `python3 Src/pure_pursuit.py --ref Src/Map/fast_raceline.csv --fric-safety 0.95`. It lowers the 1.0-scale lap time by about 2 s but leaves almost no margin to the 0.15 m max CTE limit; the default `optimal_raceline.csv` remains the validated result.

**Live demo.** `python3 Src/pure_pursuit.py --speed-scale 1.0 --laps 1` opens the F1TENTH Gym window and a live telemetry panel (speed, signed CTE, steering, progress, approximate wall distance, track map with a speed-coloured trail) and saves the run to `results/runs/<timestamp>_<reference>_s<scale>/` (telemetry, parameters, summary and plot). Use `--ref Src/Map/midline_raceline.csv` to drive the centreline baseline, `--no-panel` or `--no-record` to disable the extras, and `--headless` for batch runs.

**Tuned fast variant.** Generate with `python3 planning/raceline_opt.py --v-max 10 --a-max-accel 8 --a-max-brake 9 --out Src/Map/fast10_raceline.csv` and drive with `python3 Src/pure_pursuit.py --ref Src/Map/fast10_raceline.csv --k-lookahead 0.10 --v-window-pts 6 --speed-smoothing 0.3 --fric-preview 2 --fric-safety 0.95`. Flying lap 89.46 s at scale 1.0 (planner-v2: 93.54 s), validated on 7 cases; margins to the max CTE (0.15 m) and lateral acceleration (10.3 m/s^2) limits are thin.
