# PROJECT CONTEXT & ROADMAP: F1TENTH Autonomous Racing on Spa-Francorchamps

## 1. Project Overview
- **Title:** Optimal Trajectory Planning and Pure Pursuit-Based Path Tracking for Autonomous Racing on the F1TENTH Platform
- **Environment:** ROS2 / F1TENTH Gym Simulator
- **Track:** Spa-Francorchamps Circuit
- **Primary Goal:** Generate an optimal raceline (minimum curvature / velocity optimization) on the Spa-Francorchamps track and execute smooth path tracking using a Pure Pursuit controller without collisions.

---

## 2. File Structure & Responsibilities
- `extract_track_bounds.py`: Extracts inner/outer track boundaries and centerlines from track dataset/map.
- `Spa_map.png` / `Spa_map.yaml`: 2D Occupancy Grid Map used by F1TENTH Gym.
- `spa_track.csv`: Contains raw track coordinates ($x, y$, track widths).
- `raceline_opt.py`: Calculates minimum curvature raceline and target velocity profiles ($v$).
- `optimal_raceline.csv`: Output waypoint file containing optimized $(x, y, v)$ points.
- `raceline_analysis.png`: Visual verification plot for track bounds, optimal raceline, and velocity profile.
- `pure_pursuit.py`: Core path tracking algorithm calculating steering angle ($\delta$) based on lookahead distance ($L_{fw}$).
- `drive_spa.py`: Main executable launching F1TENTH Gym environment, loading `optimal_raceline.csv`, and driving the car.

---

## 3. Current Critical Bug (Immediate Priority)
- **Track Geometry Anomaly at Start/Finish (1st Corner - La Source):**
  - **Symptom:** In `raceline_analysis.png`, the top section of the map (Start/Finish straight and 1st corner area) shows corrupted/distorted track boundaries instead of a straight line.
  - **Consequence:** `raceline_opt.py` computes an invalid, sharp raceline trajectory at the start area. Since the car spawns at $(x_0, y_0)$ near this distorted origin, `drive_spa.py` fails immediately upon execution and cannot complete a single lap.
  - **Root Cause:** Incorrect boundary extraction in `extract_track_bounds.py` or corrupted waypoints in `spa_track.csv` around the origin loop.

---

## 4. Actionable Roadmap & Task List for Claude

### Phase 1: Fix Track Geometry & Raceline (Pre-Midterm Focus)
1. **Fix `spa_track.csv` / `extract_track_bounds.py`:**
   - Filter or manually correct the corrupted waypoints around $X \in [-25, 15], Y \in [-10, 25]$.
   - Ensure the Start/Finish straight is straight and the inner/outer bounds form a clean closed loop without self-intersections.
2. **Re-run `raceline_opt.py`:**
   - Regenerate `optimal_raceline.csv` with smooth trajectory points and proper velocity profile.
   - Verify that `raceline_analysis.png` shows a clean, smooth raceline.
3. **Align Spawn State in `drive_spa.py`:**
   - Set the initial vehicle pose $(x_0, y_0, \theta_0)$ to match exact coordinates of index 0 in `optimal_raceline.csv`.

### Phase 2: Path Tracking Tuning & Lap Completion
1. **Stabilize Pure Pursuit:**
   - Test at a fixed low speed ($1.5 \text{ m/s} - 2.0 \text{ m/s}$) with $L_{fw} \in [0.8\text{m}, 1.2\text{m}]$.
   - Eliminate oscillations at corner entries.
2. **Activate Dynamic Velocity Profile:**
   - Feed $v_{target}$ from `optimal_raceline.csv` dynamically into the controller.
3. **Data Logging Setup:**
   - Log Cross-Track Error (CTE), lateral acceleration, steering angles, and lap times for post-processing graphs.

---

## 5. Technical Stack & Dependencies
- Python 3.8+
- F1TENTH Gym Environment (`f1tenth_gym`)
- NumPy, SciPy, Matplotlib, PyYAML