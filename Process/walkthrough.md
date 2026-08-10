# F1TENTH Racing Stack — Implementation Walkthrough

## Summary

Phase 1 (Trajectory Foundation) and Phase 2 (Controller Upgrade) have been implemented, transforming the system from a constant-speed line follower into a variable-speed autonomous racer with a physics-based velocity profile.

---

## Changes Made

### 1. Raceline Optimizer — Complete Rewrite

**File:** [raceline_opt.py](file:///Users/tugrulkalaycioglu/Desktop/F1TENTH_Optimal_Racing_Stack/raceline_opt.py)

**Problem:** The original OSQP formulation minimized `||D₁·α||²` (first-order differences of lateral offset), which was trivially minimized at α=0 — producing zero optimization. Every `alpha_sapma_miktari` value in the output was `0.0`.

**Fix:** Implemented the TUM-style minimum curvature QP that accounts for reference path geometry:

| Aspect | Before | After |
|--------|--------|-------|
| Cost matrix | First-order differences `D₁` | Curvature Jacobian using path positions + normals |
| Linear term `q` | Always zero | Encodes reference path curvature `2·(Aₓᵀ·x''_ref + Aᵧᵀ·y''_ref)` |
| Boundary conditions | Non-periodic (open ends) | Periodic (closed circuit, modular indexing) |
| Solution check | `if alpha_opt[0] is None` (broken) | `if res.info.status != 'solved'` |
| α deviation | 0.000 m everywhere | [-0.637, +0.592] m |

**New features added:**
- Boundary smoothing (`uniform_filter1d`) to remove ray-cast pixel noise
- Spline-based curvature computation with smoothing
- Friction-limited forward-backward velocity profiler
- Dual-panel visualization (track map + velocity profile)
- Lap time estimation

### 2. Velocity Profiler — New Module (within raceline_opt.py)

The `compute_velocity_profile()` function implements the classic three-pass algorithm:

1. **Cornering limit:** `v_corner = √(μ·g/κ)` using μ=1.0489 from the simulator
2. **Forward pass:** Acceleration-limited using friction circle `a_x = √((μg)² - a_lat²)`
3. **Backward pass:** Braking-limited with same friction circle
4. **Combined:** `v[i] = min(v_forward, v_backward, v_corner)`

Both passes include multiple wrap-around iterations for convergence on the closed circuit.

### 3. Pure Pursuit Controller — Complete Rewrite

**File:** [pure_pursuit.py](file:///Users/tugrulkalaycioglu/Desktop/F1TENTH_Optimal_Racing_Stack/Src/pure_pursuit.py)

| Feature | Before | After |
|---------|--------|-------|
| Lookahead | Fixed 1.0 m | Adaptive: `l_d = 0.5 + 0.35·v` |
| Speed | Constant 3.0 m/s | Variable from CSV velocity profile |
| Waypoint search | O(N) global `argmin` every step | O(1) local window (±40 points) |
| Wrap-around | Broken (deadlock at closure) | Modular arithmetic `(idx + j) % N` |
| Target interpolation | Discrete waypoint snapping | Linear interpolation between waypoints |
| Speed anticipation | None | Reads minimum speed in upcoming window |
| Speed smoothing | None | Exponential filter (factor 0.7) |
| Telemetry | None | Lap timing, CTE, speed, steering logs |
| Lap detection | None | Distance-from-start threshold |

---

## Verification Results

### Optimizer Output
```
α range:           [-0.637, 0.592] m  (was 0.000)
Mean |α|:           0.156 m           (was 0.000)
Curvature range:   [0.0003, 0.7214] 1/m
Tightest corner:    1.39 m radius
Speed range:       [3.78, 8.00] m/s   (was constant 3.0)
Mean speed:         7.85 m/s          (was 3.0)
Est. lap time:      70.0 s            (was ~182.3 s)
Improvement:        61.6%
```

### Visualization

![Optimized raceline (left) colored by speed, and velocity profile (right) showing braking zones before corners](/Users/tugrulkalaycioglu/.gemini/antigravity-ide/brain/11a498c9-807d-4d10-a43d-00f5f8a33ee3/raceline_analysis.png)

### Integration Test Status

The optimizer runs successfully and produces valid output. The controller is ready for simulator testing — run:
```bash
cd /Users/tugrulkalaycioglu/Desktop/F1TENTH_Optimal_Racing_Stack
python3 Src/pure_pursuit.py
```

> [!NOTE]
> The simulator requires a GUI window (pygame). The integration test (2.5) needs to be run manually by launching the pure_pursuit controller in the simulator.

---

## Remaining Work

- **Phase 3**: Parameter tuning (V_MAX, safety margins, K_LOOKAHEAD) and lap time benchmarking
- **Phase 4**: Friction circle visualization, comparative analysis, academic documentation
