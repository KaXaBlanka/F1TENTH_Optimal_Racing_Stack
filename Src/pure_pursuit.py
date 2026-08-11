"""
F1TENTH Adaptive Pure Pursuit Controller with Velocity Profile Tracking
=======================================================================

Improvements over the original controller:
1. Speed-adaptive lookahead: l_d = l_min + K_v · v
   - Low speed → short lookahead (tight tracking)
   - High speed → long lookahead (stable, smooth steering)

2. Velocity profile integration:
   - Reads v_target from optimal_raceline.csv at each waypoint
   - Commands variable speed matching the friction-limited profile

3. Waypoint wrap-around fix:
   - Uses modular arithmetic for circular track indexing
   - Eliminates the deadlock bug at track closure

4. Local window search:
   - Maintains a progress index and searches ±SEARCH_WINDOW
   - O(1) amortized instead of O(N)

5. Interpolated lookahead target:
   - Linearly interpolates between waypoints for smoother steering
   - Prevents discrete jumps in steering command

Author: Tuğrul Kalaycıoğlu — F1TENTH Capstone Project
"""

import gym
import numpy as np
import time
import math
import csv
import os

# =====================================================================
# CONTROLLER PARAMETERS
# =====================================================================
WHEELBASE = 0.33          # F1TENTH axle distance [m]

# Adaptive lookahead: l_d = L_MIN + K_LOOKAHEAD * v
L_MIN = 0.6              # Minimum lookahead distance [m] (tight corners, raised for stability)
K_LOOKAHEAD = 0.45        # Lookahead time horizon [s] — l_d grows with speed (raised to prevent high-speed oscillations)
HAIRPIN_LOOKAHEAD = 0.45  # Reduced lookahead for hairpin sections [m]
HAIRPIN_KAPPA = 0.4       # Curvature threshold for hairpin lookahead reduction [1/m]

# Steering limits
MAX_STEERING = 0.4189     # Maximum steering angle [rad] (~24°)

# Waypoint tracking
SEARCH_WINDOW = 40        # Local search window (±points around last known index)

# Speed control
SPEED_SMOOTHING = 0.3     # Exponential smoothing factor for speed commands (0–1)
                          # Reduced from 0.7 for faster braking response

# Velocity lookahead (speed anticipation)
LOOKAHEAD_VELOCITY_DISTANCE = 8.0  # Look ahead this far [m] for upcoming slow zones (increased for high-speed braking)
LOOKAHEAD_VELOCITY_POINTS = 16     # ~8.0m / 0.5m waypoint spacing = 16 waypoints

# Steering-angle speed attenuation
STEER_ATTEN_THRESHOLD = 0.262  # 15° in radians — attenuation kicks in above this
STEER_SPEED_ATTEN = 0.40       # Max speed reduction fraction at full steering lock

# Cross-track error (CTE) speed attenuation
CTE_HOLD_THRESHOLD = 0.15   # CTE increase [m] that triggers speed hold
CTE_SPEED_CAP_FACTOR = 0.85 # Cap target speed to this fraction when CTE is growing


def load_raceline(filename):
    """
    Load the optimized raceline with velocity profile.
    Expected CSV columns: x_opt, y_opt, v_target, kappa
    
    Returns:
        waypoints: np.array of shape (N, 2) — [x, y] positions
        v_targets: np.array of shape (N,) — target speeds [m/s]
        kappas:    np.array of shape (N,) — curvatures [1/m]
    """
    if not os.path.exists(filename):
        print(f"CRITICAL ERROR: '{filename}' not found!")
        print("Run raceline_opt.py first to generate the optimized raceline.")
        return None, None, None
    
    waypoints = []
    v_targets = []
    kappas = []
    
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        
        has_velocity = len(header) >= 3  # Check if v_target column exists
        has_kappa = len(header) >= 4
        
        for row in reader:
            if row:
                waypoints.append([float(row[0]), float(row[1])])
                v_targets.append(float(row[2]) if has_velocity else 3.0)
                kappas.append(float(row[3]) if has_kappa else 0.0)
    
    N = len(waypoints)
    print(f"✓ Loaded {N} waypoints from '{filename}'")
    
    if has_velocity:
        v_arr = np.array(v_targets)
        print(f"  Speed range: {v_arr.min():.2f} – {v_arr.max():.2f} m/s")
        print(f"  Mean target speed: {v_arr.mean():.2f} m/s")
    else:
        print("  ⚠ No velocity profile found — using constant 3.0 m/s")
    
    return np.array(waypoints), np.array(v_targets), np.array(kappas)


def find_closest_waypoint(pose_x, pose_y, waypoints, last_idx, search_window=SEARCH_WINDOW):
    """
    Find the closest waypoint using a local search window around the last known index.
    This avoids O(N) global search every timestep.
    
    The search wraps around using modular arithmetic for closed tracks.
    """
    N = len(waypoints)
    best_idx = last_idx
    best_dist = float('inf')
    
    for offset in range(-search_window, search_window + 1):
        idx = (last_idx + offset) % N
        dx = waypoints[idx, 0] - pose_x
        dy = waypoints[idx, 1] - pose_y
        dist = dx*dx + dy*dy  # Skip sqrt for comparison
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    
    return best_idx


def find_lookahead_target(pose_x, pose_y, waypoints, closest_idx, lookahead_dist):
    """
    Find the lookahead target point by scanning forward from closest_idx
    until a waypoint exceeds the lookahead distance.
    
    Returns the interpolated (x, y) target and the waypoint index for speed lookup.
    Uses modular arithmetic for proper wrap-around on closed tracks.
    """
    N = len(waypoints)
    
    for j in range(1, N):
        idx = (closest_idx + j) % N
        dx = waypoints[idx, 0] - pose_x
        dy = waypoints[idx, 1] - pose_y
        dist = math.sqrt(dx*dx + dy*dy)
        
        if dist >= lookahead_dist:
            # Interpolate between this point and the previous one
            prev_idx = (closest_idx + j - 1) % N
            prev_dx = waypoints[prev_idx, 0] - pose_x
            prev_dy = waypoints[prev_idx, 1] - pose_y
            prev_dist = math.sqrt(prev_dx*prev_dx + prev_dy*prev_dy)
            
            # Linear interpolation factor
            if dist - prev_dist > 1e-6:
                t = (lookahead_dist - prev_dist) / (dist - prev_dist)
            else:
                t = 0.5
            t = max(0.0, min(1.0, t))
            
            target_x = waypoints[prev_idx, 0] + t * (waypoints[idx, 0] - waypoints[prev_idx, 0])
            target_y = waypoints[prev_idx, 1] + t * (waypoints[idx, 1] - waypoints[prev_idx, 1])
            
            return target_x, target_y, idx
    
    # Fallback: if no point exceeds lookahead (shouldn't happen), use a point ahead
    fallback_idx = (closest_idx + 5) % N
    return waypoints[fallback_idx, 0], waypoints[fallback_idx, 1], fallback_idx


def get_target_speed(closest_idx, lookahead_idx, v_targets, num_avg=5):
    """
    Compute the target speed using an extended velocity lookahead window.
    
    Instead of reading the target speed at the current position, we scan
    ahead by max(geometric_lookahead_span, LOOKAHEAD_VELOCITY_POINTS) and
    return the MINIMUM speed in that window. This forces the controller
    to begin straight-line braking BEFORE arriving at the slow zone.
    
    The velocity lookahead is independent of the steering lookahead distance:
    - Steering lookahead (l_d) determines WHERE to aim (~3m at high speed)
    - Velocity lookahead determines WHEN to brake (~5m ahead, always)
    """
    N = len(v_targets)
    
    # Determine geometric span from closest to lookahead waypoint
    if lookahead_idx >= closest_idx:
        geometric_span = lookahead_idx - closest_idx + num_avg
    else:
        geometric_span = (N - closest_idx + lookahead_idx) + num_avg
    
    # Use the LARGER of geometric span and fixed velocity lookahead
    # At high speeds (>6 m/s), extend the velocity lookahead even further
    # to anticipate corners earlier and begin straight-line braking sooner
    effective_vel_points = LOOKAHEAD_VELOCITY_POINTS
    if len(v_targets) > 0:
        local_speed = v_targets[closest_idx]
        if local_speed > 6.0:
            # Scale up lookahead: at 8 m/s → 1.5x base points
            speed_scale = 1.0 + 0.25 * (local_speed - 6.0)
            effective_vel_points = int(LOOKAHEAD_VELOCITY_POINTS * speed_scale)
    span = max(geometric_span, effective_vel_points)
    span = min(span, N // 2)  # Don't look more than half the track ahead
    
    # Collect indices in the upcoming window
    indices = [(closest_idx + j) % N for j in range(span)]
    
    if not indices:
        return v_targets[closest_idx]
    
    # Return the minimum speed in the entire upcoming window
    upcoming_speeds = v_targets[indices]
    return float(np.min(upcoming_speeds))


def pure_pursuit_steering(pose_x, pose_y, pose_theta, target_x, target_y, lookahead_dist):
    """
    Compute the Pure Pursuit steering angle.
    
    δ = arctan(2·L·sin(α) / l_d)
    
    Where:
        L = wheelbase
        α = heading error to target
        l_d = lookahead distance
    """
    dx = target_x - pose_x
    dy = target_y - pose_y
    target_angle = math.atan2(dy, dx)
    
    # Heading error (normalized to [-π, π])
    alpha = target_angle - pose_theta
    alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
    
    # Pure Pursuit law
    steering = math.atan2(2.0 * WHEELBASE * math.sin(alpha), lookahead_dist)
    steering = max(-MAX_STEERING, min(MAX_STEERING, steering))
    
    return steering


def main():
    print("=" * 60)
    print("F1TENTH Adaptive Pure Pursuit Racing Controller")
    print("Track: Spa-Francorchamps")
    print("=" * 60)
    
    # ── Load raceline ──
    csv_path = "Src/Map/optimal_raceline.csv"
    waypoints, v_targets, kappas = load_raceline(csv_path)
    
    if waypoints is None:
        return
    
    N = len(waypoints)
    
    # ── Initialize simulation environment ──
    env = gym.make('f110_gym:f110-v0', map="Src/Map/Spa_map", map_ext=".png", num_agents=1)
    
    # Compute initial pose from first two waypoints
    start_x = waypoints[0, 0]
    start_y = waypoints[0, 1]
    start_yaw = math.atan2(
        waypoints[1, 1] - waypoints[0, 1],
        waypoints[1, 0] - waypoints[0, 0]
    )
    initial_pose = np.array([[start_x, start_y, start_yaw]])
    
    obs, step_reward, done, info = env.reset(initial_pose)
    env.render()
    
    print(f"\n🏁 Autonomous racing started!")
    print(f"   Spawn: ({start_x:.2f}, {start_y:.2f}) heading {math.degrees(start_yaw):.1f}°")
    print(f"   Press Ctrl+C to stop\n")
    
    # ── Control loop state ──
    last_closest_idx = 0        # Track progress index
    current_speed_cmd = v_targets[0]  # Smoothed speed command
    step_count = 0
    max_speed_achieved = 0.0
    total_distance = 0.0
    lap_start_time = time.time()
    start_completed = False      # Track if we've moved away from start
    prev_cte = 0.0               # Previous cross-track error for CTE trend detection
    
    try:
        while not done:
            # ── Read vehicle state ──
            pose_x = obs['poses_x'][0]
            pose_y = obs['poses_y'][0]
            pose_theta = obs['poses_theta'][0]
            current_vel = obs['linear_vels_x'][0]
            
            # ── Find closest waypoint (local search) ──
            closest_idx = find_closest_waypoint(
                pose_x, pose_y, waypoints, last_closest_idx
            )
            last_closest_idx = closest_idx
            
            # ── Compute adaptive lookahead ──
            speed_for_lookahead = max(abs(current_vel), 1.0)
            lookahead_dist = max(L_MIN, K_LOOKAHEAD * speed_for_lookahead)
            
            # Shrink lookahead in hairpin sections to prevent cutting across the apex
            # Check curvature in a small window ahead of the closest waypoint
            hairpin_zone = False
            for k_offset in range(8):  # Check next 8 waypoints
                check_idx = (closest_idx + k_offset) % N
                if kappas[check_idx] > HAIRPIN_KAPPA:
                    hairpin_zone = True
                    break
            
            if hairpin_zone:
                lookahead_dist = min(lookahead_dist, HAIRPIN_LOOKAHEAD)
            
            # ── Find lookahead target ──
            target_x, target_y, lookahead_idx = find_lookahead_target(
                pose_x, pose_y, waypoints, closest_idx, lookahead_dist
            )
            
            # ── Compute steering angle ──
            steering = pure_pursuit_steering(
                pose_x, pose_y, pose_theta,
                target_x, target_y, lookahead_dist
            )
            
            # ── Get target speed from velocity profile ──
            target_speed = get_target_speed(closest_idx, lookahead_idx, v_targets)
            
            # ── Steering-angle speed attenuation ──
            # When turning hard (|δ| > 15°), cap the speed to prevent understeer.
            # The car cannot maintain full speed AND full steering simultaneously —
            # lateral grip is finite, and excess speed causes the front to wash out.
            abs_steering = abs(steering)
            if abs_steering > STEER_ATTEN_THRESHOLD:
                # Linear attenuation: 0% at threshold, STEER_SPEED_ATTEN at max lock
                atten_ratio = (abs_steering - STEER_ATTEN_THRESHOLD) / (
                    MAX_STEERING - STEER_ATTEN_THRESHOLD
                )
                atten_ratio = min(atten_ratio, 1.0)
                speed_scale = 1.0 - STEER_SPEED_ATTEN * atten_ratio
                target_speed *= speed_scale
            
            # ── Cross-track error speed attenuation ──
            # If CTE is increasing while we're accelerating out of a corner,
            # the car is drifting away from the raceline. Hold/cap the speed
            # until the controller re-aligns with the trajectory.
            cross_track_now = math.sqrt(
                (pose_x - waypoints[closest_idx, 0])**2 +
                (pose_y - waypoints[closest_idx, 1])**2
            )
            cte_increasing = cross_track_now > prev_cte + 0.01  # rising CTE
            is_accelerating = target_speed > current_speed_cmd   # trying to speed up
            
            if cte_increasing and is_accelerating and cross_track_now > CTE_HOLD_THRESHOLD:
                # Cap the target speed — don't accelerate while drifting off-line
                target_speed = min(target_speed, current_speed_cmd * CTE_SPEED_CAP_FACTOR)
            
            # ── Turn 15 (Stavelot) Exit Steering Attenuation ──
            # Specifically cap velocity if steering angle is still active during 
            # corner exit acceleration to prevent washing out onto the outer wall.
            if 730 <= closest_idx <= 770 and is_accelerating and abs_steering > 0.1:
                # Keep target speed tied closely to current speed (stop accelerating)
                target_speed = min(target_speed, current_speed_cmd * 0.95)
            
            prev_cte = cross_track_now
            
            # Smooth speed command — reduced smoothing for faster braking response
            current_speed_cmd = (SPEED_SMOOTHING * current_speed_cmd + 
                                (1.0 - SPEED_SMOOTHING) * target_speed)
            
            # ── Send action ──
            action = np.array([[steering, current_speed_cmd]])
            obs, step_reward, done, info = env.step(action)
            env.render(mode='human')
            
            # ── Track statistics ──
            step_count += 1
            max_speed_achieved = max(max_speed_achieved, abs(current_vel))
            
            # Check for lap completion (returned near start after traveling distance)
            dist_to_start = math.sqrt(
                (pose_x - start_x)**2 + (pose_y - start_y)**2
            )
            if dist_to_start > 10.0:
                start_completed = True
            if start_completed and dist_to_start < 2.0:
                lap_time = time.time() - lap_start_time
                print(f"\n🏁 LAP COMPLETED!")
                print(f"   Lap time: {lap_time:.2f} s")
                print(f"   Max speed: {max_speed_achieved:.2f} m/s")
                print(f"   Steps: {step_count}")
                # Reset for next lap
                start_completed = False
                lap_start_time = time.time()
                step_count = 0
                max_speed_achieved = 0.0
            
            # Periodic status log
            if step_count % 200 == 0:
                cross_track = math.sqrt(
                    (pose_x - waypoints[closest_idx, 0])**2 +
                    (pose_y - waypoints[closest_idx, 1])**2
                )
                print(f"  Step {step_count:5d} | "
                      f"v={current_vel:5.2f} m/s (target={current_speed_cmd:5.2f}) | "
                      f"steer={math.degrees(steering):+6.1f}° | "
                      f"CTE={cross_track:.3f} m | "
                      f"wp={closest_idx}/{N}")
            
            # ── Collision check ──
            if info.get('collisions', [False])[0]:
                print(f"\n💥 COLLISION at step {step_count}!")
                print(f"   Position: ({pose_x:.2f}, {pose_y:.2f})")
                print(f"   Speed: {current_vel:.2f} m/s")
                print(f"   Waypoint: {closest_idx}")
                break
            
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        print("\n\n⏹ Stopped by user")
        print(f"  Steps completed: {step_count}")
        print(f"  Max speed achieved: {max_speed_achieved:.2f} m/s")
    
    env.close()
    print("Environment closed.")


if __name__ == '__main__':
    main()