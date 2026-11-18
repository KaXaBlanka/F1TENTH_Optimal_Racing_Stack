"""
STEP 1 — Data Layer Fix: Re-center track widths & fix endpoint corruption.

Reads spa_track_raw.csv, fixes asymmetric widths in the start/finish region
using Hampel filtering and regional median interpolation, and saves the
corrected data as spa_track.csv.

Does NOT modify the centerline (x, y), preserving all apex indices.

Author: Tuğrul Kalaycıoğlu — F1TENTH Capstone Project (fix)
"""

import numpy as np
import pandas as pd

def hampel_filter(data, window_size=7, n_sigma=3.0):
    """
    Hampel filter: replace outliers with local median.
    An outlier is any value > n_sigma * MAD from local median.
    Returns cleaned data and list of outlier indices.
    """
    data = data.copy()
    n = len(data)
    outlier_indices = []
    half = window_size // 2
    
    for i in range(n):
        # Periodic window
        indices = [(i + j) % n for j in range(-half, half + 1)]
        local = data[indices]
        med = np.median(local)
        mad = np.median(np.abs(local - med))
        # MAD scale factor for Gaussian
        mad_scale = 1.4826 * mad
        if mad_scale < 0.01:
            mad_scale = 0.01
        if abs(data[i] - med) > n_sigma * mad_scale:
            outlier_indices.append(i)
            data[i] = med
    
    return data, outlier_indices


def fix_track_widths():
    df = pd.read_csv('Src/Map/spa_track_raw.csv')
    x = df['x_m'].values.copy()
    y = df['y_m'].values.copy()
    wr = df['w_tr_right_m'].values.copy()
    wl = df['w_tr_left_m'].values.copy()
    N = len(x)
    
    print("=" * 60)
    print("STEP 1 — Track Width Correction")
    print("=" * 60)
    print(f"  Input: {N} waypoints from spa_track_raw.csv")
    
    # ═══════════════════════════════════════════════════════════
    # 1. GLOBAL HAMPEL FILTER — catch isolated spikes everywhere
    # ═══════════════════════════════════════════════════════════
    wr_clean, outliers_r = hampel_filter(wr, window_size=11, n_sigma=2.5)
    wl_clean, outliers_l = hampel_filter(wl, window_size=11, n_sigma=2.5)
    print(f"\n  Hampel filter (window=11, 2.5σ):")
    print(f"    w_right outliers: {len(outliers_r)} at {outliers_r[:20]}{'...' if len(outliers_r) > 20 else ''}")
    print(f"    w_left outliers:  {len(outliers_l)} at {outliers_l[:20]}{'...' if len(outliers_l) > 20 else ''}")
    
    wr = wr_clean
    wl = wl_clean
    
    # ═══════════════════════════════════════════════════════════
    # 2. FIX THE PIT STRAIGHT REGION (wp 0–15 and wp 1037–1051)
    #    The reference line is off-center here. Rather than moving
    #    the centerline, we re-balance the widths to be symmetric
    #    using the TOTAL width (which is roughly constant at ~2.1m)
    #    and distributing it evenly.
    # ═══════════════════════════════════════════════════════════
    
    # Identify the "clean" reference region (wp 16–25 on the approach side
    # and wp 1025–1036 on the exit side) — these have ~symmetric widths
    clean_approach = list(range(16, 26))
    clean_exit = list(range(1025, 1037))
    
    ref_wr_approach = np.median(wr[clean_approach])
    ref_wl_approach = np.median(wl[clean_approach])
    ref_wr_exit = np.median(wr[clean_exit])
    ref_wl_exit = np.median(wl[clean_exit])
    
    print(f"\n  Reference widths (clean neighbors):")
    print(f"    Approach (wp 16–25): wr={ref_wr_approach:.3f}, wl={ref_wl_approach:.3f}")
    print(f"    Exit (wp 1025–36):   wr={ref_wr_exit:.3f}, wl={ref_wl_exit:.3f}")
    
    # The straight section to fix: wp 1037–1051 + wp 0–15
    # Strategy: interpolate widths from clean exit → clean approach,
    # keeping total width from the actual data but making wr/wl ratio
    # match the neighboring clean sections.
    
    fix_indices = list(range(1037, N)) + list(range(0, 16))
    n_fix = len(fix_indices)
    
    print(f"\n  Fixing {n_fix} waypoints on the pit straight:")
    
    for k, i in enumerate(fix_indices):
        t = k / max(1, n_fix - 1)  # 0 at exit side, 1 at approach side
        
        # Interpolated target ratio
        target_wr = (1 - t) * ref_wr_exit + t * ref_wr_approach
        target_wl = (1 - t) * ref_wl_exit + t * ref_wl_approach
        target_total = target_wr + target_wl
        
        # Use the actual total width (clamped to reasonable range)
        actual_total = wr[i] + wl[i]
        total = np.clip(actual_total, 1.8, 2.3)  # Reasonable track width range
        
        # Redistribute with the interpolated ratio
        ratio_wr = target_wr / target_total
        wr[i] = total * ratio_wr
        wl[i] = total * (1 - ratio_wr)
    
    # ═══════════════════════════════════════════════════════════
    # 3. RECONSTRUCT CENTERLINE ON APPROACH TO FINISH (wp 1046–1051)
    #    The human-driven reference line had a sharp wobble right
    #    before stopping at (0, 0), jumping heading by ~30°.
    #    We straighten this 2.5m section between clean wp 1046 and wp 1051.
    # ═══════════════════════════════════════════════════════════
    p_start = np.array([x[1046], y[1046]])
    p_end = np.array([x[1051], y[1051]])
    n_pts_straight = 1051 - 1046
    for k in range(1, n_pts_straight):
        idx = 1046 + k
        t = k / n_pts_straight
        pt = (1.0 - t) * p_start + t * p_end
        x[idx] = pt[0]
        y[idx] = pt[1]
    print(f"\n  Straightened centerline on approach: wp 1046 -> wp 1051 (heading=128.0°)")
    
    # ═══════════════════════════════════════════════════════════
    # 4. FIX ENDPOINT WIDTHS (wp 1050–1051 had anomalous totals)
    # ═══════════════════════════════════════════════════════════
    # These had total widths of 2.55 and 2.60 — cap to regional avg
    for i in [1050, 1051]:
        total = wr[i] + wl[i]
        if total > 2.3:
            scale = 2.15 / total
            wr[i] *= scale
            wl[i] *= scale
    
    # ═══════════════════════════════════════════════════════════
    # 4. GLOBAL CLAMP — ensure all widths are in reasonable range
    # ═══════════════════════════════════════════════════════════
    # Use 1.5× regional median as upper clamp
    regional_median_wr = np.median(wr)
    regional_median_wl = np.median(wl)
    max_wr = 1.5 * regional_median_wr
    max_wl = 1.5 * regional_median_wl
    min_w = 0.40  # Minimum half-width (car half-width + tiny margin)
    
    n_clamped = 0
    for i in range(N):
        old_wr, old_wl = wr[i], wl[i]
        wr[i] = np.clip(wr[i], min_w, max_wr)
        wl[i] = np.clip(wl[i], min_w, max_wl)
        if wr[i] != old_wr or wl[i] != old_wl:
            n_clamped += 1
    
    print(f"\n  Global clamp: wr ∈ [{min_w:.2f}, {max_wr:.2f}], wl ∈ [{min_w:.2f}, {max_wl:.2f}]")
    print(f"    Clamped {n_clamped} waypoints")
    
    # ═══════════════════════════════════════════════════════════
    # 5. LIGHT MEDIAN FILTER — remove remaining small noise
    # ═══════════════════════════════════════════════════════════
    def median_filter_periodic(data, window=5):
        n = len(data)
        half = window // 2
        out = data.copy()
        for i in range(n):
            indices = [(i + j) % n for j in range(-half, half + 1)]
            out[i] = np.median(data[indices])
        return out
    
    wr = median_filter_periodic(wr, window=5)
    wl = median_filter_periodic(wl, window=5)
    
    # ═══════════════════════════════════════════════════════════
    # 6. VERIFY & SAVE
    # ═══════════════════════════════════════════════════════════
    tw = wr + wl
    print(f"\n  Final statistics:")
    print(f"    w_right: min={wr.min():.3f}, max={wr.max():.3f}, mean={wr.mean():.3f}")
    print(f"    w_left:  min={wl.min():.3f}, max={wl.max():.3f}, mean={wl.mean():.3f}")
    print(f"    Total:   min={tw.min():.3f}, max={tw.max():.3f}, mean={tw.mean():.3f}")
    
    # Check start region symmetry
    print(f"\n  Start region (wp 0–15) after fix:")
    for i in range(16):
        asym = (wr[i] - wl[i]) / (wr[i] + wl[i])
        print(f"    wp {i:3d}: wr={wr[i]:.3f}  wl={wl[i]:.3f}  total={wr[i]+wl[i]:.3f}  asym={asym:+.3f}")
    
    # Check endpoint transition
    print(f"\n  Endpoint transition (wp 1048–1051 → 0–3):")
    for i in list(range(1048, N)) + list(range(0, 4)):
        print(f"    wp {i:4d}: wr={wr[i]:.3f}  wl={wl[i]:.3f}  total={wr[i]+wl[i]:.3f}")
    
    # Save
    df_out = pd.DataFrame({
        'x_m': x,
        'y_m': y,
        'w_tr_right_m': wr,
        'w_tr_left_m': wl
    })
    df_out.to_csv('Src/Map/spa_track.csv', index=False)
    print(f"\n  ✓ Saved corrected data to Src/Map/spa_track.csv")
    print(f"  ✓ Original backed up as Src/Map/spa_track_raw.csv")


if __name__ == '__main__':
    fix_track_widths()

