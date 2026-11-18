"""
batch_metrics.py - results/ altindaki TUM log CSV'lerinden (run_s*.csv) metrikleri hesaplar ve
results/metrics_summary.csv dosyasina yazar. Excel'deki sari (TBD) hucreleri bununla doldur.
Kullanim (proje kokunden):  python3 batch_metrics.py [--dirs results results/tuning_v1] [--map Src/Map]
Sutunlar: log_file, steps, sim_time_s, max_abs_cte_m, mean_abs_cte_m, p95_abs_cte_m, min_wall_dist_m,
          max_lat_accel_meas_mps2 (yoldan olculen), max_lat_accel_est_mps2 (direksiyon tahmini),
          mean_ld_m, steer_sign_changes, mean_steer_rate_radps, note
"""
import argparse, glob, os
import numpy as np, pandas as pd
from scipy.signal import savgol_filter

p = argparse.ArgumentParser()
p.add_argument('--dirs', nargs='+', default=['results', 'results/tuning_v1'])
p.add_argument('--map', default='Src/Map'); p.add_argument('--out', default='results/metrics_summary.csv')
a = p.parse_args()

dist = None
try:
    import yaml
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    m = yaml.safe_load(open(os.path.join(a.map, 'Spa_map.yaml'))); res = m['resolution']; ox, oy = m['origin'][:2]
    img = np.array(Image.open(os.path.join(a.map, 'Spa_map.png')).convert('L')); H, W = img.shape
    dist = distance_transform_edt(img >= 200) * res
except Exception as e:
    print('UYARI: harita okunamadi, duvar mesafesi hesaplanmayacak:', e)

MUG = 1.0489 * 9.81
files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, 'run_*.csv'))})
rows = []
for f in files:
    d = pd.read_csv(f)
    need = {'sim_t', 'x', 'y', 'v', 'delta', 'ld', 'cte_signed'}
    if not need <= set(d.columns):
        print('atlandi (eksik sutun):', f); continue
    t = d.sim_t.values; dt = float(np.median(np.diff(t))); n = len(d)
    note = 'TAIL ONLY (500 adim): sure/CTE/ivme tum tur degil' if n <= 600 else ''
    x = savgol_filter(d.x.values, 15, 3); y = savgol_filter(d.y.values, 15, 3)
    vx = np.gradient(x, dt); vy = np.gradient(y, dt); ax = np.gradient(vx, dt); ay = np.gradient(vy, dt)
    alat = np.abs(vx * ay - vy * ax) / (np.hypot(vx, vy) + 1e-6)
    est = d.v.values ** 2 * np.abs(np.tan(d.delta.values)) / 0.33
    acte = d.cte_signed.abs().values
    dl = d.delta.values; sg = np.sign(dl[np.abs(dl) > 0.02])
    wall = np.nan
    if dist is not None:
        px = np.clip(((d.x.values - ox) / res).astype(int), 0, W - 1); py = np.clip((H - 1 - ((d.y.values - oy) / res)).astype(int), 0, H - 1)
        wall = float(dist[py, px].min())
    rows.append(dict(log_file=os.path.basename(f), steps=n, sim_time_s=round(float(t[-1]), 2), max_abs_cte_m=round(float(acte.max()), 3),
                     mean_abs_cte_m=round(float(acte.mean()), 3), p95_abs_cte_m=round(float(np.percentile(acte, 95)), 3),
                     min_wall_dist_m=round(wall, 3), max_lat_accel_meas_mps2=round(float(alat.max()), 1),
                     max_lat_accel_est_mps2=round(float(est.max()), 1), mean_ld_m=round(float(d.ld.mean()), 2),
                     steer_sign_changes=int((np.diff(sg) != 0).sum()), mean_steer_rate_radps=round(float(np.mean(np.abs(np.diff(dl))) / dt), 3), note=note))
out = pd.DataFrame(rows)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); out.to_csv(a.out, index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(out.drop(columns=['note']).to_string(index=False)); print(f'\n{len(out)} log islendi -> {a.out}')
