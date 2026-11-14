"""
analyze_run.py - tek bir koşunun log CSV'sini analiz eder (pure_pursuit.py --log-all çıktısı).
Kullanım (proje kökünden):  python3 analyze_run.py results/run_XXXX.csv [--bin 25] [--map Src/Map]
Çıktı: özet, en büyük 8 CTE tepesi, wp aralığı (bin) tablosu, sürülen yolun duvara en yakın noktaları ve
       results/<dosya>_analysis.png (hız ve CTE - waypoint grafiği).
Not: waypoint numaraları CSV'deki (roll edilmiş) indekslerdir, 0 = doğma noktası.
"""
import sys, argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('csv'); p.add_argument('--bin', type=int, default=25); p.add_argument('--map', default='Src/Map')
a = p.parse_args()
d = pd.read_csv(a.csv)
need = {'sim_t', 'x', 'y', 'v', 'v_target', 'delta', 'ld', 'kappa_prev', 'closest_idx', 'cte_signed'}
assert need <= set(d.columns), f"eksik sütun: {need - set(d.columns)}"
n_steps = len(d); T = d.sim_t.iloc[-1] - d.sim_t.iloc[0]
if n_steps < 2000:
    print(f"UYARI: yalnızca {n_steps} adım var ({T:.1f} s). Bu tam tur logu değil, analiz sınırlı olur.\n")

cte = d.cte_signed.values; acte = np.abs(cte)
lat = d.v.values ** 2 * np.abs(np.tan(d.delta.values)) / 0.33        # kinematik yaklaşık yanal ivme
print(f"Dosya: {a.csv} | adım: {n_steps} | süre: {T:.2f} s")
print(f"max|CTE|={acte.max():.3f} m  ort|CTE|={acte.mean():.3f} m  p95={np.percentile(acte, 95):.3f} m")
print(f"max v={d.v.max():.2f}  ort v={d.v.mean():.2f}  max yanal ivme~{lat.max():.1f} m/s² (limit ~10.3)")
print(f"hız aşımı (v - v_target) > 0.3 m/s olan adım: {(d.v - d.v_target > 0.3).sum()}")

# en büyük CTE tepeleri (komşu tepeleri birleştir)
order = np.argsort(-acte); picked = []
for i in order:
    if all(abs(i - j) > 100 for j in picked):
        picked.append(i)
    if len(picked) == 8: break
print("\nEn büyük CTE tepeleri:")
print(" wp    CTE[m]  (yön)  v    v_hedef  kappa_önizleme  ld    |delta|[rad]  t[s]")
for i in picked:
    r = d.iloc[i]; side = 'sol' if r.cte_signed > 0 else 'sağ'
    print(f"{int(r.closest_idx):4d}  {abs(r.cte_signed):6.3f}  ({side})  {r.v:4.2f}  {r.v_target:5.2f}   {r.kappa_prev:6.3f}        {r.ld:4.2f}  {abs(r.delta):6.3f}      {r.sim_t:6.1f}")

# wp aralığı tablosu
d['bin'] = (d.closest_idx // a.bin) * a.bin
tb = d.groupby('bin').agg(ort_cte=('cte_signed', lambda s: s.abs().mean()), max_cte=('cte_signed', lambda s: s.abs().max()),
                          v_ort=('v', 'mean'), kappa_max=('kappa_prev', 'max'))
print(f"\nEn kötü 8 bölge ({a.bin}'lik wp aralığı, max|CTE|'ye göre):")
print(tb.sort_values('max_cte', ascending=False).head(8).round(3).to_string())

# sürülen yolun gerçek duvara mesafesi (harita varsa)
try:
    import yaml
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    m = yaml.safe_load(open(os.path.join(a.map, 'Spa_map.yaml'))); res = m['resolution']; ox, oy = m['origin'][:2]
    img = np.array(Image.open(os.path.join(a.map, 'Spa_map.png')).convert('L')); H, W = img.shape
    dist = distance_transform_edt(img >= 200) * res
    px = np.clip(((d.x.values - ox) / res).astype(int), 0, W - 1); py = np.clip((H - 1 - ((d.y.values - oy) / res)).astype(int), 0, H - 1)
    c = dist[py, px]; j = int(np.argmin(c))
    print(f"\nSürülen yolun duvara min mesafesi: {c.min():.3f} m (wp {int(d.closest_idx.iloc[j])}, t={d.sim_t.iloc[j]:.1f} s) | <0.25 m olan adım: {(c < 0.25).sum()}")
except Exception as e:
    print(f"\n(Harita mesafesi hesaplanamadı: {e})")

brk = np.where(np.diff(d.closest_idx.values) < -500)[0] + 1
def br(a): return np.insert(np.asarray(a, float), brk, np.nan)
x = br(d.closest_idx)
fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
ax[0].plot(x, br(d.v), lw=.8, label='v'); ax[0].plot(x, br(d.v_target), lw=.8, label='v_target'); ax[0].legend(); ax[0].set_ylabel('hız [m/s]')
ax[1].plot(x, br(cte), lw=.8); ax[1].axhline(0, c='k', lw=.5); ax[1].set_ylabel('işaretli CTE [m]')
ax[2].plot(x, br(d.ld), lw=.8); ax[2].set_ylabel('lookahead [m]'); ax[2].set_xlabel('waypoint')
fig.tight_layout(); out = os.path.splitext(a.csv)[0] + '_analysis.png'; fig.savefig(out, dpi=130)
print(f"\nGrafik: {out}")
