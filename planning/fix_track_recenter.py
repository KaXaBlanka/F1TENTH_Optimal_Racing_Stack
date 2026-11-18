"""
fix_track_recenter.py  —  STEP 1 (v2): Start/Finish bölgesini GERÇEK duvar konumlarını koruyarak düzelt
===========================================================================================
Neden v2?
  fix_track_widths.py (v1) merkez hattı sabit bırakıp sol/sağ genişlikleri "simetrik" yaptı.
  Referans çizgi o bölgede gerçekten duvara yakın sürüldüğü için (ör. wp 3: gerçek sol=0.54 m,
  sağ=1.56 m) bu işlem duvarı ~0.5 m dışarı taşıdı: optimizer'a "burada 1.05 m yer var" denirken
  harita 0.54 m diyor.

Bu script:
  1) Spa_map.png üzerinde her waypoint için normal boyunca GERÇEK sol/sağ duvar mesafesini ölçer.
  2) Start bölgesinde merkez hattı gerçek orta noktaya kaydırır (indeksler değişmez, sadece konum),
     genişlikleri duvar konumu birebir korunacak şekilde yeniden hesaplar:
         c' = c + s*n_left,   wl' = tl - s,   wr' = tr + s      (s = yumuşatılmış (tl-tr)/2 * pencere)
  3) Tüm pistte genişlik asla ölçülen gerçek duvar mesafesini aşmaz (w = min(w, ölçülen)).
Girdi : Src/Map/spa_track_raw.csv  (dokunulmaz)      Çıktı: Src/Map/spa_track.csv
Çalıştırma (proje kökünden):  python3 fix_track_recenter.py
"""
import numpy as np, pandas as pd, yaml
from PIL import Image
from scipy.ndimage import median_filter, uniform_filter1d

RAW, OUT, YAML, PNG = ('Src/Map/spa_track_raw.csv', 'Src/Map/spa_track.csv',
                       'Src/Map/Spa_map.yaml', 'Src/Map/Spa_map.png')
CORE = list(range(1030, 1052)) + list(range(0, 21))   # tam kaydırma uygulanan bölge (wp)
RAMP = 12                                              # bölge dışına doğru cos taper uzunluğu [wp]


def normals(x, y):
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dy = (np.roll(y, -1) - np.roll(y, 1)) / 2.0
    L = np.hypot(dx, dy)
    return -dy / L, dx / L                              # sol normal


def measure(x, y, nx, ny, sign, img, res, ox, oy, step=0.02, dmax=6.0):
    H, W = img.shape
    out = np.zeros(len(x))
    for i in range(len(x)):
        d = 0.0
        while d < dmax:
            px = int((x[i] + sign * nx[i] * d - ox) / res)
            py = H - 1 - int((y[i] + sign * ny[i] * d - oy) / res)
            if px < 0 or px >= W or py < 0 or py >= H or img[py, px] < 200:
                break
            d += step
        out[i] = d
    return out


def periodic(f, a, size):
    pad = size // 2
    return f(np.concatenate([a[-pad:], a, a[:pad]]), size)[pad:pad + len(a)]


def main():
    df = pd.read_csv(RAW)
    x, y = df.x_m.values.copy(), df.y_m.values.copy()
    wr, wl = df.w_tr_right_m.values.copy(), df.w_tr_left_m.values.copy()
    N = len(x)
    # Ham kayıt, durmadan hemen önce (wp 1046→1051) ~30° titriyor (v1'deki adım 3). Merkez hattı
    # normal/ölçüm hesaplanmadan ÖNCE bu 5 noktada doğrusallaştır; yoksa dikişte sahte eğrilik oluşur.
    for k in range(1, 5):
        t = k / 5.0
        x[1046 + k] = (1 - t) * x[1046] + t * x[1051]
        y[1046 + k] = (1 - t) * y[1046] + t * y[1051]
    m = yaml.safe_load(open(YAML)); res = m['resolution']; ox, oy = m['origin'][:2]
    img = np.array(Image.open(PNG).convert('L'))
    nx, ny = normals(x, y)

    tl = periodic(lambda a, s: median_filter(a, size=s), measure(x, y, nx, ny, +1, img, res, ox, oy), 5)
    tr = periodic(lambda a, s: median_filter(a, size=s), measure(x, y, nx, ny, -1, img, res, ox, oy), 5)

    # 3) genişlik hiçbir yerde ölçülen gerçek duvarı aşmasın
    wl = np.minimum(wl, tl); wr = np.minimum(wr, tr)

    # 2) start bölgesinde gerçek orta noktaya kaydır (cos taper'lı)
    weight = np.zeros(N)
    weight[CORE] = 1.0
    core_set = set(CORE)
    for i in range(N):
        if i in core_set: continue
        d = min(min((i - c) % N, (c - i) % N) for c in (CORE[0], CORE[-1]))
        if d <= RAMP: weight[i] = 0.5 * (1 + np.cos(np.pi * d / RAMP))
    s = periodic(lambda a, k: uniform_filter1d(a, k, mode='nearest'), (tl - tr) / 2.0, 9) * weight
    x_new, y_new = x + s * nx, y + s * ny
    wl_new, wr_new = tl - s, tr + s
    mod = weight > 0
    wl = np.where(mod, wl_new, wl); wr = np.where(mod, wr_new, wr)
    x = np.where(mod, x_new, x); y = np.where(mod, y_new, y)
    wl = np.maximum(wl, 0.40); wr = np.maximum(wr, 0.40)

    print(f"Kaydırılan waypoint sayısı: {int(mod.sum())} | maks. kaydırma: {np.abs(s).max():.2f} m")
    for i in [1035, 1045, 1051, 0, 3, 8, 15, 25]:
        print(f"  wp {i:4d}: kaydırma {s[i]:+.2f} m | sol {wl[i]:.2f} sağ {wr[i]:.2f} (gerçek sol {tl[i]:.2f} sağ {tr[i]:.2f})")
    pd.DataFrame({'x_m': x, 'y_m': y, 'w_tr_right_m': wr, 'w_tr_left_m': wl}).to_csv(OUT, index=False)
    print(f"✓ {OUT} yazıldı (ham veri {RAW} korunuyor)")


if __name__ == '__main__':
    main()
