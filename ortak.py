"""Tüm betiklerin paylaştığı veri yükleme, model ve özellik fonksiyonları."""
from yollar import VERI_KOK
import glob, os
import numpy as np
import torch, torch.nn as nn
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops

TTA_KLASOR = VERI_KOK + '/patch_tta'        # 3B rastgele yönlü kayma
DUZLEM_KLASOR = VERI_KOK + '/patch_duzlem'  # kesit hizalı (yalnız düzlem içi) kayma - kontrol deneyi


def senaryo():
    """Komut satırında --duzlem varsa kesit hizalı kontrol senaryosu."""
    import sys
    return 'duzlem' if '--duzlem' in sys.argv else '3b'
P = 6                       # 76'lık kırpmada 64'lük merkezin kenar payı (piksel) = 3 mm
TTA_OFSET = [(dy, dx) for dy in (-P, 0, P) for dx in (-P, 0, P)]   # 3x3 ızgara, 3 mm adım
SEEDS = [42, 7, 1]         # 3 tekrar x 5 kat = 15 model/kol (CPU'da ~70 dk)


def veri_yukle(klasor=None):
    """X: (N, 9 tıklama, 14 kanal, 76, 76) float16, y, grup (hasta), id, mesafe (9,)"""
    klasor = klasor or (DUZLEM_KLASOR if senaryo() == 'duzlem' else TTA_KLASOR)
    yollar = sorted(glob.glob(f'{klasor}/*.npz'))
    X, y, grup, ids = [], [], [], []
    for p in yollar:
        v = np.load(p)
        X.append(np.concatenate([v['t2'], v['adc']], axis=1))
        y.append(int(v['y']))
        ad = os.path.basename(p)[:-4]
        ids.append(ad); grup.append(ad.split('_f')[0])
        mesafe = v['mesafe']
    return np.stack(X), np.array(y), np.array(grup), np.array(ids), mesafe


def merkez(x, dy=0, dx=0):
    """76x76 kırpmadan (dy, dx) kaydırılmış 64x64 alt kırpma."""
    return x[..., P + dy:P + dy + 64, P + dx:P + dx + 64]


def norm_param(xc):
    """xc: (n, 14, 64, 64) eğitim katı merkez kırpmaları -> T2 ve ADC için (ort, std)."""
    xc = xc.astype(np.float32)
    return [(float(xc[:, sl].mean()), float(xc[:, sl].std() + 1e-6)) for sl in (slice(0, 7), slice(7, 14))]


def hazirla(xb, ms):
    x = np.array(xb, dtype=np.float32)
    for (m, s), sl in zip(ms, (slice(0, 7), slice(7, 14))):
        x[:, sl] = (x[:, sl] - m) / s
    return torch.from_numpy(x)


def cnn_model():
    def blok(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blok(14, 16), blok(16, 32), blok(32, 64), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))


def artir(x, rng):
    """Standart artırma: 90 derece döndürme, dikey çevirme, gürültü."""
    x = torch.rot90(x, int(rng.integers(0, 4)), dims=[2, 3])
    if rng.random() < 0.5: x = torch.flip(x, dims=[2])
    if rng.random() < 0.5: x = x + 0.1 * torch.randn_like(x)
    return x


def cnn_egit(X, y, tr, ms, kod, izinli, seed, lam=1.0, epok=30):
    """kod: merkez | artirma | kaydirmali | tutarlilik
    izinli: eğitimde kullanılabilecek tıklama indeksleri (merkez için [0])."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = cnn_model()
    agirlik = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
    kayip = nn.BCEWithLogitsLoss(pos_weight=agirlik)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epok):
        net.train()
        for b in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / 32))):
            xb = hazirla(merkez(X[b, rng.choice(izinli, len(b))]), ms)
            xb2 = hazirla(merkez(X[b, rng.choice(izinli, len(b))]), ms) if kod == 'tutarlilik' else None
            if rng.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
                if xb2 is not None: xb2 = torch.flip(xb2, dims=[3])
            if kod == 'artirma': xb = artir(xb, rng)
            yb = torch.tensor(y[b], dtype=torch.float32)
            opt.zero_grad()
            if kod == 'tutarlilik':
                z = net(torch.cat([xb, xb2])).squeeze(1)
                za, zb = z[:len(b)], z[len(b):]
                loss = (kayip(za, yb) + kayip(zb, yb)) / 2 + lam * ((torch.sigmoid(za) - torch.sigmoid(zb)) ** 2).mean()
            else:
                loss = kayip(net(xb).squeeze(1), yb)
            loss.backward(); opt.step()
    net.eval()
    return net


def cnn_tahmin(net, x76, ms, tta=False):
    """x76: (n, 14, 76, 76). Döner: (olasılık, TTA std). tta=False ise std 0."""
    with torch.no_grad():
        if not tta:
            p = torch.sigmoid(net(hazirla(merkez(x76), ms)).squeeze(1)).numpy()
            return p, np.zeros_like(p)
        V = np.stack([torch.sigmoid(net(hazirla(merkez(x76, dy, dx), ms)).squeeze(1)).numpy()
                      for dy, dx in TTA_OFSET], axis=1)
        return V.mean(1), V.std(1)


# ---------- radyomik ----------
_z, _y, _x = np.meshgrid(np.arange(7), np.arange(64), np.arange(64), indexing='ij')
MASKE = np.sqrt(((_x - 31.5) * 0.5) ** 2 + ((_y - 31.5) * 0.5) ** 2 + ((_z - 3) * 3.0) ** 2) <= 6   # 6 mm küre


def _ozellik(arr, ad):
    v = arr[MASKE]
    o = {f'{ad}_mean': v.mean(), f'{ad}_std': v.std(), f'{ad}_min': v.min(), f'{ad}_max': v.max(),
         f'{ad}_p10': np.percentile(v, 10), f'{ad}_p50': np.percentile(v, 50),
         f'{ad}_p90': np.percentile(v, 90), f'{ad}_skew': skew(v), f'{ad}_kurt': kurtosis(v)}
    kes = arr[3, 20:44, 20:44]
    lo, hi = kes.min(), kes.max()
    q = np.zeros(kes.shape, dtype=np.uint8) if hi == lo else ((kes - lo) / (hi - lo) * 31).astype(np.uint8)
    g = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=32, symmetric=True, normed=True)
    for p in ['contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity']:
        o[f'{ad}_glcm_{p}'] = graycoprops(g, p).mean()
    return o


def radyomik_ozellik(x64):
    """x64: (14, 64, 64) tek kırpma (ilk 7 T2, son 7 ADC) -> özellik sözlüğü (28 özellik)."""
    x64 = x64.astype(np.float32)
    t2 = x64[:7]; adc = x64[7:]
    t2 = (t2 - t2.mean()) / (t2.std() + 1e-6)
    o = _ozellik(t2, 't2'); o.update(_ozellik(adc, 'adc'))
    return o
