from yollar import VERI_KOK
import glob, os
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

SEEDS = [42, 7]
MES = [0, 3, 6, 9, 12]
LAM = 1.0   # tutarlılık kaybının ağırlığı
yollar = sorted(glob.glob(VERI_KOK + '/patch_shift/*.npz'))
X, y, grup = [], [], []
for p in yollar:
    v = np.load(p)
    X.append(np.concatenate([v['t2'], v['adc']], axis=1))   # (9 kırpma, 14 kanal, 64, 64)
    y.append(int(v['y'])); grup.append(os.path.basename(p).split('_f')[0])
    mesafe = v['mesafe']
X, y, grup = np.stack(X), np.array(y), np.array(grup)
print('lezyon:', len(X), '| pozitif:', int(y.sum()), '| mesafeler:', mesafe.tolist())

KOLLAR = {
    'merkez': ('Merkezle eğit', np.array([0])),
    'artirma': ('Merkez + standart artırma', np.array([0])),
    'kaydirmali': ('Kaydırmalı eğit (<=6 mm)', np.where(mesafe <= 6)[0]),
    'tutarlilik': ('Kaydırmalı + tutarlılık kaybı', np.where(mesafe <= 6)[0]),
}

def norm_param(tr):
    c = X[tr, 0].astype(np.float32)
    return [(c[:, sl].mean(), c[:, sl].std() + 1e-6) for sl in (slice(0, 7), slice(7, 14))]

def hazirla(xb, ms):
    x = xb.astype(np.float32)
    for (m, s), sl in zip(ms, (slice(0, 7), slice(7, 14))):
        x[:, sl] = (x[:, sl] - m) / s
    return torch.tensor(x)

def model():
    def blok(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blok(14, 16), blok(16, 32), blok(32, 64), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

def artir(x, rng):   # standart artırma: döndürme, dikey çevirme, gürültü
    x = torch.rot90(x, int(rng.integers(0, 4)), dims=[2, 3])
    if rng.random() < 0.5: x = torch.flip(x, dims=[2])
    if rng.random() < 0.5: x = x + 0.1 * torch.randn_like(x)
    return x

def egit(tr, ms, kod, izinli, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = model()
    agirlik = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32)
    kayip = nn.BCEWithLogitsLoss(pos_weight=agirlik)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(30):
        net.train()
        for b in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / 32))):
            xb = hazirla(X[b, rng.choice(izinli, len(b))], ms)
            xb2 = hazirla(X[b, rng.choice(izinli, len(b))], ms) if kod == 'tutarlilik' else None
            if rng.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
                if xb2 is not None: xb2 = torch.flip(xb2, dims=[3])
            if kod == 'artirma': xb = artir(xb, rng)
            yb = torch.tensor(y[b], dtype=torch.float32)
            opt.zero_grad()
            if kod == 'tutarlilik':
                z = net(torch.cat([xb, xb2])).squeeze(1)
                za, zb = z[:len(b)], z[len(b):]
                loss = (kayip(za, yb) + kayip(zb, yb)) / 2 + LAM * ((torch.sigmoid(za) - torch.sigmoid(zb)) ** 2).mean()
            else:
                loss = kayip(net(xb).squeeze(1), yb)
            loss.backward(); opt.step()
    return net

def degerlendir(net, te, ms):
    net.eval(); P = np.zeros((len(te), X.shape[1]))
    with torch.no_grad():
        for j in range(X.shape[1]):
            P[:, j] = torch.sigmoid(net(hazirla(X[te, j], ms)).squeeze(1)).numpy()
    return [np.mean([roc_auc_score(y[te], P[:, j]) for j in np.where(mesafe == m)[0]]) for m in MES]

sonuc = {ad: [] for ad, _ in KOLLAR.values()}
for seed in SEEDS:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for kat, (tr, te) in enumerate(cv.split(X[:, 0], y, grup), 1):
        ms = norm_param(tr)
        for kod, (ad, izinli) in KOLLAR.items():
            sonuc[ad].append(degerlendir(egit(tr, ms, kod, izinli, seed), te, ms))
        print(f'seed {seed} kat {kat} bitti', flush=True)

a = {k: np.array(v) for k, v in sonuc.items()}
np.save('etiketler/hassasiyet_sonuc.npy', a, allow_pickle=True)
print('\nKayma (mm):', MES)
for ad, r in a.items():
    print(f'{ad}: ' + ' | '.join(f'{m}mm {x:.3f}' for m, x in zip(MES, r.mean(0))))
    print('   (katlar arası std: ' + ' '.join(f'{s:.3f}' for s in r.std(0)) + ')')

def karsilastir(ad1, ad2):
    d = a[ad1] - a[ad2]
    print(f'\n{ad1} eksi {ad2} (kaç katta daha iyi | ortalama fark)')
    for m, col in zip(MES, d.T):
        print(f'{m} mm: {(col > 0).sum()}/{len(col)} | {col.mean():+.3f}')
k1, k2, k3, k4 = [v[0] for v in KOLLAR.values()]
karsilastir(k3, k1); karsilastir(k3, k2); karsilastir(k4, k3)