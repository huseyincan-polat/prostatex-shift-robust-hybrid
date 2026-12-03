from yollar import VERI_KOK
import glob, os
import numpy as np, pandas as pd
import torch, torch.nn as nn
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

torch.manual_seed(42); rng = np.random.default_rng(42)

df = pd.read_csv('etiketler/radyomik.csv').drop_duplicates('id')
ozel = [c for c in df.columns if c.startswith(('t2_', 'adc_'))]
img = {}
for p in glob.glob(VERI_KOK + '/patch_bag/*.npz'):
    v = np.load(p)
    img[os.path.basename(p)[:-4]] = np.concatenate([v['t2'][0], v['adc'][0]]).astype(np.float32)
df = df[df['id'].isin(img)].reset_index(drop=True)
XI = np.stack([img[i] for i in df['id']])
XR = df[ozel].values
y = df['y'].values.astype(int); grup = df['ProxID'].values
print('lezyon:', len(df), '| pozitif:', int(y.sum()))

def model():
    def blok(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blok(14, 16), blok(16, 32), blok(32, 64), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

def cnn_tahmin(tr, te):
    xa, xb = XI[tr].copy(), XI[te].copy()
    for sl in (slice(0, 7), slice(7, 14)):
        m, s = xa[:, sl].mean(), xa[:, sl].std() + 1e-6
        xa[:, sl] = (xa[:, sl] - m) / s; xb[:, sl] = (xb[:, sl] - m) / s
    xa, xb = torch.tensor(xa), torch.tensor(xb)
    ya = torch.tensor(y[tr], dtype=torch.float32)
    net = model()
    kayip = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(30):
        net.train()
        for idx in torch.randperm(len(xa)).split(32):
            x_ = xa[idx]
            if rng.random() < 0.5: x_ = torch.flip(x_, dims=[3])
            opt.zero_grad(); kayip(net(x_).squeeze(1), ya[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(xb).squeeze(1)).numpy()

p_rf, p_cnn = np.zeros(len(y)), np.zeros(len(y))
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for kat, (tr, te) in enumerate(cv.split(XR, y, grup), 1):
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42).fit(XR[tr], y[tr])
    p_rf[te] = rf.predict_proba(XR[te])[:, 1]
    p_cnn[te] = cnn_tahmin(tr, te)
    print('kat', kat, 'bitti')

r_rf, r_cnn = rankdata(p_rf) / len(y), rankdata(p_cnn) / len(y)
hibrit = (r_rf + r_cnn) / 2
belirsiz = np.abs(r_rf - r_cnn)          # fark büyükse belirsiz
print(f'\nTüm lezyonlar: radyomik {roc_auc_score(y, p_rf):.3f} | CNN {roc_auc_score(y, p_cnn):.3f} | hibrit {roc_auc_score(y, hibrit):.3f}')

sira = np.argsort(belirsiz)
print('\nKullanılan oran | hibrit AUC (emin olanlar) | aynı sayıda RASTGELE lezyon AUC | pozitif sayısı')
for oran in [1.0, 0.9, 0.8, 0.7, 0.5]:
    n = int(len(y) * oran); kal = sira[:n]
    a = roc_auc_score(y[kal], hibrit[kal])
    rast = []
    for _ in range(300):
        s = rng.choice(len(y), n, replace=False)
        if 0 < y[s].sum() < n: rast.append(roc_auc_score(y[s], hibrit[s]))
    print(f'{oran:.0%} | {a:.3f} | {np.mean(rast):.3f} | {int(y[kal].sum())}')


    # --- bootstrap (hasta bazlı) ---
np.save('etiketler/oof_tahmin.npy', np.c_[p_rf, p_cnn, y])
hastalar = np.unique(grup); idx_by = {h: np.where(grup == h)[0] for h in hastalar}
fark = {0.7: [], 0.5: []}
for _ in range(1000):
    sec = rng.choice(hastalar, len(hastalar), replace=True)
    ix = np.concatenate([idx_by[h] for h in sec])
    if len(np.unique(y[ix])) < 2: continue
    a_all = roc_auc_score(y[ix], hibrit[ix])
    for oran in fark:
        k = ix[np.argsort(belirsiz[ix])[:int(len(ix) * oran)]]
        if len(np.unique(y[k])) < 2: continue
        fark[oran].append(roc_auc_score(y[k], hibrit[k]) - a_all)
print('\nBootstrap (hasta bazlı, 1000 tekrar): emin olanlar eksi hepsi, AUC farkı')
for oran, f in fark.items():
    print(f'{oran:.0%}: ortalama {np.mean(f):+.3f} | %95 aralık [{np.percentile(f, 2.5):+.3f}, {np.percentile(f, 97.5):+.3f}]')