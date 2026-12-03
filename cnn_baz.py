from yollar import VERI_KOK
import glob, os
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

torch.manual_seed(42); np.random.seed(42)
yollar = sorted(glob.glob(VERI_KOK + '/patch_bag/*.npz'))
X, y, grup = [], [], []
for p in yollar:
    v = np.load(p)
    x = np.concatenate([v['t2'][0], v['adc'][0]]).astype(np.float32)  # 14 kanal (7 T2 + 7 ADC), kaydırmasız kırpma
    X.append(x); y.append(int(v['y'])); grup.append(os.path.basename(p).split('_f')[0])
X, y, grup = np.stack(X), np.array(y), np.array(grup)
print('lezyon:', len(X), '| pozitif:', int(y.sum()))

def olcekle(tr, te):
    Xa, Xb = X[tr].copy(), X[te].copy()
    for sl in (slice(0, 7), slice(7, 14)):          # T2 ve ADC ayrı ayrı, sadece eğitim katından istatistik
        m, s = Xa[:, sl].mean(), Xa[:, sl].std() + 1e-6
        Xa[:, sl] = (Xa[:, sl] - m) / s; Xb[:, sl] = (Xb[:, sl] - m) / s
    return torch.tensor(Xa), torch.tensor(Xb)

def model():
    def blok(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blok(14, 16), blok(16, 32), blok(32, 64), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
aucler = []
for kat, (tr, te) in enumerate(cv.split(X, y, grup), 1):
    xa, xb = olcekle(tr, te)
    ya = torch.tensor(y[tr], dtype=torch.float32)
    net = model()
    kayip = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(30):
        net.train()
        for idx in torch.randperm(len(xa)).split(32):
            xb_ = xa[idx]
            if np.random.rand() < 0.5: xb_ = torch.flip(xb_, dims=[3])   # sağ-sol çevirme
            opt.zero_grad(); kayip(net(xb_).squeeze(1), ya[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(xb).squeeze(1)).numpy()
    aucler.append(roc_auc_score(y[te], p))
    print(f'kat {kat}: AUC = {aucler[-1]:.3f}')
print(f'CNN taban: AUC = {np.mean(aucler):.3f} +/- {np.std(aucler):.3f}')