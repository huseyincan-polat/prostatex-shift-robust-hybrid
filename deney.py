"""ANA DENEY: lezyon konum hatasına (tıklama kayması) dayanıklılık.

Her seed x 5 kat (hasta bazlı) için:
  CNN kolları  : merkez | artirma | kaydirmali (<=6 mm) | tutarlilik (kaydırmalı + tutarlılık kaybı)
                 her biri 9 tıklama noktasında TTA'sız ve TTA'lı (3x3 ızgara, 3 mm) değerlendirilir
  Radyomik (RF): merkez | kaydirmali  (ön işleme + SMOTE pipeline'ı ile)
Çıktı: sonuclar/deney_seed<s>.npz  -> her kol için (N, 9) kat dışı olasılık; TTA için ayrıca std
Kullanım: python deney.py [seed ...] [--duzlem]   (seed verilmezse ortak.SEEDS)
  --duzlem: kesit hizalı kontrol senaryosu -> sonuclar/duzlem_deney_seed<s>.npz
"""
import os, sys, time
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from ortak import veri_yukle, merkez, norm_param, cnn_egit, cnn_tahmin, SEEDS, senaryo
from klasik_modeller import rf_pipe

torch.set_num_threads(os.cpu_count())
os.makedirs('sonuclar', exist_ok=True)
ON = 'duzlem_' if senaryo() == 'duzlem' else ''   # --duzlem: kesit hizalı kontrol senaryosu
seeds = [int(s) for s in sys.argv[1:] if not s.startswith('--')] or SEEDS

X, y, grup, ids, mesafe = veri_yukle()
F = np.load(f'etiketler/{ON}radyomik_kayma.npz')['F']
N, K = X.shape[:2]
izinli6 = np.where(mesafe <= 6)[0]
KOLLAR = {'merkez': np.array([0]), 'artirma': np.array([0]), 'kaydirmali': izinli6, 'tutarlilik': izinli6}
print(f'lezyon: {N} | pozitif: {int(y.sum())} | tıklama mesafeleri: {mesafe.tolist()}', flush=True)


for seed in seeds:
    hedef = f'sonuclar/{ON}deney_seed{seed}.npz'
    if os.path.exists(hedef):
        print('var, atlanıyor:', hedef); continue
    out = {}
    for kod in KOLLAR:
        out[f'cnn_{kod}'] = np.zeros((N, K)); out[f'cnn_{kod}_tta'] = np.zeros((N, K)); out[f'cnn_{kod}_std'] = np.zeros((N, K))
    out['rf_merkez'] = np.zeros((N, K)); out['rf_kaydirmali'] = np.zeros((N, K))
    out['kat'] = np.zeros(N, dtype=int)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for kat, (tr, te) in enumerate(cv.split(np.zeros(N), y, grup), 1):
        t0 = time.time(); out['kat'][te] = kat
        ms = norm_param(merkez(X[tr, 0]))
        for kod, izinli in KOLLAR.items():
            net = cnn_egit(X, y, tr, ms, kod, izinli, seed)
            for k in range(K):
                out[f'cnn_{kod}'][te, k] = cnn_tahmin(net, X[te, k], ms)[0]
                out[f'cnn_{kod}_tta'][te, k], out[f'cnn_{kod}_std'][te, k] = cnn_tahmin(net, X[te, k], ms, tta=True)
        # radyomik
        m0 = rf_pipe(seed).fit(F[tr, 0], y[tr])
        m6 = rf_pipe(seed).fit(F[tr][:, izinli6].reshape(-1, F.shape[2]), np.repeat(y[tr], len(izinli6)))
        for k in range(K):
            out['rf_merkez'][te, k] = m0.predict_proba(F[te, k])[:, 1]
            out['rf_kaydirmali'][te, k] = m6.predict_proba(F[te, k])[:, 1]
        a = {kk: roc_auc_score(y[te], out[kk][te, 0]) for kk in ('cnn_merkez', 'cnn_tutarlilik_tta', 'rf_merkez')}
        print(f'seed {seed} kat {kat} | {time.time() - t0:.0f} sn | merkez AUC: ' +
              ' '.join(f'{kk}={v:.3f}' for kk, v in a.items()), flush=True)
    np.savez(hedef, y=y, grup=grup, ids=ids, mesafe=mesafe, **out)
    print('kaydedildi:', hedef, flush=True)
