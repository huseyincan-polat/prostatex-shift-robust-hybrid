"""Karar destek aracı için son modelleri TÜM veriyle eğitir ve model/ klasörüne kaydeder.
  - CNN: kaydırmalı eğitim (<=6 mm). Tutarlılık kaybı ve TTA deneyde ek fayda sağlamadığı için
         daha basit olan kaydırmalı model seçildi.
  - Radyomik RF: kaydırmalı eğitim, ön işleme + SMOTE pipeline
  - Hibrit = iki olasılığın ortalaması
Nokta denetçisi ayrıca:  python nokta_denetci.py --duzlem --kaydet
"""
import os, json
import numpy as np, torch, joblib
from ortak import veri_yukle, merkez, norm_param, cnn_egit
from klasik_modeller import rf_pipe

os.makedirs('model', exist_ok=True)
X, y, grup, ids, mesafe = veri_yukle()
F = np.load('etiketler/radyomik_kayma.npz')['F']
izinli6 = np.where(mesafe <= 6)[0]
tum = np.arange(len(y))

ms = norm_param(merkez(X[:, 0]))
net = cnn_egit(X, y, tum, ms, 'kaydirmali', izinli6, seed=42)
torch.save(net.state_dict(), 'model/cnn_kaydirmali.pt')
rf = rf_pipe(42).fit(F[:, izinli6].reshape(-1, F.shape[2]), np.repeat(y, len(izinli6)))
joblib.dump(rf, 'model/rf_kaydirmali.joblib')

yol = 'model/ayar.json'
ayar = json.load(open(yol, encoding='utf-8')) if os.path.exists(yol) else {}
ayar.update({'norm': ms, 'karar_esigi': 0.5, 'izinli_mesafe_mm': 6})
json.dump(ayar, open(yol, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('kaydedildi: model/cnn_kaydirmali.pt, model/rf_kaydirmali.joblib, model/ayar.json')
