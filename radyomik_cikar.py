"""Her lezyonun 9 tıklama noktası için radyomik özellik çıkarır (tıklama 0 = gerçek merkez).
Çıktı: etiketler/radyomik_kayma.npz  (F: (N, 9, 28), isim, id, grup, y, mesafe)
       etiketler/radyomik_merkez.csv (yalnız merkez, ön işleme öncesi ham tablo)"""
import numpy as np, pandas as pd
from ortak import veri_yukle, merkez, radyomik_ozellik, senaryo

ON = 'duzlem_' if senaryo() == 'duzlem' else ''   # --duzlem: kontrol senaryosu
X, y, grup, ids, mesafe = veri_yukle()
F, isim = [], None
for i in range(len(X)):
    satir = []
    for k in range(X.shape[1]):
        o = radyomik_ozellik(merkez(X[i, k]))
        isim = list(o); satir.append([o[c] for c in isim])
    F.append(satir)
F = np.array(F, dtype=np.float64)
np.savez(f'etiketler/{ON}radyomik_kayma.npz', F=F, isim=np.array(isim), id=ids, grup=grup, y=y, mesafe=mesafe)
if not ON:
    df = pd.DataFrame(F[:, 0], columns=isim); df.insert(0, 'y', y); df.insert(0, 'ProxID', grup); df.insert(0, 'id', ids)
    df.to_csv('etiketler/radyomik_merkez.csv', index=False)
print('lezyon:', len(F), '| tıklama:', F.shape[1], '| özellik:', F.shape[2], '| NaN/inf:', int((~np.isfinite(F)).sum()))
