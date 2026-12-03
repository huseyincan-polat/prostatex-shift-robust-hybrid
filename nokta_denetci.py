"""Nokta denetçisi: verilen noktanın lezyon merkezinde mi (0 mm) yoksa uzakta mı (>=9 mm) olduğunu
öğrenen küçük CNN. Etiket gerektirmez (kendi kendini denetleyen öğrenme): kaydırmaları biz ürettiğimiz için
hangi kırpmanın kaç mm kaydığı bilinir.

Değerlendirme: 5 kat hasta bazlı CV; her test lezyonunda tüm 9 tıklama puanlanır.
Çıktı: sonuclar/nokta_denetci.csv (mesafe başına ortalama puan, tespit AUC)
Kullanım: python nokta_denetci.py [--kaydet]   (--kaydet: tüm veriyle eğitip model/nokta_denetci.pt yazar)
"""
import os, sys, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from ortak import veri_yukle, merkez, norm_param, hazirla, cnn_model, senaryo

torch.set_num_threads(os.cpu_count())
ON = 'duzlem_' if senaryo() == 'duzlem' else ''   # --duzlem: kesit hizalı veriyle (kısayol yok)
X, y, grup, ids, mesafe = veri_yukle()
N, K = X.shape[:2]
iyi, kotu = np.where(mesafe == 0)[0], np.where(mesafe >= 9)[0]


def egit(tr, ms, seed=42, epok=15):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = cnn_model(); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    kayip = nn.BCEWithLogitsLoss()
    for _ in range(epok):
        net.train()
        for b in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / 32))):
            # her lezyondan 1 merkez (etiket 0) + 1 uzak (etiket 1) kırpma -> dengeli
            k_uzak = rng.choice(kotu, len(b))
            xb = hazirla(np.concatenate([merkez(X[b, 0]), merkez(X[b, k_uzak])]), ms)
            if rng.random() < 0.5: xb = torch.flip(xb, dims=[3])
            hedef = torch.cat([torch.zeros(len(b)), torch.ones(len(b))])
            opt.zero_grad(); kayip(net(xb).squeeze(1), hedef).backward(); opt.step()
    net.eval(); return net


def puan(net, x76, ms):
    with torch.no_grad():
        return torch.sigmoid(net(hazirla(merkez(x76), ms)).squeeze(1)).numpy()


if __name__ == '__main__':
    if '--kaydet' in sys.argv:
        ms = norm_param(merkez(X[:, 0])); net = egit(np.arange(N), ms)
        os.makedirs('model', exist_ok=True); torch.save(net.state_dict(), 'model/nokta_denetci.pt')
        oof = pd.read_csv(f'sonuclar/{ON}nokta_denetci_oof.csv') if os.path.exists(f'sonuclar/{ON}nokta_denetci_oof.csv') else None
        esik = float(np.percentile(oof['mm0'], 90)) if oof is not None else 0.5
        ayar = json.load(open('model/ayar.json', encoding='utf-8')) if os.path.exists('model/ayar.json') else {}
        ayar['denetci_esik'] = esik
        ayar['denetci_ms'] = ms
        json.dump(ayar, open('model/ayar.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        print('kaydedildi: model/nokta_denetci.pt | eşik (doğru noktaların 90. yüzdeliği):', round(esik, 3)); sys.exit()

    S = np.zeros((N, K))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for kat, (tr, te) in enumerate(cv.split(np.zeros(N), y, grup), 1):
        ms = norm_param(merkez(X[tr, 0])); net = egit(tr, ms)
        for k in range(K): S[te, k] = puan(net, X[te, k], ms)
        print(f'kat {kat} bitti', flush=True)
    etiket = np.r_[np.zeros(N), np.ones(N * len(kotu))]
    deger = np.r_[S[:, 0], S[:, kotu].ravel()]
    auc = roc_auc_score(etiket, deger)
    ort = {f'{m} mm': S[:, mesafe == m].mean() for m in [0, 3, 6, 9, 12]}
    print(f'Kötü nokta (>=9 mm) tespit AUC: {auc:.3f}')
    print('Mesafeye göre ortalama "uzak" puanı:', {k: round(v, 3) for k, v in ort.items()})
    for m in [3, 6]:
        a = roc_auc_score(np.r_[np.zeros(N), np.ones(N * (mesafe == m).sum())], np.r_[S[:, 0], S[:, mesafe == m].ravel()])
        print(f'  {m} mm tespit AUC: {a:.3f}')
    pd.DataFrame({'id': ids, **{f'mm{m}': S[:, mesafe == m].mean(1) for m in [0, 3, 6, 9, 12]}}).to_csv(
        f'sonuclar/{ON}nokta_denetci_oof.csv', index=False)
    pd.DataFrame([{'tespit_AUC_9mm_ustu': auc, **ort}]).round(3).to_csv(f'sonuclar/{ON}nokta_denetci.csv', index=False)
    np.savez(f'sonuclar/{ON}nokta_denetci_S.npz', S=S, ids=ids, mesafe=mesafe)   # tıklama bazlı kat dışı puanlar (stacking için)
