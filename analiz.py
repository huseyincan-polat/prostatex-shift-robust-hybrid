"""Tüm sonuçları birleştirir: metrik tablosu, ortak ROC grafiği, kayma analizi, istatistik testleri, belirsizlik.

Girdi : etiketler/klasik_oof.npz, sonuclar/deney_seed*.npz
Çıktı : sonuclar/metrik_tablosu.csv, roc_ortak.png, karisiklik_matrisleri.png,
        kayma_auc.csv, kayma_grafik.png, kayma_testleri.csv, belirsizlik.csv, belirsizlik.png
"""
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

rng = np.random.default_rng(0)
B = int(os.environ.get('B', 1000))   # bootstrap tekrarı
MES = [0, 3, 6, 9, 12]


def hizli_auc(y, p):
    """Mann-Whitney ile AUC (bağları ortalama sıra ile)."""
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def hasta_bootstrap_indeks(grup):
    hastalar = np.unique(grup); by = {h: np.where(grup == h)[0] for h in hastalar}
    for _ in range(B):
        yield np.concatenate([by[h] for h in rng.choice(hastalar, len(hastalar))])


# ======================= 1) Metrik tablosu + ortak ROC (merkez tıklama) =======================
k = np.load('etiketler/klasik_oof.npz')
y, grup = k['y'], k['grup']
dosyalar = sorted(glob.glob('sonuclar/deney_seed*.npz'))
D = [dict(np.load(f)) for f in dosyalar]
seeds = [f.split('seed')[1][:-4] for f in dosyalar]
print('bulunan seedler:', seeds)
d42 = next((d for d, s in zip(D, seeds) if s == '42'), D[0])
assert (d42['y'] == y).all() and (d42['grup'] == grup).all(), 'lezyon sırası uyuşmuyor'

modeller = {ad: k[ad] for ad in ['Lojistik Regresyon', 'SVM (RBF)', 'Karar Ağacı', 'Naive Bayes', 'Rastgele Orman']}
modeller['CNN (taban)'] = d42['cnn_merkez'][:, 0]
modeller['CNN (kaydırmalı eğitim)'] = d42['cnn_kaydirmali'][:, 0]
modeller['CNN (kayd.+tutarlılık+TTA)'] = d42['cnn_tutarlilik_tta'][:, 0]
modeller['Hibrit taban (CNN + RF)'] = (d42['cnn_merkez'][:, 0] + k['Rastgele Orman']) / 2
modeller['Hibrit kaydırmalı (önerilen)'] = (d42['cnn_kaydirmali'][:, 0] + d42['rf_kaydirmali'][:, 0]) / 2

satir = []
for ad, p in modeller.items():
    t = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, t).ravel()
    bs = [hizli_auc(y[ix], p[ix]) for ix in hasta_bootstrap_indeks(grup) if 0 < y[ix].sum() < len(ix)]
    satir.append({'Model': ad, 'Accuracy': accuracy_score(y, t), 'Precision': precision_score(y, t, zero_division=0),
                  'Recall': recall_score(y, t), 'Specificity': tn / (tn + fp), 'F1': f1_score(y, t),
                  'ROC-AUC': roc_auc_score(y, p), 'AUC %95 GA': f'[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]',
                  'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
tablo = pd.DataFrame(satir)
tablo.round(3).to_csv('sonuclar/metrik_tablosu.csv', index=False, encoding='utf-8-sig')
print('\n=== Metrik tablosu (merkez tıklama, eşik 0.5, kat dışı tahmin) ===')
print(tablo.drop(columns=['TN', 'FP', 'FN', 'TP']).round(3).to_string(index=False))

plt.figure(figsize=(7, 6))
for ad, p in modeller.items():
    fpr, tpr, _ = roc_curve(y, p)
    plt.plot(fpr, tpr, lw=2 if 'önerilen' in ad else 1.2, label=f'{ad} (AUC={roc_auc_score(y, p):.3f})')
plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
plt.xlabel('Yanlış pozitif oranı (1 - özgüllük)'); plt.ylabel('Doğru pozitif oranı (duyarlılık)')
plt.title('ROC eğrileri - ProstateX, 5 kat hasta bazlı CV'); plt.legend(fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig('sonuclar/roc_ortak.png', dpi=200); plt.close()

fig, ax = plt.subplots(2, 5, figsize=(16, 6.5))
assert len(tablo) <= 10
for a, (ad, r) in zip(ax.ravel(), tablo.iterrows()):
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    a.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm): a.text(j, i, int(v), ha='center', va='center', fontsize=12)
    a.set_title(r.Model, fontsize=8); a.set_xticks([0, 1], ['Tah. -', 'Tah. +']); a.set_yticks([0, 1], ['Ger. -', 'Ger. +'])
for a in ax.ravel()[len(tablo):]: a.axis('off')
plt.tight_layout(); plt.savefig('sonuclar/karisiklik_matrisleri.png', dpi=150); plt.close()

# ======================= 2) Kayma analizi (tüm seedler) =======================
mesafe = D[0]['mesafe']
KOL = {'CNN merkez': 'cnn_merkez', 'CNN standart artırma': 'cnn_artirma', 'CNN kaydırmalı': 'cnn_kaydirmali',
       'CNN kayd.+tutarlılık': 'cnn_tutarlilik', 'CNN merkez + TTA': 'cnn_merkez_tta',
       'CNN kaydırmalı + TTA': 'cnn_kaydirmali_tta', 'CNN önerilen (kayd.+tutarlılık+TTA)': 'cnn_tutarlilik_tta',
       'Radyomik RF merkez': 'rf_merkez', 'Radyomik RF kaydırmalı': 'rf_kaydirmali'}
KOL['Hibrit taban'] = 'hibrit_taban'; KOL['Hibrit önerilen'] = 'hibrit_onerilen'


def auc_mes(d, anahtar, ix=None):
    """Her mesafe için (aynı mesafedeki yönlerin ortalaması) AUC."""
    ix = np.arange(len(y)) if ix is None else ix
    return np.array([np.mean([hizli_auc(y[ix], d[anahtar][ix, j]) for j in np.where(mesafe == m)[0]]) for m in MES])


KOL['Hibrit kaydırmalı (CNN kayd. + RF kayd.)'] = 'hibrit_kaydirmali'

KARSI = [('CNN kaydırmalı', 'CNN merkez'),
         ('CNN kaydırmalı', 'CNN standart artırma'),
         ('CNN kayd.+tutarlılık', 'CNN kaydırmalı'),
         ('CNN önerilen (kayd.+tutarlılık+TTA)', 'CNN kayd.+tutarlılık'),
         ('CNN önerilen (kayd.+tutarlılık+TTA)', 'CNN merkez'),
         ('CNN merkez + TTA', 'CNN merkez'),
         ('Radyomik RF kaydırmalı', 'Radyomik RF merkez'),
         ('Hibrit kaydırmalı (CNN kayd. + RF kayd.)', 'Hibrit taban'),
         ('Hibrit önerilen', 'Hibrit taban'),
         ('Hibrit kaydırmalı (CNN kayd. + RF kayd.)', 'CNN kaydırmalı'),
         ('Radyomik RF merkez', 'CNN merkez')]
CIZ = ['CNN merkez', 'CNN standart artırma', 'CNN kaydırmalı', 'CNN önerilen (kayd.+tutarlılık+TTA)',
       'Radyomik RF merkez', 'Radyomik RF kaydırmalı', 'Hibrit taban', 'Hibrit kaydırmalı (CNN kayd. + RF kayd.)']


def kayma_analizi(D, on, baslik):
    for d in D:
        assert (d['y'] == y).all() and (d['grup'] == grup).all(), 'lezyon sırası uyuşmuyor'
        if 'hibrit_taban' not in d:
            d['hibrit_taban'] = (d['cnn_merkez'] + d['rf_merkez']) / 2
            d['hibrit_onerilen'] = (d['cnn_tutarlilik_tta'] + d['rf_kaydirmali']) / 2
            d['hibrit_kaydirmali'] = (d['cnn_kaydirmali'] + d['rf_kaydirmali']) / 2
    ka = pd.DataFrame({ad: np.mean([auc_mes(d, a) for d in D], 0) for ad, a in KOL.items()}, index=[f'{m} mm' for m in MES]).T
    ka_std = pd.DataFrame({ad: np.std([auc_mes(d, a) for d in D], 0) for ad, a in KOL.items()}, index=[f'{m} mm' for m in MES]).T
    ka.round(3).to_csv(f'sonuclar/{on}kayma_auc.csv', encoding='utf-8-sig')
    ka_std.round(3).to_csv(f'sonuclar/{on}kayma_auc_seed_std.csv', encoding='utf-8-sig')
    print(f'\n=== {baslik}: kayma altında ROC-AUC ({len(D)} seed ortalaması) ===')
    print(ka.round(3).to_string())

    plt.figure(figsize=(8, 5.5))
    for ad in CIZ:
        stil = '-' if 'CNN' in ad[:3] else ('--' if 'Radyomik' in ad else ':')
        plt.errorbar(MES, ka.loc[ad], yerr=ka_std.loc[ad], fmt='o' + stil, capsize=3,
                     lw=2.2 if 'kaydırmalı' in ad and 'Hibrit' in ad else 1.2, label=ad)
    plt.xlabel('Tıklama kayması (mm)'); plt.ylabel('ROC-AUC'); plt.xticks(MES)
    plt.title(f'{baslik} ({len(D)} seed, hata çubuğu = seedler arası std)', fontsize=10)
    plt.grid(alpha=0.3); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(f'sonuclar/{on}kayma_grafik.png', dpi=200); plt.close()

    # eşleştirilmiş hasta bazlı bootstrap: fark = A - B, seedler üzerinden ortalama
    bs = {c: [] for c in KARSI}
    for ix in hasta_bootstrap_indeks(grup):
        if not 0 < y[ix].sum() < len(ix): continue
        cache = {}
        for c in KARSI:
            for ad in c:
                if ad not in cache: cache[ad] = np.mean([auc_mes(d, KOL[ad], ix) for d in D], 0)
            bs[c].append(cache[c[0]] - cache[c[1]])
    test = []
    for (a, b_), v in bs.items():
        v = np.array(v); gozlenen = ka.loc[a].values - ka.loc[b_].values
        for i, m in enumerate(MES):
            lo, hi = np.percentile(v[:, i], [2.5, 97.5])
            p = 2 * min((v[:, i] <= 0).mean(), (v[:, i] >= 0).mean())
            test.append({'A': a, 'B': b_, 'mesafe_mm': m, 'fark_A_eksi_B': round(gozlenen[i], 3),
                         'GA_alt': round(lo, 3), 'GA_ust': round(hi, 3), 'p_bootstrap': round(max(p, 1 / B), 3),
                         'anlamli_0.05': bool(lo > 0 or hi < 0)})
    test = pd.DataFrame(test)
    test.to_csv(f'sonuclar/{on}kayma_testleri.csv', index=False, encoding='utf-8-sig')
    print(f'\n=== {baslik}: eşleştirilmiş hasta bazlı bootstrap (0, 6, 9, 12 mm) ===')
    print(test[test.mesafe_mm.isin([0, 6, 9, 12])].to_string(index=False))
    return ka


ka = kayma_analizi(D, '', '3B rastgele yönlü kayma')
D_duz = [dict(np.load(f)) for f in sorted(glob.glob('sonuclar/duzlem_deney_seed*.npz'))]
if D_duz:
    ka_duz = kayma_analizi(D_duz, 'duzlem_', 'Kesit hizalı (düzlem içi) kayma - kontrol')
    # iki senaryoyu karşılaştıran tek grafik
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for a, (t, tb) in zip(ax, [(ka, '3B rastgele yönlü kayma'), (ka_duz, 'Kesit hizalı kayma (kontrol)')]):
        for ad in ['CNN merkez', 'CNN kaydırmalı', 'Radyomik RF merkez', 'Radyomik RF kaydırmalı',
                   'Hibrit taban', 'Hibrit kaydırmalı (CNN kayd. + RF kayd.)']:
            a.plot(MES, t.loc[ad], 'o-' if 'kaydırmalı' in ad else 'o--', label=ad)
        a.set_title(tb); a.set_xlabel('Tıklama kayması (mm)'); a.set_xticks(MES); a.grid(alpha=0.3)
    ax[0].set_ylabel('ROC-AUC'); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig('sonuclar/senaryo_karsilastirma.png', dpi=200); plt.close()

# ======================= 3) Belirsizlik (TTA std) =======================
bel = []
for d in D:
    s, p = d['cnn_tutarlilik_std'], d['cnn_tutarlilik_tta']
    r = {f'ort_std_{m}mm': s[:, mesafe == m].mean() for m in MES}
    # Kötü tıklama (>=9 mm) ile doğru tıklamayı (0 mm) std ile ayırt edebiliyor mu?
    kotu = s[:, mesafe >= 9].ravel(); iyi = s[:, 0]
    r['kotu_tiklama_tespit_AUC'] = hizli_auc(np.r_[np.zeros(len(iyi)), np.ones(len(kotu))].astype(int), np.r_[iyi, kotu])
    # Seçici tahmin: en emin %80 ile AUC (tüm tıklamalar havuzlanarak)
    sv, pv, yv = s.ravel(), p.ravel(), np.repeat(y, s.shape[1])
    hata = np.abs(pv - yv)
    r['spearman_std_hata'] = spearmanr(sv, hata)[0]
    for oran in (1.0, 0.8, 0.6):
        kal = np.argsort(sv)[:int(len(sv) * oran)]
        r[f'AUC_en_emin_%{int(oran * 100)}'] = hizli_auc(yv[kal], pv[kal])
    bel.append(r)
bel = pd.DataFrame(bel, index=seeds)
bel.loc['ortalama'] = bel.mean()
bel.round(4).to_csv('sonuclar/belirsizlik.csv', encoding='utf-8-sig')
print('\n=== Belirsizlik (önerilen CNN, TTA std) ===')
print(bel.round(3).T.to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].bar([f'{m}' for m in MES], [bel.loc['ortalama', f'ort_std_{m}mm'] for m in MES], color='tab:purple')
ax[0].set_xlabel('Tıklama kayması (mm)'); ax[0].set_ylabel('Ortalama TTA std')
ax[0].set_title('TTA belirsizliği kaymayla ARTMIYOR\n(kötü noktayı yakalayamıyor -> yöntem başarısız)', fontsize=10)
oranlar = [1.0, 0.8, 0.6]
ax[1].plot([100, 80, 60], [bel.loc['ortalama', f'AUC_en_emin_%{int(o * 100)}'] for o in oranlar], 'o-')
ax[1].set_xlabel('Tahmin verilen vakaların oranı (%, en emin olanlar)'); ax[1].set_ylabel('ROC-AUC')
ax[1].invert_xaxis(); ax[1].set_ylim(0.5, 1.0); ax[1].grid(alpha=0.3)
ax[1].set_title('Seçici tahmin: en emin vakalarda AUC yalnız ~+0.016\n(ihmal edilebilir kazanç)', fontsize=10)
plt.tight_layout(); plt.savefig('sonuclar/belirsizlik.png', dpi=200); plt.close()
print('\nGrafikler ve tablolar sonuclar/ klasörüne yazıldı.')
