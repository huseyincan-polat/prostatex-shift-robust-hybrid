"""YENİ ALGORİTMA: Konum-Farkında Stacking (KFS)

Gözlem (deneylerimizden): lezyon noktası kaydığında radyomik model çöker, CNN görece dayanıklı kalır.
Bu yüzden iki modelin SABİT ortalaması (hibrit) yerine, her vaka için "nokta ne kadar güvenilir?"
sinyallerine bakarak ağırlıkları DİNAMİK belirleyen bir meta-öğrenici (lojistik regresyon) kullanılır.

Girdiler (her lezyon x tıklama için, hepsi kat dışı/OOF):
  z_c = logit(p_CNN), z_r = logit(p_RF)                -> taban modellerin kararları
  s   = nokta denetçisi puanı (nokta merkezden uzak mı?) -> konum güvenilirliği
  u   = CNN'in 3x3 TTA std'si                           -> yerel kararsızlık
  d   = |p_CNN - p_RF|                                  -> modeller arası uyuşmazlık
  etkileşimler: s*z_c, s*z_r, d*z_c, d*z_r              -> "nokta şüpheliyse hangi modele güven" öğrenilir
Karşılaştırma:
  Ortalama hibrit      : p = (p_CNN + p_RF) / 2
  Klasik stacking      : LR([z_c, z_r])            (konum bilgisi yok)
  KFS (önerilen)       : LR([z_c, z_r, s, u, d, etkileşimler])
Değerlendirme: deney.py ile AYNI dış katlar (her seed), kesit hizalı senaryo, 3 seed, hasta bazlı eşleştirilmiş bootstrap.
Not: Meta-öğrenici, taban modellerin kat dışı tahminleriyle eğitilir (standart stacking). Taban modeller iç içe
yeniden eğitilmediği için hafif iyimser bir yanlılık olabilir; meta-öğrenici 10 parametreli olduğundan etkisi küçüktür.

Çıktı: sonuclar/kfs_auc.csv, kfs_testleri.csv, kfs_katsayilar.csv, kfs_grafik.png ; model/kfs_meta.joblib
"""
import glob, os
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

MES = [0, 3, 6, 9, 12]
B = int(os.environ.get('B', 1000))
rng = np.random.default_rng(0)
EPS = 1e-4
OZELLIK_ADI = ['z_cnn', 'z_rf', 's_denetci', 'u_tta_std', 'd_uyusmazlik', 's*z_cnn', 's*z_rf', 'd*z_cnn', 'd*z_rf']


def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))


def ozellikler(p_c, p_r, s, u, tam=True):
    zc, zr = logit(p_c), logit(p_r)
    if not tam: return np.stack([zc, zr], -1)
    d = np.abs(p_c - p_r)
    return np.stack([zc, zr, s, u, d, s * zc, s * zr, d * zc, d * zr], -1)


def meta(): return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def hizli_auc(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


if __name__ == '__main__':
    den = np.load('sonuclar/duzlem_nokta_denetci_S.npz')
    D = [dict(np.load(f)) for f in sorted(glob.glob('sonuclar/duzlem_deney_seed*.npz'))]
    y, grup, mesafe = D[0]['y'], D[0]['grup'], D[0]['mesafe']
    assert (den['ids'] == D[0]['ids']).all(), 'lezyon sırası uyuşmuyor'
    S = den['S']; N, K = S.shape
    print(f'lezyon {N} | tıklama {K} | seed {len(D)}')

    katsayi = []
    for d in D:
        pc, pr, u = d['cnn_kaydirmali'], d['rf_kaydirmali'], d['cnn_kaydirmali_std']
        d['ortalama'] = (pc + pr) / 2
        d['stack'] = np.zeros((N, K)); d['kfs'] = np.zeros((N, K))
        Ft, Fk = ozellikler(pc, pr, S, u, tam=True), ozellikler(pc, pr, S, u, tam=False)
        for kat in np.unique(d['kat']):
            tr, te = np.where(d['kat'] != kat)[0], np.where(d['kat'] == kat)[0]
            ytr = np.repeat(y[tr], K)
            m1 = meta().fit(Fk[tr].reshape(-1, Fk.shape[-1]), ytr)
            m2 = meta().fit(Ft[tr].reshape(-1, Ft.shape[-1]), ytr)
            d['stack'][te] = m1.predict_proba(Fk[te].reshape(-1, Fk.shape[-1]))[:, 1].reshape(len(te), K)
            d['kfs'][te] = m2.predict_proba(Ft[te].reshape(-1, Ft.shape[-1]))[:, 1].reshape(len(te), K)
        # yorumlama için tüm veriyle (standartlaştırılmış) katsayılar
        mt = meta().fit(Ft.reshape(-1, Ft.shape[-1]), np.repeat(y, K))
        katsayi.append(mt[-1].coef_[0])

    KOL = {'CNN kaydırmalı': 'cnn_kaydirmali', 'Radyomik RF kaydırmalı': 'rf_kaydirmali',
           'Ortalama hibrit': 'ortalama', 'Klasik stacking': 'stack', 'KFS (önerilen)': 'kfs'}

    def auc_mes(d, k, ix=None):
        ix = np.arange(N) if ix is None else ix
        return np.array([np.mean([hizli_auc(y[ix], d[k][ix, j]) for j in np.where(mesafe == m)[0]]) for m in MES])

    tab = pd.DataFrame({ad: np.mean([auc_mes(d, k) for d in D], 0) for ad, k in KOL.items()}, index=[f'{m} mm' for m in MES]).T
    tab.round(3).to_csv('sonuclar/kfs_auc.csv', encoding='utf-8-sig')
    print('\n=== Kesit hizalı kayma altında ROC-AUC (3 seed ortalaması) ===')
    print(tab.round(3).to_string())

    KARSI = [('KFS (önerilen)', 'Ortalama hibrit'), ('KFS (önerilen)', 'Klasik stacking'), ('Klasik stacking', 'Ortalama hibrit')]
    hastalar = np.unique(grup); by = {h: np.where(grup == h)[0] for h in hastalar}
    bs = {c: [] for c in KARSI}
    for _ in range(B):
        ix = np.concatenate([by[h] for h in rng.choice(hastalar, len(hastalar))])
        if not 0 < y[ix].sum() < len(ix): continue
        c = {ad: np.mean([auc_mes(d, KOL[ad], ix) for d in D], 0) for ad in {a for p in KARSI for a in p}}
        for a, b in KARSI: bs[(a, b)].append(c[a] - c[b])
    test = []
    for (a, b), v in bs.items():
        v = np.array(v)
        for i, m in enumerate(MES):
            lo, hi = np.percentile(v[:, i], [2.5, 97.5]); p = 2 * min((v[:, i] <= 0).mean(), (v[:, i] >= 0).mean())
            test.append({'A': a, 'B': b, 'mesafe_mm': m, 'fark': round(tab.loc[a].iloc[i] - tab.loc[b].iloc[i], 3),
                         'GA_alt': round(lo, 3), 'GA_ust': round(hi, 3), 'p_bootstrap': round(max(p, 1 / B), 3),
                         'anlamli_0.05': bool(lo > 0 or hi < 0)})
    test = pd.DataFrame(test); test.to_csv('sonuclar/kfs_testleri.csv', index=False, encoding='utf-8-sig')
    print('\n=== Eşleştirilmiş hasta bazlı bootstrap ===')
    print(test.to_string(index=False))

    kt = pd.DataFrame(katsayi, columns=OZELLIK_ADI); kt.loc['ortalama'] = kt.mean()
    kt.round(3).to_csv('sonuclar/kfs_katsayilar.csv', encoding='utf-8-sig')
    print('\n=== KFS meta-öğrenici katsayıları (standartlaştırılmış; yorum: + kanser yönünde) ===')
    print(kt.loc['ortalama'].round(3).to_string())

    plt.figure(figsize=(7.5, 5))
    for ad, st in zip(KOL, [':', ':', '--', '-.', '-']):
        plt.plot(MES, tab.loc[ad], 'o' + st, lw=2.4 if 'KFS' in ad else 1.3, label=ad)
    plt.xlabel('Tıklama kayması (mm)'); plt.ylabel('ROC-AUC'); plt.xticks(MES); plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.title('Konum-Farkında Stacking (KFS) — kesit hizalı kayma, 3 seed', fontsize=10)
    plt.tight_layout(); plt.savefig('sonuclar/kfs_grafik.png', dpi=200); plt.close()

    # araç için son meta-öğrenici: tüm seedlerin OOF tahminleriyle
    Fall = np.concatenate([ozellikler(d['cnn_kaydirmali'], d['rf_kaydirmali'], S, d['cnn_kaydirmali_std']).reshape(-1, 9) for d in D])
    os.makedirs('model', exist_ok=True)
    joblib.dump(meta().fit(Fall, np.tile(np.repeat(y, K), len(D))), 'model/kfs_meta.joblib')
    print('\nkaydedildi: model/kfs_meta.joblib, sonuclar/kfs_*.csv, sonuclar/kfs_grafik.png')
