from yollar import VERI_KOK
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

PATCH = VERI_KOK + '/patch'
liste = pd.read_csv('etiketler/lezyonlar.csv')

# lezyon merkezli 6 mm yarıçaplı küre (gerçek lezyon maskesi değil)
z, y, x = np.meshgrid(np.arange(7), np.arange(64), np.arange(64), indexing='ij')
d = np.sqrt(((x - 31.5) * 0.5) ** 2 + ((y - 31.5) * 0.5) ** 2 + ((z - 3) * 3.0) ** 2)
maske = d <= 6

def ozellikler(arr, ad):
    v = arr[maske]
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

satirlar = []
for _, r in liste.iterrows():
    v = np.load(f"{PATCH}/{r['id']}.npz")
    t2 = (v['t2'] - v['t2'].mean()) / (v['t2'].std() + 1e-6)
    adc = v['adc']
    s = {'id': r['id'], 'ProxID': r['ProxID'], 'zone': r['zone'], 'y': r['y']}
    s.update(ozellikler(t2, 't2'))
    s.update(ozellikler(adc, 'adc'))
    satirlar.append(s)

df = pd.DataFrame(satirlar).fillna(0)
df.to_csv('etiketler/radyomik.csv', index=False)
ozel = [c for c in df.columns if c.startswith(('t2_', 'adc_'))]
print('lezyon:', len(df), '| özellik:', len(ozel), '| pozitif:', int(df['y'].sum()))

X, yy, grup = df[ozel].values, df['y'].values, df['ProxID'].values
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
modeller = {
    'Lojistik regresyon': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
    'Rastgele orman': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42),
}
for ad, m in modeller.items():
    auc = []
    for tr, te in cv.split(X, yy, grup):
        m.fit(X[tr], yy[tr])
        auc.append(roc_auc_score(yy[te], m.predict_proba(X[te])[:, 1]))
    print(f'{ad}: AUC = {np.mean(auc):.3f} +/- {np.std(auc):.3f}')