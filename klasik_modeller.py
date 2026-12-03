"""Radyomik özellikler üzerinde klasik makine öğrenmesi modelleri.

Ön işleme (hepsi pipeline içinde, yalnız eğitim katında öğrenilir -> veri sızıntısı yok):
  1) Eksik veri : sonsuz değerler NaN yapılır, medyan ile doldurulur
  2) Aykırı değer: IQR kuralı ile [Q1-1.5*IQR, Q3+1.5*IQR] aralığına kırpma (winsorize)
  3) Normalizasyon: StandardScaler (z-skor)
  4) Sınıf dengeleme: SMOTE (yalnız eğitim katına, imblearn pipeline sayesinde)
Modeller: Lojistik Regresyon, SVM, Karar Ağacı, Naive Bayes, Rastgele Orman
Değerlendirme: iç içe (nested) çapraz doğrulama
  dış 5 kat StratifiedGroupKFold (hasta bazlı) -> performans
  iç 5 kat GridSearchCV (ROC-AUC) -> hiperparametre
Çıktı: etiketler/klasik_oof.npz (her modelin kat dışı olasılıkları), sonuclar/klasik_parametreler.csv
"""
import os, warnings
# scikit-learn'ün "ileride kaldırılacak parametre" uyarılarını gizle (sonuçları etkilemez).
# Ortam değişkeni, GridSearch'ün paralel alt süreçlerine de geçsin diye.
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

os.makedirs('sonuclar', exist_ok=True)


class SonsuzToNaN(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = np.array(X, dtype=np.float64); X[~np.isfinite(X)] = np.nan; return X


class IQRKirpici(BaseEstimator, TransformerMixin):
    """Her özelliği eğitim katındaki [Q1-k*IQR, Q3+k*IQR] aralığına kırpar."""
    def __init__(self, k=1.5): self.k = k
    def fit(self, X, y=None):
        q1, q3 = np.percentile(X, 25, axis=0), np.percentile(X, 75, axis=0)
        self.alt_, self.ust_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
        return self
    def transform(self, X): return np.clip(X, self.alt_, self.ust_)


def on_isleme_adimlari(seed=42):
    return [('sonsuz', SonsuzToNaN()), ('eksik', SimpleImputer(strategy='median')),
            ('aykiri', IQRKirpici()), ('olcek', StandardScaler()),
            ('smote', SMOTE(random_state=seed))]


def rf_pipe(seed=42):
    """Kayma deneyi ve karar destek aracında kullanılan radyomik model."""
    return Pipeline(on_isleme_adimlari(seed) + [('clf', RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1))])


MODELLER = {
    'Lojistik Regresyon': (LogisticRegression(max_iter=5000), {'clf__C': [0.01, 0.1, 1, 10]}),
    'SVM (RBF)': (SVC(kernel='rbf', probability=True, random_state=42),
                  {'clf__C': [0.1, 1, 10], 'clf__gamma': ['scale', 0.01, 0.1]}),
    'Karar Ağacı': (DecisionTreeClassifier(random_state=42),
                    {'clf__max_depth': [3, 5, 7, None], 'clf__min_samples_leaf': [1, 5, 10]}),
    'Naive Bayes': (GaussianNB(), {'clf__var_smoothing': [1e-9, 1e-7, 1e-5, 1e-3]}),
    'Rastgele Orman': (RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                       {'clf__max_depth': [None, 5, 10], 'clf__min_samples_leaf': [1, 5]}),
}

if __name__ == '__main__':
    d = np.load('etiketler/radyomik_kayma.npz')
    X, y, grup, isim = d['F'][:, 0], d['y'], d['grup'], d['isim']

    # --- veri kalitesi raporu (bilgi amaçlı; asıl işlem pipeline içinde) ---
    Xn = np.where(np.isfinite(X), X, np.nan)
    eksik = pd.Series(np.isnan(Xn).sum(0), index=isim)
    q1, q3 = np.nanpercentile(Xn, 25, 0), np.nanpercentile(Xn, 75, 0)
    aykiri = ((Xn < q1 - 1.5 * (q3 - q1)) | (Xn > q3 + 1.5 * (q3 - q1))).sum(0)
    print(f'lezyon: {len(y)} | pozitif: {int(y.sum())} ({y.mean():.1%}) | özellik: {X.shape[1]}')
    print('Eksik değer içeren özellikler:', eksik[eksik > 0].to_dict())
    print(f'IQR dışı (aykırı) hücre sayısı: {int(aykiri.sum())} / {Xn.size}')
    pd.DataFrame({'ozellik': isim, 'eksik': eksik.values, 'aykiri': aykiri}).to_csv('sonuclar/veri_kalitesi.csv', index=False)

    dis = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = {ad: np.zeros(len(y)) for ad in MODELLER}
    kayit = []
    for kat, (tr, te) in enumerate(dis.split(X, y, grup), 1):
        for ad, (clf, izgara) in MODELLER.items():
            pipe = Pipeline(on_isleme_adimlari() + [('clf', clf)])
            ic = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=kat)
            gs = GridSearchCV(pipe, izgara, scoring='roc_auc', cv=ic, n_jobs=-1)
            gs.fit(X[tr], y[tr], groups=grup[tr])
            oof[ad][te] = gs.predict_proba(X[te])[:, 1]
            kayit.append({'kat': kat, 'model': ad, 'ic_auc': round(gs.best_score_, 3),
                          'dis_auc': round(roc_auc_score(y[te], oof[ad][te]), 3), **gs.best_params_})
        print(f'kat {kat} bitti', flush=True)

    pd.DataFrame(kayit).to_csv('sonuclar/klasik_parametreler.csv', index=False)
    np.savez('etiketler/klasik_oof.npz', y=y, grup=grup, **{ad: p for ad, p in oof.items()})
    print('\nKat dışı (OOF) ROC-AUC:')
    for ad, p in oof.items():
        print(f'  {ad:20s} {roc_auc_score(y, p):.3f}')
