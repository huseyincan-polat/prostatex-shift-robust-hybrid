"""Makale (rapor_makale/) için İngilizce etiketli şekiller üretir -> rapor_makale/figures/
Veriler: etiketler/klasik_oof.npz, sonuclar/deney_seed42.npz, sonuclar/*kayma_auc*.csv, sonuclar/kfs_auc.csv"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

OUT = 'rapor_makale/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
MES = [0, 3, 6, 9, 12]

k = np.load('etiketler/klasik_oof.npz'); d = np.load('sonuclar/deney_seed42.npz'); y = k['y']
M = {'Logistic Regression': k['Lojistik Regresyon'], 'SVM (RBF)': k['SVM (RBF)'], 'Decision Tree': k['Karar Ağacı'],
     'Naive Bayes': k['Naive Bayes'], 'Random Forest': k['Rastgele Orman'], 'CNN (baseline)': d['cnn_merkez'][:, 0],
     'Hybrid (baseline)': (d['cnn_merkez'][:, 0] + k['Rastgele Orman']) / 2,
     'Proposed shift-trained hybrid': (d['cnn_kaydirmali'][:, 0] + d['rf_kaydirmali'][:, 0]) / 2}

# Fig: ROC
plt.figure(figsize=(5.2, 4.6))
for ad, p in M.items():
    f, t, _ = roc_curve(y, p)
    plt.plot(f, t, lw=2.2 if 'Proposed' in ad else 1.1, label=f'{ad} (AUC={roc_auc_score(y, p):.3f})')
plt.plot([0, 1], [0, 1], 'k--', lw=0.7)
plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_roc.png', dpi=300); plt.close()

# Fig: confusion matrices
fig, ax = plt.subplots(2, 4, figsize=(9, 4.6))
for a, (ad, p) in zip(ax.ravel(), M.items()):
    cm = confusion_matrix(y, (p >= 0.5).astype(int))
    a.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha='center', va='center', fontsize=10)
    a.set_title(ad, fontsize=8); a.set_xticks([0, 1], ['Pred. 0', 'Pred. 1']); a.set_yticks([0, 1], ['True 0', 'True 1'])
plt.tight_layout(); plt.savefig(f'{OUT}/fig_confusion.png', dpi=300); plt.close()

# Fig: shift robustness (slice-aligned, 3 seeds)
TR = {'CNN merkez': 'CNN (center-trained)', 'CNN standart artırma': 'CNN (standard augmentation)',
      'CNN kaydırmalı': 'CNN (shift-trained)', 'Radyomik RF merkez': 'Radiomics RF (center-trained)',
      'Radyomik RF kaydırmalı': 'Radiomics RF (shift-trained)', 'Hibrit taban': 'Hybrid (baseline)',
      'Hibrit kaydırmalı (CNN kayd. + RF kayd.)': 'Proposed shift-trained hybrid'}


def shift_plot(csv, std_csv, fn, title):
    t = pd.read_csv(csv, encoding='utf-8-sig', index_col=0)
    s = pd.read_csv(std_csv, encoding='utf-8-sig', index_col=0) if std_csv else None
    plt.figure(figsize=(5.6, 4.0))
    for tr, en in TR.items():
        st = '-' if 'CNN' in en else ('--' if 'Radiomics' in en else ':')
        plt.errorbar(MES, t.loc[tr], yerr=None if s is None else s.loc[tr], fmt='o' + st, capsize=2,
                     lw=2.4 if 'Proposed' in en else 1.1, ms=4, label=en)
    plt.xlabel('Localization error (mm)'); plt.ylabel('ROC-AUC'); plt.xticks(MES); plt.grid(alpha=0.3)
    plt.title(title, fontsize=9); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(f'{OUT}/{fn}', dpi=300); plt.close()


shift_plot('sonuclar/duzlem_kayma_auc.csv', 'sonuclar/duzlem_kayma_auc_seed_std.csv', 'fig_shift.png',
           'Slice-aligned localization error (3 seeds, error bars = SD)')

# Fig: 3D vs slice-aligned scenario
a3 = pd.read_csv('sonuclar/kayma_auc.csv', encoding='utf-8-sig', index_col=0)
a2 = pd.read_csv('sonuclar/duzlem_kayma_auc.csv', encoding='utf-8-sig', index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, (t, tt) in zip(ax, [(a3, '(a) 3D random-direction shift'), (a2, '(b) Slice-aligned shift')]):
    for tr in ['CNN merkez', 'CNN kaydırmalı', 'Radyomik RF merkez', 'Radyomik RF kaydırmalı']:
        a.plot(MES, t.loc[tr], 'o-' if 'kaydırmalı' in tr else 'o--', ms=4, label=TR[tr])
    a.set_title(tt, fontsize=9); a.set_xlabel('Localization error (mm)'); a.set_xticks(MES); a.grid(alpha=0.3)
ax[0].set_ylabel('ROC-AUC'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_scenario.png', dpi=300); plt.close()

# Fig: decision support tool example
from arac import Arac, TTA_OFSET
a = Arac(); f = pd.read_csv('etiketler/etiketler_birlesik.csv'); f['id'] = f['ProxID'] + '_f' + f['fid'].astype(int).astype(str)
r0 = f[f.id == 'ProstateX-0015_f1'].iloc[0]; t2, adc = a.goruntu_yukle(r0.ProxID)
m = np.array([float(v) for v in r0['pos'].split()]); dm = np.array(t2.GetDirection()).reshape(3, 3)
fig, ax = plt.subplots(2, 3, figsize=(8, 5.2))
for row, (lab, kk) in enumerate([('correct click', np.zeros(3)), ('click shifted 9 mm', dm @ np.array([9.0, 0, 0]))]):
    res = a.degerlendir(t2, adc, (m + kk).tolist()); x = res['kirpma']
    ax[row, 0].imshow(x[3], cmap='gray'); ax[row, 1].imshow(x[10], cmap='gray')
    for c in ax[row, :2]:
        c.plot(38, 38, 'r+', ms=10, mew=1.5); c.axis('off')
    ax[row, 0].set_title(f'T2 ({lab})', fontsize=8); ax[row, 1].set_title('ADC', fontsize=8)
    im = ax[row, 2].imshow(res['izgara'], vmin=0, vmax=1, cmap='RdYlGn_r')
    for (i, j), v in np.ndenumerate(res['izgara']): ax[row, 2].text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
    ax[row, 2].set_xticks([]); ax[row, 2].set_yticks([])
    ax[row, 2].set_title(f"CNN map (3 mm grid) | hybrid p={res['olasilik_hibrit']:.2f}", fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_tool.png', dpi=300); plt.close()
print('figures ->', OUT, sorted(os.listdir(OUT)))
