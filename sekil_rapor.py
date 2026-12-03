"""Uzun rapor (rapor_tez/) için ek İngilizce şekiller -> rapor_tez/figures/
Hepsi projenin gerçek sonuç dosyalarından üretilir."""
import os, shutil, warnings, json
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from yollar import VERI_KOK

OUT = 'rapor_tez/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
MES = [0, 3, 6, 9, 12]
for f in os.listdir('rapor_makale/figures'): shutil.copy2(f'rapor_makale/figures/{f}', f'{OUT}/{f}')

# ---------- 1) veri dağılımı ----------
d = np.load('sonuclar/duzlem_deney_seed42.npz'); y = d['y']
L = pd.read_csv('etiketler/lezyonlar.csv').drop_duplicates('id', keep='last')[['id', 'zone']]
t = pd.DataFrame({'id': d['ids'], 'y': y}).merge(L, on='id')
z = t.groupby('zone').y.agg(['count', 'sum']).reindex(['PZ', 'TZ', 'AS', 'SV'])
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2), gridspec_kw={'width_ratios': [2, 1]})
ax[0].bar(z.index, z['count'] - z['sum'], color='#7fa7d6', label='Not significant')
ax[0].bar(z.index, z['sum'], bottom=z['count'] - z['sum'], color='#d6604d', label='Clinically significant')
for i, (c, s) in enumerate(zip(z['count'], z['sum'])): ax[0].text(i, c + 4, f'{s}/{c}', ha='center', fontsize=8)
ax[0].set_ylabel('Number of lesions'); ax[0].set_xlabel('Prostate zone'); ax[0].legend(fontsize=8); ax[0].set_ylim(0, 330)
ax[1].pie([389, 115], labels=['Not significant\n389 (77.2%)', 'Significant\n115 (22.8%)'], colors=['#7fa7d6', '#d6604d'],
          startangle=90, wedgeprops={'edgecolor': 'w'}, textprops={'fontsize': 8})
ax[1].set_title('Class balance', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_data_dist.png', dpi=300); plt.close()

# ---------- 2) kayma örnekleri (kesit hizalı) ----------
v = np.load(f'{VERI_KOK}/patch_duzlem/ProstateX-0015_f1.npz'); mes = v['mesafe']
sec = [0, 1, 3, 5, 7]
fig, ax = plt.subplots(2, 5, figsize=(9, 3.9))
for c, k in enumerate(sec):
    for r, (key, nm) in enumerate([('t2', 'T2W'), ('adc', 'ADC')]):
        im = v[key][k, 3, 6:70, 6:70].astype(float)
        ax[r, c].imshow(im, cmap='gray'); ax[r, c].plot(31.5, 31.5, 'r+', ms=9, mew=1.4)
        # gerçek lezyon merkezi bu kırpmada nerede?
        kk = v['kayma'][k]; ax[r, c].plot(31.5 - kk[0] / 0.5, 31.5 - kk[1] / 0.5, 'yo', mfc='none', ms=9, mew=1.2)
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0: ax[r, c].set_title(f'{mes[k]} mm', fontsize=9)
        if c == 0: ax[r, c].set_ylabel(nm)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_shift_examples.png', dpi=300); plt.close()

# ---------- 3) radyomik özellik önemi (kat dışı permütasyon önemi) ----------
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from klasik_modeller import rf_pipe
R = np.load('etiketler/radyomik_kayma.npz'); F, isim, yy, gg = R['F'][:, 0], R['isim'], R['y'], R['grup']
imp = []
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(F, yy, gg):
    m = rf_pipe(42).fit(F[tr], yy[tr])
    imp.append(permutation_importance(m, F[te], yy[te], scoring='roc_auc', n_repeats=20, random_state=0).importances_mean)
imp = pd.Series(np.mean(imp, 0), index=isim).sort_values()
imp.to_csv('sonuclar/radyomik_permutasyon_onemi.csv')
top = imp.tail(12)
plt.figure(figsize=(5.8, 3.8))
plt.barh([s.replace('_', ' ') for s in top.index], top.values, color=['#d6604d' if s.startswith('adc') else '#4c72b0' for s in top.index])
plt.xlabel('Mean decrease in ROC-AUC (permutation, out-of-fold)'); plt.grid(axis='x', alpha=0.3)
plt.title('Most important radiomic features (red: ADC, blue: T2W)', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_feature_importance.png', dpi=300); plt.close()

# ---------- 4) CNN oklüzyon duyarlılık haritaları ----------
from ortak import cnn_model, hazirla, merkez
ay = json.load(open('model/ayar.json', encoding='utf-8')); ms = [tuple(x) for x in ay['norm']]
net = cnn_model(); net.load_state_dict(torch.load('model/cnn_kaydirmali.pt')); net.eval()
ornek = [('ProstateX-0015_f1', 'significant'), ('ProstateX-0078_f1', 'significant'), ('ProstateX-0066_f1', 'not significant')]
fig, ax = plt.subplots(2, 3, figsize=(8, 5.3))
for c, (lid, lab) in enumerate(ornek):
    v = np.load(f'{VERI_KOK}/patch_tta/{lid}.npz')
    x = np.concatenate([v['t2'][0], v['adc'][0]]).astype(np.float32)[None]
    x64 = merkez(x); xt = hazirla(x64, ms)
    with torch.no_grad(): p0 = torch.sigmoid(net(xt)).item()
    H = np.zeros((64, 64)); C = np.zeros((64, 64)); P, S = 12, 4
    batch, pos = [], []
    for i in range(0, 64 - P + 1, S):
        for j in range(0, 64 - P + 1, S):
            xx = xt.clone(); xx[:, :, i:i + P, j:j + P] = 0; batch.append(xx); pos.append((i, j))
    with torch.no_grad(): pr = torch.sigmoid(net(torch.cat(batch))).squeeze(1).numpy()
    for (i, j), q in zip(pos, pr): H[i:i + P, j:j + P] += p0 - q; C[i:i + P, j:j + P] += 1
    H = H / np.maximum(C, 1)
    ax[0, c].imshow(x64[0, 3], cmap='gray'); ax[0, c].set_title(f'{lid.split("_")[0]} ({lab})\nCNN p = {p0:.2f}', fontsize=8)
    ax[1, c].imshow(x64[0, 3], cmap='gray'); h = ax[1, c].imshow(H, cmap='jet', alpha=0.45, vmin=0, vmax=max(H.max(), 1e-3))
    for a in ax[:, c]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel('T2W (middle slice)'); ax[1, 0].set_ylabel('Occlusion sensitivity')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_occlusion.png', dpi=300); plt.close()

# ---------- 5) belirsizlik (TTA std) ----------
bel = pd.read_csv('sonuclar/belirsizlik.csv', index_col=0, encoding='utf-8-sig')
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
ax[0].bar([str(m) for m in MES], [bel.loc['ortalama', f'ort_std_{m}mm'] for m in MES], color='#8172b3')
ax[0].set_xlabel('Localization error (mm)'); ax[0].set_ylabel('Mean TTA standard deviation'); ax[0].set_title('(a) TTA uncertainty does not grow with error', fontsize=9)
ax[1].plot([100, 80, 60], [bel.loc['ortalama', f'AUC_en_emin_%{o}'] for o in (100, 80, 60)], 'o-')
ax[1].set_ylim(0.5, 1.0); ax[1].invert_xaxis(); ax[1].grid(alpha=0.3)
ax[1].set_xlabel('Share of most confident cases kept (%)'); ax[1].set_ylabel('ROC-AUC'); ax[1].set_title('(b) Selective prediction', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_uncertainty.png', dpi=300); plt.close()

# ---------- 6) nokta denetçisi: kısayol ----------
a3 = pd.read_csv('sonuclar/nokta_denetci.csv'); a2 = pd.read_csv('sonuclar/duzlem_nokta_denetci.csv')
plt.figure(figsize=(5.4, 3.3))
plt.plot(MES, a3[[f'{m} mm' for m in MES]].values[0], 'o--', label=f'Trained with 3D shifts (AUC$_{{\\geq 9mm}}$={a3.tespit_AUC_9mm_ustu[0]:.2f})')
plt.plot(MES, a2[[f'{m} mm' for m in MES]].values[0], 'o-', label=f'Trained with slice-aligned shifts (AUC$_{{\\geq 9mm}}$={a2.tespit_AUC_9mm_ustu[0]:.2f})')
plt.xlabel('Localization error (mm)'); plt.ylabel('Mean "off-centre" score'); plt.xticks(MES); plt.grid(alpha=0.3); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_checker.png', dpi=300); plt.close()

# ---------- 7) stacking karşılaştırması ----------
k = pd.read_csv('sonuclar/kfs_auc.csv', encoding='utf-8-sig', index_col=0)
EN = {'CNN kaydırmalı': 'CNN (shift-trained)', 'Radyomik RF kaydırmalı': 'Radiomics RF (shift-trained)',
      'Ortalama hibrit': 'Proposed hybrid (averaging)', 'Klasik stacking': 'Classical stacking', 'KFS (önerilen)': 'Location-aware stacking'}
plt.figure(figsize=(5.6, 3.6))
for tr, st in zip(EN, [':', ':', '-', '-.', '--']):
    plt.plot(MES, k.loc[tr], 'o' + st, ms=4, lw=2.2 if 'averaging' in EN[tr] else 1.2, label=EN[tr])
plt.xlabel('Localization error (mm)'); plt.ylabel('ROC-AUC'); plt.xticks(MES); plt.grid(alpha=0.3); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_stacking.png', dpi=300); plt.close()

# ---------- 8) klasik modeller: iç ve dış CV ----------
p = pd.read_csv('sonuclar/klasik_parametreler.csv')
TRM = {'Lojistik Regresyon': 'Logistic Reg.', 'SVM (RBF)': 'SVM (RBF)', 'Karar Ağacı': 'Decision Tree', 'Naive Bayes': 'Naive Bayes', 'Rastgele Orman': 'Random Forest'}
g = p.groupby('model')[['ic_auc', 'dis_auc']].agg(['mean', 'std']).reindex(list(TRM))
xs = np.arange(len(TRM)); w = 0.38
plt.figure(figsize=(6.2, 3.3))
plt.bar(xs - w / 2, g[('ic_auc', 'mean')], w, yerr=g[('ic_auc', 'std')], capsize=3, label='Inner CV (model selection)', color='#a6bddb')
plt.bar(xs + w / 2, g[('dis_auc', 'mean')], w, yerr=g[('dis_auc', 'std')], capsize=3, label='Outer CV (test folds)', color='#3690c0')
plt.xticks(xs, TRM.values()); plt.ylim(0.5, 0.85); plt.ylabel('ROC-AUC'); plt.legend(fontsize=8); plt.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_nested_cv.png', dpi=300); plt.close()
print('figures:', sorted(os.listdir(OUT)))
print('top radiomic features:\n', imp.tail(6).round(4).to_string())
