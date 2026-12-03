from yollar import VERI_KOK
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

f = pd.read_csv('etiketler/etiketler_birlesik.csv')
f['xyz'] = f['pos'].apply(lambda s: [float(x) for x in str(s).split()] if len(str(s).split()) == 3 else None)
f = f[f['xyz'].notna()]
sec = pd.concat([f[f.zone == z].head(2) for z in ['PZ', 'TZ', 'AS']])

fig, ax = plt.subplots(2, len(sec), figsize=(2.6 * len(sec), 6))
for j, (_, r) in enumerate(sec.iterrows()):
    for i, mod in enumerate(['T2', 'ADC']):
        yol = f"{VERI_KOK}/nifti/{r['ProxID']}_{mod}.nii.gz"
        im = sitk.ReadImage(yol)
        idx = im.TransformPhysicalPointToContinuousIndex(r['xyz'])
        z = int(round(min(max(idx[2], 0), im.GetSize()[2] - 1)))
        a = sitk.GetArrayFromImage(im)[z]
        ax[i, j].imshow(a, cmap='gray')
        ax[i, j].plot(idx[0], idx[1], 'r+', markersize=14, markeredgewidth=2)
        ax[i, j].set_title(f"{r['ProxID'][-4:]} {r['zone']} {r['ClinSig']}" if i == 0 else mod, fontsize=7)
        ax[i, j].axis('off')
plt.tight_layout()
plt.savefig(VERI_KOK + '/kontrol2.png', dpi=110)
print('kaydedildi')