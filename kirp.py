from yollar import VERI_KOK
import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NIFTI = VERI_KOK + '/nifti'
CIKTI = VERI_KOK + '/patch'
os.makedirs(CIKTI, exist_ok=True)

SIZE = (64, 64, 7)          # piksel (x, y, kesit)
SPACING = (0.5, 0.5, 3.0)   # mm -> 32 x 32 x 21 mm

f = pd.read_csv('etiketler/etiketler_birlesik.csv')
f['y'] = f['ClinSig'].astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0})

def koordinat(s):
    p = str(s).split()
    if len(p) != 3:
        return None
    try:
        return [float(x) for x in p]
    except ValueError:
        return None

f['xyz'] = f['pos'].apply(koordinat)
print('toplam lezyon:', len(f), '| geçerli koordinat:', int(f['xyz'].notna().sum()))
f = f[f['xyz'].notna()]

def referans(t2, merkez):
    d = np.array(t2.GetDirection()).reshape(3, 3)
    off = (np.array(SIZE) - 1) / 2 * np.array(SPACING)
    origin = np.array(merkez) - d @ off
    ref = sitk.Image(list(SIZE), sitk.sitkFloat32)
    ref.SetSpacing(SPACING)
    ref.SetDirection(t2.GetDirection())
    ref.SetOrigin(origin.tolist())
    return ref

def ornekle(img, ref):
    return sitk.Resample(img, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)

kayit, atlanan, onizleme = [], [], []
for pid, g in f.groupby('ProxID'):
    t2_yol = f'{NIFTI}/{pid}_T2.nii.gz'
    adc_yol = f'{NIFTI}/{pid}_ADC.nii.gz'
    if not (os.path.exists(t2_yol) and os.path.exists(adc_yol)):
        atlanan.append((pid, 'T2/ADC yok')); continue
    t2 = sitk.ReadImage(t2_yol)
    adc = sitk.ReadImage(adc_yol)
    for _, r in g.iterrows():
        m = r['xyz']
        idx = t2.TransformPhysicalPointToContinuousIndex(m)
        if not all(-0.5 <= i < s for i, s in zip(idx, t2.GetSize())):
            atlanan.append((pid, 'merkez T2 dışında')); continue
        ref = referans(t2, m)
        a = sitk.GetArrayFromImage(ornekle(t2, ref))    # (z, y, x)
        b = sitk.GetArrayFromImage(ornekle(adc, ref))
        ad = f"{pid}_f{int(r['fid'])}"
        np.savez_compressed(f'{CIKTI}/{ad}.npz', t2=a, adc=b, y=int(r['y']))
        kayit.append(dict(id=ad, ProxID=pid, fid=int(r['fid']), zone=r['zone'], y=int(r['y'])))
        if len(onizleme) < 8:
            onizleme.append((ad, int(r['y']), a, b))

pd.DataFrame(kayit).to_csv('etiketler/lezyonlar.csv', index=False)
print('kaydedilen lezyon:', len(kayit), '| atlanan:', len(atlanan))
for x in atlanan[:10]: print(x)

fig, ax = plt.subplots(2, len(onizleme), figsize=(2.2 * len(onizleme), 5))
for j, (ad, y, a, b) in enumerate(onizleme):
    ax[0, j].imshow(a[3], cmap='gray'); ax[0, j].set_title(f'{ad[-9:]} y={y}', fontsize=7)
    ax[1, j].imshow(b[3], cmap='gray')
    ax[0, j].axis('off'); ax[1, j].axis('off')
plt.tight_layout(); plt.savefig(VERI_KOK + '/kontrol.png', dpi=120)
print(f'kontrol görseli: {VERI_KOK}/kontrol.png')