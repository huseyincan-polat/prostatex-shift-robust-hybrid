from yollar import VERI_KOK
import os
import numpy as np
import pandas as pd
import SimpleITK as sitk

NIFTI = VERI_KOK + '/nifti'
CIKTI = VERI_KOK + '/patch_shift'
os.makedirs(CIKTI, exist_ok=True)

SIZE = (64, 64, 7)
SPACING = (0.5, 0.5, 3.0)
MESAFE = [3, 6, 9, 12]   # mm
YON = 2                  # her mesafede rastgele 2 yön
rng = np.random.default_rng(7)

f = pd.read_csv('etiketler/etiketler_birlesik.csv')
f['xyz'] = f['pos'].apply(lambda s: [float(x) for x in str(s).split()] if len(str(s).split()) == 3 else None)
f = f[f['xyz'].notna()]
f['id'] = f['ProxID'] + '_f' + f['fid'].astype(int).astype(str)
liste = set(pd.read_csv('etiketler/lezyonlar.csv')['id'])
f = f[f['id'].isin(liste)]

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

sayac = 0
for pid, g in f.groupby('ProxID'):
    t2 = sitk.ReadImage(f'{NIFTI}/{pid}_T2.nii.gz')
    adc = sitk.ReadImage(f'{NIFTI}/{pid}_ADC.nii.gz')
    d = np.array(t2.GetDirection()).reshape(3, 3)
    for _, r in g.iterrows():
        m = np.array(r['xyz'])
        kaymalar, mesafeler = [np.zeros(3)], [0]
        for mes in MESAFE:
            for _ in range(YON):
                u = rng.normal(size=3); u /= np.linalg.norm(u)
                kaymalar.append(mes * u); mesafeler.append(mes)
        a_list, b_list = [], []
        for k in kaymalar:
            ref = referans(t2, (m + d @ k).tolist())
            a_list.append(sitk.GetArrayFromImage(ornekle(t2, ref)))
            b_list.append(sitk.GetArrayFromImage(ornekle(adc, ref)))
        np.savez_compressed(f"{CIKTI}/{r['id']}.npz",
                            t2=np.stack(a_list).astype(np.float16),
                            adc=np.stack(b_list).astype(np.float16),
                            mesafe=np.array(mesafeler),
                            y=int(r['ClinSig'] in (True, 'True', 'TRUE', 1)))
        sayac += 1
print('kaydedilen lezyon:', sayac)