"""Her lezyon için kaydırılmış "tıklama" noktalarında GENİŞ kırpmalar üretir.

cnn_kayma.py ile aynı rastgele kaymaları (rng seed 7, aynı sıra) kullanır; tek fark
kırpmanın düzlem içinde 76x76 olmasıdır. Böylece 64x64 merkez alt kırpma
patch_shift ile birebir aynı olur ve +-6 piksel (= +-3 mm) kaydırılmış alt kırpmalar
test anında kaydırma topluluğu (TTA) için yeniden örneklemesiz elde edilir.

--duzlem: KONTROL senaryosu. Kayma yalnız kesit düzleminde (z = 0) yapılır; böylece kırpmalar
kesitlerle hizalı kalır ve kesitler arası ara değerleme (bulanıklık) kayma ile karışmaz.
Çıktı klasörü <VERI_KOK>/patch_duzlem.

Çıktı: <VERI_KOK>/patch_tta/<id>.npz
  t2, adc : (9 tıklama, 7 kesit, 76, 76) float16
  mesafe  : (9,)   gerçek merkezden kayma (mm)
  kayma   : (9, 3) görüntü eksenlerinde kayma vektörü (mm)
  y       : klinik anlamlılık etiketi
"""
from yollar import VERI_KOK
import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from ortak import senaryo, TTA_KLASOR, DUZLEM_KLASOR

NIFTI = VERI_KOK + '/nifti'
DUZLEM = senaryo() == 'duzlem'
CIKTI = DUZLEM_KLASOR if DUZLEM else TTA_KLASOR
os.makedirs(CIKTI, exist_ok=True)

SIZE = (76, 76, 7)
SPACING = (0.5, 0.5, 3.0)
MESAFE = [3, 6, 9, 12]
YON = 2
rng = np.random.default_rng(7)   # cnn_kayma.py ile aynı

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
                u = rng.normal(size=3)
                if DUZLEM: u[2] = 0.0          # görüntü z ekseninde kayma yok -> kesit hizalı
                u /= np.linalg.norm(u)
                kaymalar.append(mes * u); mesafeler.append(mes)
        a_list, b_list = [], []
        for k in kaymalar:
            ref = referans(t2, (m + d @ k).tolist())
            a_list.append(sitk.GetArrayFromImage(ornekle(t2, ref)))
            b_list.append(sitk.GetArrayFromImage(ornekle(adc, ref)))
        np.savez_compressed(f"{CIKTI}/{r['id']}.npz",
                            t2=np.stack(a_list).astype(np.float16),
                            adc=np.stack(b_list).astype(np.float16),
                            mesafe=np.array(mesafeler), kayma=np.stack(kaymalar),
                            y=int(r['ClinSig'] in (True, 'True', 'TRUE', 1)))
        sayac += 1
print('kaydedilen lezyon:', sayac)
