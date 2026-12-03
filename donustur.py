from yollar import VERI_KOK
import os, glob
import pandas as pd
import SimpleITK as sitk

sec = pd.read_csv('etiketler/secilen_seriler.csv')
KOK = VERI_KOK + '/dicom/prostatex'
CIKTI = VERI_KOK + '/nifti'
os.makedirs(CIKTI, exist_ok=True)

def tur(d):
    d = d.lower()
    return 'T2' if d == 't2_tse_tra' else 'ADC'

hatalar = []
for _, r in sec.iterrows():
    pid, uid = r['PatientID'], r['SeriesInstanceUID']
    ad = f"{pid}_{tur(r['SeriesDescription'])}.nii.gz"
    hedef = os.path.join(CIKTI, ad)
    if os.path.exists(hedef):
        continue
    klasor = glob.glob(f'{KOK}/{pid}/*/MR_{uid}')
    if not klasor:
        hatalar.append((pid, uid, 'klasör yok')); continue
    try:
        dosyalar = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(klasor[0])
        okuyucu = sitk.ImageSeriesReader()
        okuyucu.SetFileNames(dosyalar)
        sitk.WriteImage(okuyucu.Execute(), hedef)
    except Exception as e:
        hatalar.append((pid, uid, str(e)[:80]))

print('oluşan dosya:', len(glob.glob(CIKTI + '/*.nii.gz')))
print('hata:', len(hatalar))
for h in hatalar[:10]: print(h)