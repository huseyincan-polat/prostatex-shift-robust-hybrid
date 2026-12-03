from yollar import VERI_KOK
import os, pandas as pd
from idc_index import IDCClient

h = pd.read_csv('etiketler/hasta_etiketleri.csv')
hasta_idleri = set(h['ProxID'])

client = IDCClient()
idx = client.index
px = idx[(idx['collection_id'].str.lower() == 'prostatex') & (idx['Modality'] == 'MR')]
px = px[px['PatientID'].isin(hasta_idleri)]

desc = px['SeriesDescription'].str.lower()
t2  = px[desc == 't2_tse_tra'].sort_values(['PatientID', 'StudyDate']).drop_duplicates('PatientID')
adc = px[desc.str.endswith('_adc')].sort_values(['PatientID', 'StudyDate']).drop_duplicates('PatientID')
ortak = set(t2['PatientID']) & set(adc['PatientID'])
sec = pd.concat([t2, adc])
sec = sec[sec['PatientID'].isin(ortak)]
print(len(sec), "seri,", round(sec['series_size_MB'].sum() / 1024, 2), "GB")

os.makedirs(VERI_KOK + '/dicom', exist_ok=True)
client.download_from_selection(
    seriesInstanceUID=list(sec['SeriesInstanceUID']),
    downloadDir=VERI_KOK + '/dicom'
)
sec.to_csv('etiketler/secilen_seriler.csv', index=False)