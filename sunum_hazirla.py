"""Sunumda gösterilecek dosyaları sunum/ klasörüne, gösterim sırasına göre kopyalar.
analiz.py yeniden çalıştırılırsa bunu da tekrar çalıştırın:  python sunum_hazirla.py"""
import os, shutil
from yollar import VERI_KOK

S = 'sonuclar'
PLAN = {
    '1_veri_hazirlik': [(f'{VERI_KOK}/kontrol2.png', '1_koordinat_kontrolu.png'),
                        (f'{S}/veri_kalitesi.csv', '2_eksik_ve_aykiri_deger.csv')],
    '2_model_karsilastirma': [(f'{S}/metrik_tablosu.csv', '1_metrik_tablosu.csv'),
                              (f'{S}/roc_ortak.png', '2_ortak_ROC.png'),
                              (f'{S}/karisiklik_matrisleri.png', '3_karisiklik_matrisleri.png'),
                              (f'{S}/klasik_parametreler.csv', '4_grid_search_parametreleri.csv')],
    '3_novelty': [(f'{S}/duzlem_kayma_grafik.png', '1_konum_hatasi_altinda_AUC.png'),
                  (f'{S}/senaryo_karsilastirma.png', '2_3B_ve_kesit_hizali_karsilastirma.png'),
                  (f'{S}/duzlem_kayma_auc.csv', '3_kayma_AUC_tablosu.csv'),
                  (f'{S}/duzlem_kayma_testleri.csv', '4_istatistik_testleri_p_degerleri.csv')],
    '4_karar_destek_araci': [(f'{S}/arac_ProstateX-0000_f1_dogru.png', '1_dogru_nokta.png'),
                             (f'{S}/arac_ProstateX-0000_f1_kaymis.png', '2_9mm_kaymis_nokta.png')],
    '5_denenip_ise_yaramayanlar': [(f'{S}/kayma_grafik.png', '1_3B_kayma_tum_kollar.png'),
                                   (f'{S}/kayma_testleri.csv', '2_3B_kayma_testleri.csv'),
                                   (f'{S}/belirsizlik.png', '3_TTA_belirsizlik.png'),
                                   (f'{S}/duzlem_nokta_denetci.csv', '4_nokta_denetcisi_kisayolsuz.csv'),
                                   (f'{S}/nokta_denetci.csv', '5_nokta_denetcisi_kisayollu.csv'),
                                   (f'{S}/kfs_grafik.png', '6_konum_farkinda_stacking.png'),
                                   (f'{S}/kfs_testleri.csv', '7_konum_farkinda_stacking_testleri.csv')],
}
os.makedirs('sunum', exist_ok=True)
for klasor, dosyalar in PLAN.items():
    os.makedirs(f'sunum/{klasor}', exist_ok=True)
    for kaynak, ad in dosyalar:
        if os.path.exists(kaynak): shutil.copy2(kaynak, f'sunum/{klasor}/{ad}')
        else: print('bulunamadı:', kaynak)
print('sunum/ klasörü hazır')
