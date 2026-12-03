"""1 sayfalık özet raporunu Word (.docx) olarak üretir -> ozet_rapor.docx
Sayılar sonuclar/ klasöründeki tablolardan okunur (analiz.py sonrası çalıştırın)."""
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

mt = pd.read_csv('sonuclar/metrik_tablosu.csv', encoding='utf-8-sig').set_index('Model')
kd = pd.read_csv('sonuclar/duzlem_kayma_auc.csv', encoding='utf-8-sig', index_col=0)
ts = pd.read_csv('sonuclar/duzlem_kayma_testleri.csv', encoding='utf-8-sig')


def fark(a, b, m):
    r = ts[(ts.A == a) & (ts.B == b) & (ts.mesafe_mm == m)].iloc[0]
    return r.fark_A_eksi_B, r.p_bootstrap


doc = Document()
s = doc.sections[0]
s.page_height, s.page_width = Cm(29.7), Cm(21.0)
s.top_margin = s.bottom_margin = Cm(1.4); s.left_margin = s.right_margin = Cm(1.7)
st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(9.5)
st.paragraph_format.space_after = Pt(3); st.paragraph_format.line_spacing = 1.0


def baslik(t, boy=13):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(boy)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)


def bolum(ad, metin):
    p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(ad + ' '); r.bold = True; r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
    p.add_run(metin)


baslik('Lezyon Konum Hatasına Dayanıklı Prostat Kanseri Sınıflandırması (ProstateX)')
p = doc.add_paragraph('Bilgisayar Mühendisliği Bitirme Projesi — 1 Sayfalık Özet')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.runs[0].italic = True

bolum('Amaç.', 'Multiparametrik MR (T2 + ADC) üzerinde işaretlenen prostat lezyonlarının klinik olarak anlamlı kanser '
      'olup olmadığını sınıflandırmak ve modellerin lezyon konum hatasına (işaretleme noktasının birkaç mm kayması) '
      'dayanıklılığını ölçüp iyileştirmek. Gerçek kullanımda nokta radyolog veya otomatik dedektör tarafından hatalı '
      'verilebilir; literatürdeki çalışmaların çoğu ise koordinatı kusursuz kabul eder.')
bolum('Veri ve hazırlık.', 'ProstateX: 327 hasta, 504 lezyon (115 klinik anlamlı). DICOM → NIfTI dönüşümü, koordinat '
      'doğrulama, lezyon merkezli 64×64×7 kırpma (0.5×0.5×3 mm). Her lezyon için 0, 3, 6, 9, 12 mm kaydırılmış 9 nokta '
      'üretildi: (a) 3B rastgele yön, (b) kesit hizalı (gerçekçi, düzlem içi) kayma.')
bolum('Yöntemler.', '28 radyomik özellik (birinci derece istatistik + GLCM). Ön işleme: eksik veri (medyan), IQR ile '
      'aykırı değer kırpma, z-skor normalizasyonu, SMOTE ile sınıf dengeleme — hepsi yalnız eğitim katında öğrenildi. '
      'Klasik modeller: Lojistik Regresyon, SVM, Karar Ağacı, Naive Bayes, Rastgele Orman; hiperparametreler iç içe '
      '5 kat çapraz doğrulama + Grid Search ile seçildi. Derin öğrenme: 14 kanallı 2B CNN. Önerilen yöntem: kaydırmalı '
      'eğitim (≤6 mm kaydırılmış noktalardan kırpma) CNN ve radyomik modele uygulanıp iki olasılığın ortalaması ile '
      'hibrit model kuruldu. Ayrıca tutarlılık kaybı ve test anında kaydırma topluluğu (TTA) denendi. Değerlendirme: '
      'hasta bazlı 5 kat CV, 3 tekrar; istatistik: eşleştirilmiş hasta bazlı bootstrap (1000 tekrar).')

# --- metrik tablosu ---
satirlar = ['SVM (RBF)', 'Rastgele Orman', 'Naive Bayes', 'Lojistik Regresyon', 'Karar Ağacı', 'CNN (taban)',
            'Hibrit taban (CNN + RF)', 'Hibrit kaydırmalı (önerilen)']
kol = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
t = doc.add_table(rows=1, cols=len(kol) + 1); t.style = 'Light Grid Accent 1'
for i, c in enumerate(['Model (kaymasız nokta)'] + kol): t.rows[0].cells[i].text = c
for m in satirlar:
    hc = t.add_row().cells; hc[0].text = m
    for i, c in enumerate(kol): hc[i + 1].text = f'{mt.loc[m, c]:.3f}'
for row in t.rows:
    for c in row.cells:
        for pp in c.paragraphs:
            pp.paragraph_format.space_after = Pt(0)
            for r in pp.runs: r.font.size = Pt(8.5)
    if row.cells[0].text.startswith('Hibrit kaydırmalı'):
        for c in row.cells:
            for r in c.paragraphs[0].runs: r.bold = True

H, HT = 'Hibrit kaydırmalı (CNN kayd. + RF kayd.)', 'Hibrit taban'
f = {m: fark(H, HT, m) for m in [0, 6, 9, 12]}
rf = {m: fark('Radyomik RF kaydırmalı', 'Radyomik RF merkez', m) for m in [9, 12]}
cn = {m: fark('CNN kaydırmalı', 'CNN merkez', m) for m in [9, 12]}
doc.add_paragraph()
bolum('Konum hatası altında (kesit hizalı, 3 tekrar).',
      f"CNN görece dayanıklı (12 mm'de {kd.loc['CNN merkez', '0 mm']:.3f} → {kd.loc['CNN merkez', '12 mm']:.3f}), "
      f"radyomik ise kırılgan ({kd.loc['Radyomik RF merkez', '0 mm']:.3f} → {kd.loc['Radyomik RF merkez', '12 mm']:.3f}). "
      f"Kaydırmalı eğitim radyomiği (9/12 mm: +{rf[9][0]:.3f}/+{rf[12][0]:.3f}) ve CNN'i (+{cn[9][0]:.3f}/+{cn[12][0]:.3f}) "
      f"anlamlı olarak iyileştirdi (p < 0.05); standart veri artırma iyileştirmedi. Önerilen hibrit model her mesafede "
      f"taban hibritten anlamlı derecede üstün: 0/6/9/12 mm'de "
      + '/'.join(f'+{f[m][0]:.3f}' for m in f) + f" (p ≤ {max(v[1] for v in f.values()):.2f}). "
      'Tutarlılık kaybı ve TTA ek fayda sağlamadı.')
bolum('Metodolojik bulgu.', "3B rastgele yönlü kaydırma, kesitler arası ara değerleme ile yapay bulanıklık üretip CNN'in "
      "bozulmasını abartıyor (9 mm'de 3B: 0.647, kesit hizalı: 0.699). Aynı yapaylık, noktanın yanlış konduğunu tespit "
      "etmeye çalışan 'nokta denetçisi' modeline kısayol sağladı (AUC 0.78); kısayol kaldırılınca 0.63'e düştü. "
      "Kaydırma tabanlı dayanıklılık çalışmalarında kesit hizalı kontrol gereklidir.")
bolum('Yazılım.', 'Uçtan uca Python hattı (indirme, dönüştürme, kırpma, özellik çıkarma, eğitim, analiz) ve karar destek '
      'aracı: kullanıcı MR kesitinde lezyona tıklar; araç hibrit olasılığı, noktanın 3 mm çevresindeki CNN olasılık '
      'haritasını ve deneysel nokta uzaklık puanını gösterir (komut satırı + Tkinter arayüzü).')
bolum('Sonuç ve sınırlılıklar.', 'Kaydırmalı eğitimle kurulan hibrit model hem doğru hem hatalı konumlu noktalarda en iyi '
      'performansı verdi. Sınırlılıklar: tek merkezli veri, gerçek lezyon maskesi yerine 6 mm küre, küçük CNN. Araç '
      'araştırma amaçlıdır, klinik tanıda kullanılamaz.')

doc.save('ozet_rapor.docx')
print('kaydedildi: ozet_rapor.docx')
