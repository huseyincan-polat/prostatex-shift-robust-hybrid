# Lezyon Konum Hatasına Dayanıklı Prostat Kanseri Sınıflandırması (ProstateX) — 1 Sayfalık Özet (TASLAK)

**Amaç.** Multiparametrik MR'da (T2 + ADC) işaretlenen bir prostat lezyonunun klinik olarak anlamlı kanser olup
olmadığını sınıflandırmak ve modellerin **lezyon konum hatasına** (işaretleme noktasının kayması) ne kadar dayanıklı
olduğunu ölçüp iyileştirmek. Gerçek kullanımda nokta, radyolog ya da otomatik dedektör tarafından birkaç mm hatalı
verilebilir. Literatürdeki çoğu çalışma ise koordinatı kusursuz kabul eder.

**Veri ve hazırlık.** ProstateX: 327 hasta, 504 lezyon (115 klinik anlamlı). DICOM → NIfTI, lezyon merkezli
64×64×7 kırpma (0.5×0.5×3 mm). Her lezyon için 0, 3, 6, 9 ve 12 mm kaydırılmış 9 nokta üretildi (3B rastgele yön
ve kesit hizalı iki senaryo).

**Yöntemler.** (i) 28 radyomik özellik (birinci derece + GLCM). Ön işleme: eksik veri (medyan), IQR ile aykırı değer
kırpma, z-skor, SMOTE; hepsi eğitim katında öğrenildi. (ii) Klasik modeller: Lojistik Regresyon, SVM, Karar Ağacı,
Naive Bayes, Rastgele Orman. Hiperparametreler iç içe 5 kat CV + Grid Search ile seçildi. (iii) 2B CNN (14 kanal).
(iv) **Önerilen:** kaydırmalı eğitim (≤6 mm) hem CNN'e hem radyomik modele uygulandı ve iki olasılığın ortalaması
olarak **hibrit** model oluşturuldu. Ayrıca tutarlılık kaybı ve test anında kaydırma topluluğu (TTA) denendi.
Değerlendirme hasta bazlı 5 kat CV ile, 3 tekrar yapıldı. İstatistik: eşleştirilmiş hasta bazlı bootstrap (1000).

**Sonuçlar (kaymasız nokta, ROC-AUC).** SVM 0.742 · RF 0.733 · NB 0.727 · LR 0.708 · KA 0.669 · CNN 0.728 ·
Hibrit taban 0.768 · **Hibrit kaydırmalı 0.795** (en yüksek F1 = 0.562).

**Konum hatası altında.** Gerçekçi (kesit hizalı) hatada CNN görece dayanıklı (12 mm'de 0.723 → 0.647), radyomik
ise kırılgan (0.760 → 0.559). Kaydırmalı eğitim radyomiği (9–12 mm'de +0.04) ve CNN'i (+0.03) anlamlı biçimde
iyileştirdi, standart artırma ise iyileştirmedi. **Hibrit kaydırmalı model her mesafede taban hibritten anlamlı
biçimde üstün** (0/6/9/12 mm'de +0.022/+0.030/+0.036/+0.044, p ≤ 0.02). Tutarlılık kaybı ve TTA ek fayda sağlamadı.

**Metodolojik bulgu.** 3B rastgele yönlü kaydırma, kesitler arası ara değerlemeyle yapay bulanıklık üretiyor ve
CNN'in bozulmasını olduğundan büyük gösteriyor (9 mm'de 0.647, gerçekçi senaryoda 0.699). Aynı yapaylık, "nokta
yanlış mı?" denetçisine kısayol sağladı (AUC 0.78). Kısayol kaldırılınca AUC 0.63'e düştü. Kaydırma tabanlı
dayanıklılık çalışmalarında kesit hizalı kontrol gereklidir.

**Yazılım.** Uçtan uca Python hattı ve karar destek aracı (`arac.py`): kullanıcı lezyona tıklar, araç hibrit
olasılık, 3 mm çevre olasılık haritası ve deneysel nokta uzaklık puanı verir (komut satırı + Tkinter arayüzü).

**Sınırlılıklar.** Tek merkezli veri. Gerçek lezyon maskesi yerine 6 mm küre kullanıldı. Araç araştırma amaçlıdır.
