# Lesion Localization Error in Prostate Cancer Classification: A Shift-Robust Hybrid of CNN and Radiomic Features

**Hüseyin Can Polat, Asım Seyran** — Bilgisayar Mühendisliği, İstanbul Arel Üniversitesi

**Veri:** ProstateX, 327 hasta, 504 lezyon (115 klinik anlamlı), T2 + ADC; 5 kat hasta bazlı çapraz doğrulama.
**Novelty:** Lezyon koordinatı birkaç mm hatalı verildiğinde (gerçek kullanımda radyolog/dedektör hatası)
modellerin bozulduğunu ölçüyoruz; radyomik model 12 mm'de AUC 0.76 → 0.56'ya düşüyor. Çözüm olarak hem CNN'i hem
radyomik modeli **rastgele kaydırılmış noktalarla eğitip olasılıklarını birleştiren hibrit model** öneriyoruz:
doğru noktada AUC **0.795** (en iyi), 0–12 mm kaymada klasik hibritten anlamlı derecede üstün (p ≤ 0.02).
Ayrıca 3B kaydırma simülasyonunun ara değerleme yanlılığı içerdiğini gösteriyoruz. Proje, lezyona tıklayınca
olasılık veren bir **karar destek aracı** (`arac.py`) içerir.

![Konum hatası altında ROC-AUC](rapor_tez/figures/fig_shift.jpg)

## Veri seti

Bu depoda MR görüntüleri **yoktur** (boyut ve lisans nedeniyle). Veri herkese açıktır ve ücretsizdir:

- **ProstateX** (The Cancer Imaging Archive): <https://www.cancerimagingarchive.net/collection/prostatex/>
- **NCI Imaging Data Commons** (bizim indirdiğimiz kaynak, hesap gerekmez): <https://portal.imaging.datacommons.cancer.gov/>
- Lezyon koordinatları ve etiketleri `etiketler/` klasöründedir.

Veriyi indirip hazırlamak için (ortam etkinken):
```
python indir.py      # gerekli T2 + ADC serilerini IDC'den indirir (~2 GB)
python donustur.py   # DICOM -> NIfTI ("oluşan dosya: 684")
```
Veri klasörü Windows'ta `C:\prostat_proje`, Mac/Linux'ta `~/prostat_proje` olarak otomatik seçilir (`yollar.py`).
Kurulum adımları: [KURULUM.md](KURULUM.md).

Veri setini kullanırken kaynak gösterin: Armato S.G. et al., *J. Med. Imaging* 5(4):044501, 2018;
Litjens G. et al., *IEEE Trans. Med. Imaging* 33(5):1083–1092, 2014; Clark K. et al., *J. Digit. Imaging* 26(6):1045–1057, 2013.

## Rapor

Ayrıntılı proje raporu (LaTeX, Overleaf): [`rapor_tez/main.tex`](rapor_tez/main.tex) · Sunum dosyaları: [`sunum/`](sunum/)

## Çalıştırma sırası

| # | Betik | Ne yapar | Çıktı |
|---|---|---|---|
| 1 | `indir.py`, `donustur.py` | DICOM indirme, NIfTI'ye çevirme | `C:/prostat_proje/nifti` |
| 2 | `kirp.py`, `kontrol2.py` | Lezyon kırpma, koordinat doğrulama | `patch/`, `kontrol2.png` |
| 3 | `tta_hazirla.py` | Her lezyon için 9 tıklama noktası (0,3,6,9,12 mm kayma) × 76×76×7 kırpma | `C:/prostat_proje/patch_tta` |
| 4 | `radyomik_cikar.py` | 28 radyomik özellik (birinci derece + GLCM), 9 tıklama için | `etiketler/radyomik_kayma.npz` |
| 5 | `klasik_modeller.py` | Eksik veri → IQR aykırı değer kırpma → z-skor → SMOTE; LR, SVM, Karar Ağacı, Naive Bayes, RF; iç içe CV + GridSearch | `etiketler/klasik_oof.npz`, `sonuclar/klasik_parametreler.csv`, `sonuclar/veri_kalitesi.csv` |
| 6 | `deney.py` | Ana kayma deneyi: CNN 4 kol (merkez / standart artırma / kaydırmalı / kaydırmalı+tutarlılık) × TTA'lı/TTA'sız, radyomik RF 2 kol; 3 seed | `sonuclar/deney_seed*.npz` |
| 7 | `analiz.py` | Metrik tablosu, ortak ROC, karışıklık matrisleri, kayma eğrileri, eşleştirilmiş hasta bazlı bootstrap, belirsizlik analizi | `sonuclar/*.csv`, `sonuclar/*.png` |
| 8 | `egit_final.py` | Aracın kullandığı son modelleri tüm veriyle eğitir | `model/` |
| 9 | `arac.py` | Karar destek aracı (CLI, demo, tıklamalı arayüz) | ekrana + `sonuclar/arac_*.png` |

```
python tta_hazirla.py
python radyomik_cikar.py
python klasik_modeller.py
python deney.py            # 3 seed, ~70 dk (CPU); hızlı deneme için: python deney.py 42
python tta_hazirla.py --duzlem; python radyomik_cikar.py --duzlem
python deney.py --duzlem             # kesit hizalı kontrol deneyi, 3 seed (~50 dk)
python analiz.py
python egit_final.py
python nokta_denetci.py --duzlem     # nokta denetçisi değerlendirmesi
python nokta_denetci.py --duzlem --kaydet
python arac.py --demo ProstateX-0000_f1
python arac.py --hasta ProstateX-0000 --gui
```

Ortak kod `ortak.py` içindedir. `cnn_baz.py`, `cnn_hassasiyet.py`, `uyusmazlik.py`, `radyomik.py`, `kaydir.py`,
`cnn_kayma.py` ilk deneylerdir; nihai sonuçlar 3–9. adımlardan gelir.

## Ana bulgular (ayrıntı: `sonuclar/`)

Tüm sonuçlar 3 seed × 5 kat, eşleştirilmiş hasta bazlı bootstrap (1000).

1. **Gerçekçi (kesit hizalı) konum hatasında CNN görece dayanıklı, radyomik kırılgan.** 12 mm'de CNN 0.723 → 0.647,
   radyomik RF 0.760 → 0.559. 9 ve 12 mm'de RF, CNN'den anlamlı derecede kötü (fark −0.08/−0.09, p < 0.01).
2. **Kaydırmalı eğitim her iki modeli de iyileştirir** (kesit hizalı): radyomik 6/9/12 mm'de +0.02/+0.04/+0.04,
   CNN 9/12 mm'de +0.025/+0.037 (hepsi p < 0.05). Standart artırma bu faydayı sağlamaz.
3. **Hibrit kaydırmalı model (CNN kayd. + RF kayd.) her mesafede en iyi ve taban hibritten anlamlı derecede üstün**
   — kesit hizalı: 0/6/9/12 mm'de +0.022/+0.030/+0.036/+0.044 (p ≤ 0.02); 3B: 6/9/12 mm'de anlamlı.
   Kaymasız noktada AUC 0.801.
4. **Metodolojik bulgu:** 3B rastgele yönlü kayma, kesitler arası ara değerleme yaparak yapay bulanıklık üretiyor ve
   CNN'in bozulmasını abartıyor (9 mm'de CNN 3B: 0.647, kesit hizalı: 0.699). Nokta denetçisi de ilk denemede bu
   kısayolu öğrendi (AUC 0.78 → kısayol kaldırılınca 0.63).
5. **Fayda sağlamayanlar:** tutarlılık kaybı, TTA, TTA std ile belirsizlik uyarısı.
6. **Konum-Farkında Stacking (KFS, `konum_stacking.py`):** CNN ve RF'yi sabit ortalama yerine, nokta denetçisi
   puanı + TTA std + model uyuşmazlığına göre dinamik ağırlıklandıran lojistik regresyon meta-öğrenici.
   Sonuç olumsuz: basit ortalamadan anlamlı derecede kötü (her mesafede ≈ −0.015, p < 0.01); klasik stacking de
   ortalamanın gerisinde. Basit ortalama güçlü bir birleştirme (bkz. "forecast combination puzzle");
   zayıf konum sinyali (denetçi AUC 0.63) dinamik ağırlığa yeterli bilgi sağlamıyor.

## Yöntem özeti

- **Kaydırmalı eğitim:** Eğitimde lezyon merkezi yerine ≤6 mm kaydırılmış rastgele noktalardan kırpma.
- **Tutarlılık kaybı:** Aynı lezyonun iki farklı kaydırılmış kırpmasının tahminleri arasındaki farkın karesi
  kayba eklenir (λ = 1): `L = (BCE(a) + BCE(b)) / 2 + λ · (σ(z_a) − σ(z_b))²`.
- **TTA:** Test anında verilen noktanın çevresinde 3×3 ızgara (3 mm adım), 9 tahminin ortalaması.
- **Belirsizlik:** 9 tahminin standart sapması; eşik = doğru tıklamalarda std'nin 90. yüzdeliği.
- **Hibrit:** CNN ve radyomik RF olasılıklarının ortalaması.
- **İstatistik:** Hasta bazlı, eşleştirilmiş bootstrap (1000 tekrar), seedler üzerinden ortalama AUC farkı.

