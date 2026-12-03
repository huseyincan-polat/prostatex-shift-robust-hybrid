# ÖNCE BUNU OKU — Kurulum (Windows ve Mac)

Kodlar veriyi şu klasörde arar (otomatik seçilir):
- **Windows:** `C:\prostat_proje`
- **Mac / Linux:** `~/prostat_proje` (yani `/Users/<kullanıcı>/prostat_proje`)

Başka bir yer kullanmak isterseniz `PROSTAT_VERI` ortam değişkenini ayarlayın (bkz. `yollar.py`).

## 1) Python 3.12 kurun
**python.org/downloads** adresinden **Python 3.12** indirip kurun.
- Windows: kurulumda **"Add Python to PATH"** kutusunu işaretleyin.
- Mac: `.pkg` dosyasını kurun; komut `python3.12` olarak gelir. (Homebrew Python'unda Tkinter ayrı kurulmadan arayüz açılmaz; python.org sürümü önerilir.)
- Not: PyTorch 2.15 yalnız Apple Silicon (M1/M2/M3/M4) Mac'leri destekler; Intel Mac'te `torch` kurulamaz.

## 2) Zip'i açın ve ortamı kurun

### Windows (PowerShell)
Zip'i istediğiniz yere açın (ör. `C:\special_project`), o klasörde PowerShell açın:
```
python -m venv prostat_env
Set-ExecutionPolicy -Scope Process Bypass
.\prostat_env\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Mac (Terminal)
Zip'i açın (ör. `~/special_project`), Terminal'de:
```
cd ~/special_project
python3.12 -m venv prostat_env
source prostat_env/bin/activate
pip install -r requirements.txt
```
Satır başında `(prostat_env)` görünmelidir. Görünmüyorsa `No module named 'numpy'` hatası alırsınız.
Mac'te sonraki komutlarda `python` yerine ortam etkinken `python` çalışır (ortam dışında `python3.12`).

## 3) Veri
**a) Zip'te `prostat_proje/nifti` klasörü varsa** (tam zip): bu klasörü yukarıdaki veri yerine taşıyın
(Windows: `C:\prostat_proje\nifti`, Mac: `~/prostat_proje/nifti`).

**b) Yoksa veriyi kendiniz indirin.** ProstateX (The Cancer Imaging Archive, NCI Imaging Data Commons üzerinden;
ücretsiz, hesap gerekmez). Lezyon etiketleri zaten `etiketler/` klasöründe. Ortam etkinken:
```
python indir.py        # yalnız gereken T2 + ADC serilerini indirir (~2 GB)
python donustur.py     # DICOM -> NIfTI ; "oluşan dosya: 684" görmelisiniz
```

## 4) Hızlı bakış (hiçbir şey çalıştırmadan)
- `README.md` — yöntem, bulgular, çalıştırma sırası
- `sonuclar/` — tüm tablolar (.csv) ve grafikler (.png); ör. `metrik_tablosu.csv`, `roc_ortak.png`,
  `duzlem_kayma_grafik.png`, `senaryo_karsilastirma.png`
- `rapor_overleaf/` — LaTeX özet taslağı

## 5) Karar destek aracını deneyin (hazır modellerle, eğitim gerekmez; yalnız NIfTI gerekir)
```
python arac.py --demo ProstateX-0000_f1
python arac.py --hasta ProstateX-0000 --gui
```

## 6) Her şeyi baştan üretmek isterseniz (CPU'da toplam ~2.5 saat)
**Uyarı:** `sonuclar/` ve `model/` klasörlerinin üzerine yazar.
```
python tta_hazirla.py
python tta_hazirla.py --duzlem
python radyomik_cikar.py
python radyomik_cikar.py --duzlem
python klasik_modeller.py
python deney.py
python deney.py --duzlem
python analiz.py
python egit_final.py
python nokta_denetci.py --duzlem
python nokta_denetci.py --duzlem --kaydet
```
