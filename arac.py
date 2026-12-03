"""Konum hatasına dayanıklı prostat lezyonu karar destek aracı.

Kullanıcı (ör. radyolog) lezyonu bir noktayla işaretler. Araç:
  1) noktada 76x76x7 T2+ADC kırpma alır,
  2) kaydırmalı eğitilmiş CNN ve kaydırmalı eğitilmiş radyomik RF ile olasılık hesaplar -> hibrit (ortalama),
  3) noktanın 3 mm çevresindeki 3x3 ızgarada CNN olasılık haritasını gösterir (bilgi amaçlı),
  4) nokta denetçisi ile "nokta kalite puanı" verir (DENEYSEL: kesit hizalı testte tespit AUC ~0.63).

Kullanım:
  python arac.py --hasta ProstateX-0000 --nokta "-12.3 45.6 7.8"     # dünya koordinatı (mm, ProstateX 'pos')
  python arac.py --demo ProstateX-0000_f1                              # etiketli lezyonda doğru ve 9 mm kaymış nokta
  python arac.py --hasta ProstateX-0000 --gui                          # görüntü üzerinde tıklayarak
Not: Araç araştırma amaçlıdır, klinik tanı için kullanılamaz.
"""
from yollar import VERI_KOK
import argparse, json, os
import numpy as np, pandas as pd, torch, joblib
import SimpleITK as sitk
from ortak import cnn_model, cnn_tahmin, merkez, radyomik_ozellik, hazirla, TTA_OFSET

NIFTI = VERI_KOK + '/nifti'
SIZE, SPACING = (76, 76, 7), (0.5, 0.5, 3.0)


class Arac:
    def __init__(self, klasor='model'):
        self.ayar = json.load(open(f'{klasor}/ayar.json', encoding='utf-8'))
        self.ms = [tuple(v) for v in self.ayar['norm']]
        self.net = cnn_model(); self.net.load_state_dict(torch.load(f'{klasor}/cnn_kaydirmali.pt')); self.net.eval()
        self.rf = joblib.load(f'{klasor}/rf_kaydirmali.joblib')
        self.denetci = None
        if os.path.exists(f'{klasor}/nokta_denetci.pt') and 'denetci_ms' in self.ayar:
            self.denetci = cnn_model(); self.denetci.load_state_dict(torch.load(f'{klasor}/nokta_denetci.pt')); self.denetci.eval()
            self.dms = [tuple(v) for v in self.ayar['denetci_ms']]

    @staticmethod
    def goruntu_yukle(hasta):
        return sitk.ReadImage(f'{NIFTI}/{hasta}_T2.nii.gz'), sitk.ReadImage(f'{NIFTI}/{hasta}_ADC.nii.gz')

    @staticmethod
    def kirp(t2, adc, nokta):
        d = np.array(t2.GetDirection()).reshape(3, 3)
        ref = sitk.Image(list(SIZE), sitk.sitkFloat32)
        ref.SetSpacing(SPACING); ref.SetDirection(t2.GetDirection())
        ref.SetOrigin((np.array(nokta) - d @ ((np.array(SIZE) - 1) / 2 * np.array(SPACING))).tolist())
        rs = lambda im: sitk.GetArrayFromImage(sitk.Resample(im, ref, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32))
        return np.concatenate([rs(t2), rs(adc)]).astype(np.float32)        # (14, 76, 76)

    def degerlendir(self, t2, adc, nokta):
        x = self.kirp(t2, adc, nokta)
        izgara = np.array([cnn_tahmin(self.net, merkez(x[None], dy, dx), self.ms)[0][0] for dy, dx in TTA_OFSET]).reshape(3, 3)
        p_cnn = float(izgara[1, 1])
        p_rf = float(self.rf.predict_proba(np.array([list(radyomik_ozellik(merkez(x)).values())]))[0, 1])
        p = (p_cnn + p_rf) / 2
        r = {'olasilik_hibrit': p, 'olasilik_cnn': p_cnn, 'olasilik_radyomik': p_rf, 'izgara': izgara, 'kirpma': x,
             'karar': 'Klinik anlamlı kanser şüphesi' if p >= self.ayar['karar_esigi'] else 'Düşük şüphe',
             'kalite': None, 'kalite_uyari': False}
        if self.denetci is not None:
            with torch.no_grad():
                r['kalite'] = float(torch.sigmoid(self.denetci(hazirla(merkez(x[None]), self.dms))).item())
            r['kalite_uyari'] = r['kalite'] > self.ayar['denetci_esik']
        return r


def yazdir(r, baslik=''):
    print(f'\n--- {baslik} ---')
    print(f"Hibrit olasılık : {r['olasilik_hibrit']:.3f}   (CNN {r['olasilik_cnn']:.3f} | radyomik {r['olasilik_radyomik']:.3f})")
    print(f"Karar           : {r['karar']}")
    if r['kalite'] is not None:
        print(f"Nokta uzaklık puanı (deneysel): {r['kalite']:.3f}" +
              ('  -> nokta lezyon merkezinden uzak olabilir, kontrol edin' if r['kalite_uyari'] else ''))
    print('Noktanın 3 mm çevresinde CNN olasılık haritası (3x3):\n', np.array2string(r['izgara'], precision=2))


def sekil_kaydet(r, yol, baslik):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x = r['kirpma']; fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    ax[0].imshow(x[3], cmap='gray'); ax[0].set_title('T2 (orta kesit)')
    ax[1].imshow(x[10], cmap='gray'); ax[1].set_title('ADC (orta kesit)')
    for a in ax[:2]:
        for dy, dx in TTA_OFSET: a.plot(38 + dx, 38 + dy, 'r+', ms=6)
        a.axis('off')
    im = ax[2].imshow(r['izgara'], vmin=0, vmax=1, cmap='RdYlGn_r'); plt.colorbar(im, ax=ax[2])
    for (i, j), v in np.ndenumerate(r['izgara']): ax[2].text(j, i, f'{v:.2f}', ha='center', va='center')
    ax[2].set_title('3 mm çevrede CNN olasılığı'); ax[2].set_xticks([]); ax[2].set_yticks([])
    ek = '' if r['kalite'] is None else f" | uzaklık puanı={r['kalite']:.2f}"
    fig.suptitle(f"{baslik} | hibrit p={r['olasilik_hibrit']:.2f} ({r['karar']}){ek}", fontsize=10)
    plt.tight_layout(); plt.savefig(yol, dpi=130); plt.close()


def gui(arac, hasta):
    import tkinter as tk
    import matplotlib; matplotlib.use('TkAgg'); import matplotlib.patches
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    t2, adc = arac.goruntu_yukle(hasta); A = sitk.GetArrayFromImage(t2)
    # etiketli lezyonlar (ProstateX koordinatları) -> görüntü indeksi; demo kolaylığı için sarı daire ile gösterilir
    lez = []
    if os.path.exists('etiketler/etiketler_birlesik.csv'):
        f = pd.read_csv('etiketler/etiketler_birlesik.csv')
        for _, r in f[f['ProxID'] == hasta].drop_duplicates('fid').iterrows():
            if len(str(r['pos']).split()) != 3: continue
            ix = t2.TransformPhysicalPointToIndex([float(v) for v in str(r['pos']).split()])
            lez.append((ix, int(r['fid']), str(r['ClinSig']).upper() == 'TRUE'))
    kok = tk.Tk(); kok.title(f'Prostat lezyon karar destek - {hasta}')
    sag = tk.Frame(kok, width=330); sag.pack(side='right', fill='y', padx=10)   # önce sağ panel -> kesilmez
    sag.pack_propagate(False)
    fig = Figure(figsize=(6, 6)); ax = fig.add_subplot(111); fig.subplots_adjust(0.01, 0.01, 0.99, 0.95)
    cv = FigureCanvasTkAgg(fig, kok); cv.get_tk_widget().pack(side='left', fill='both', expand=True)
    kesit = tk.IntVar(value=lez[0][0][2] if lez else A.shape[0] // 2)
    bilgi = ', '.join(f"f{fid}: kesit {ix[2]} ({'kanser' if cs else 'kansersiz'})" for ix, fid, cs in lez)
    tk.Label(sag, text=f'Etiketli lezyon(lar): {bilgi or "yok"}\nSarı daire = etiketli lezyon yeri', justify='left',
             wraplength=310, font=('Segoe UI', 9), fg='#555').pack(anchor='nw', pady=(8, 4))
    tk.Scale(sag, from_=0, to=A.shape[0] - 1, orient='horizontal', label='Kesit', variable=kesit,
             command=lambda *_: ciz()).pack(fill='x')
    yazi = tk.StringVar(value='Kesiti seçin ve lezyonun üzerine tıklayın.')
    tk.Label(sag, textvariable=yazi, justify='left', wraplength=310, font=('Segoe UI', 10)).pack(anchor='nw', pady=8)

    def ciz():
        k = kesit.get()
        ax.clear(); ax.imshow(A[k], cmap='gray'); ax.set_title(f'T2 kesit {k}'); ax.axis('off')
        for ix, fid, cs in lez:
            if abs(ix[2] - k) <= 0:
                ax.add_patch(matplotlib.patches.Circle((ix[0], ix[1]), 14, fill=False, ec='yellow', lw=1.5, ls='--'))
                ax.text(ix[0] + 16, ix[1] - 16, f'f{fid}', color='yellow', fontsize=9)
        cv.draw()

    def tik(ev):
        if ev.inaxes != ax or ev.xdata is None: return
        nokta = t2.TransformContinuousIndexToPhysicalPoint((float(ev.xdata), float(ev.ydata), float(kesit.get())))
        r = arac.degerlendir(t2, adc, nokta)
        ciz(); ax.plot(ev.xdata, ev.ydata, 'r+', ms=14, mew=2); cv.draw()
        ek = ''
        if r['kalite'] is not None:
            ek = f"\nNokta uzaklık puanı (deneysel): {r['kalite']:.2f}" + ('\nNokta merkezden uzak olabilir.' if r['kalite_uyari'] else '')
        yazi.set(f"Nokta (mm): {np.round(nokta, 1).tolist()}\n\nHibrit olasılık: {r['olasilik_hibrit']:.3f}\n"
                 f"CNN: {r['olasilik_cnn']:.3f} | Radyomik: {r['olasilik_radyomik']:.3f}\nKarar: {r['karar']}{ek}\n\n"
                 f"3 mm çevre CNN haritası:\n{np.array2string(r['izgara'], precision=2)}")

    kok.geometry('1050x650')
    fig.canvas.mpl_connect('button_press_event', tik); ciz(); kok.mainloop()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--hasta'); ap.add_argument('--nokta'); ap.add_argument('--demo'); ap.add_argument('--gui', action='store_true')
    ap.add_argument('--model', default='model', help='model klasörü')
    a = ap.parse_args(); arac = Arac(a.model)
    if a.demo:
        f = pd.read_csv('etiketler/etiketler_birlesik.csv'); f['id'] = f['ProxID'] + '_f' + f['fid'].astype(int).astype(str)
        r0 = f[f['id'] == a.demo].iloc[0]; hasta = r0['ProxID']; m = np.array([float(v) for v in str(r0['pos']).split()])
        t2, adc = arac.goruntu_yukle(hasta); d = np.array(t2.GetDirection()).reshape(3, 3)
        print(f"Lezyon {a.demo} | gerçek etiket: {'klinik anlamlı' if r0['ClinSig'] in (True, 'True', 'TRUE', 1) else 'anlamsız'}")
        os.makedirs('sonuclar', exist_ok=True)
        for ad, k in [('doğru nokta', np.zeros(3)), ('9 mm kaymış nokta (aynı kesit)', d @ np.array([9.0, 0, 0]))]:
            r = arac.degerlendir(t2, adc, (m + k).tolist()); yazdir(r, ad)
            sekil_kaydet(r, f"sonuclar/arac_{a.demo}_{'dogru' if ad.startswith('do') else 'kaymis'}.png", f'{a.demo} - {ad}')
    elif a.gui:
        gui(arac, a.hasta)
    else:
        t2, adc = arac.goruntu_yukle(a.hasta)
        r = arac.degerlendir(t2, adc, [float(v) for v in a.nokta.split()]); yazdir(r, f'{a.hasta} @ {a.nokta}')
