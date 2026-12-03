"""Rapordaki iş akışı şeması (TikZ yerine hazır resim -> daha hızlı LaTeX derlemesi)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
fig, ax = plt.subplots(figsize=(10, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis('off')
MAVI, TURUNCU = '#eaf1fb', '#fde3c8'


def kutu(x, y, w, h, metin, renk=MAVI, kalin=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=renk,
                                ec='black', lw=1.6 if kalin else 0.9))
    ax.text(x + w / 2, y + h / 2, metin, ha='center', va='center', fontsize=8.5)
    return (x, y, w, h)


def ok(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=1.1, color='black'))


a = kutu(0.5, 12, 9, 6, 'ProstateX\nmpMRI')
b = kutu(12, 12, 11, 6, 'DICOM $\\rightarrow$ NIfTI\ncoordinate check')
c = kutu(25.5, 12, 11, 6, 'random point\nshift $\\leq$ 6 mm', TURUNCU, True)
d1 = kutu(40, 21, 12, 6, '$64{\\times}64{\\times}7$ patch\nT2W + ADC')
d2 = kutu(55, 21, 12, 6, 'CNN\n(shift-trained)')
e1 = kutu(40, 3, 10, 6, '28 radiomic\nfeatures')
e2 = kutu(52.5, 3, 12.5, 6, 'imputation, IQR,\nz-score, SMOTE')
e3 = kutu(67.5, 3, 11, 6, 'Random forest\n(shift-trained)')
f = kutu(76, 12, 11, 6, 'fusion\n$\\frac{1}{2}(p_{CNN}+p_{RF})$', TURUNCU, True)
g = kutu(89.5, 12, 10, 6, 'clinically\nsignificant?')
def cizgi(*xy): ax.plot(xy[0::2], xy[1::2], color='black', lw=1.1, solid_capstyle='round')


ok(10, 15, 11.7, 15); ok(23.3, 15, 25.2, 15)
cizgi(31, 18.3, 31, 24); ok(31, 24, 39.7, 24)        # yukarı dal
cizgi(31, 11.7, 31, 6); ok(31, 6, 39.7, 6)           # aşağı dal
ok(52.3, 24, 54.7, 24); ok(50.3, 6, 52.2, 6); ok(65.3, 6, 67.2, 6)
cizgi(67.3, 24, 81.5, 24); ok(81.5, 24, 81.5, 18.3)  # CNN -> füzyon
cizgi(78.8, 6, 81.5, 6); ok(81.5, 6, 81.5, 11.7)     # RF -> füzyon
ok(87.3, 15, 89.2, 15)
plt.tight_layout(pad=0.2); plt.savefig('rapor_tez/figures/fig_flow.jpg', dpi=220, pil_kwargs={'quality': 94}); plt.close()
print('ok')
