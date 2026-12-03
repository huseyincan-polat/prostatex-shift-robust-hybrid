"""Veri klasörünün yeri (Windows ve Mac/Linux uyumlu).

Varsayılan: Windows -> C:/prostat_proje ,  Mac/Linux -> ~/prostat_proje
Başka bir yer kullanmak için PROSTAT_VERI ortam değişkenini ayarlayın, ör.:
  Windows PowerShell : $env:PROSTAT_VERI = "D:/veri/prostat_proje"
  Mac/Linux          : export PROSTAT_VERI=~/Desktop/prostat_proje
"""
import os

VERI_KOK = (os.environ.get('PROSTAT_VERI')
            or ('C:/prostat_proje' if os.name == 'nt' else os.path.expanduser('~/prostat_proje'))).replace('\\', '/')
