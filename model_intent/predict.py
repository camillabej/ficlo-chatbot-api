import os
import sys
from pathlib import Path

import joblib
import numpy as np

# Supaya feature_extraction.py dan preprocessing.py bisa ditemukan saat model dimuat
FOLDER_INI = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER_INI))

PATH_MODEL = FOLDER_INI.parent / "model" / "intent_mlp_gen_ai.joblib"
AMBANG = float(os.getenv("AMBANG_CONFIDENCE", "0.45"))


# 1. PREDIKSI SATU PESAN
def prediksi_intent(model, teks):

    # Probabilitas tiap intent; intent terprediksi = probabilitas tertinggi
    probabilitas = model.predict_proba([teks])[0]

    k = int(np.argmax(probabilitas))
    return {'teks': teks, 'intent': str(model.classes_[k]), 'confidence': float(probabilitas[k])}


# 2. PREDIKSI BEBERAPA PESAN
def prediksi_batch(model, daftar_teks):

    daftar_teks = list(daftar_teks)          # aman untuk generator
    if not daftar_teks:                      # aman untuk daftar kosong
        return []

    # Satu kali panggilan untuk semua kalimat (jauh lebih cepat daripada satu per satu)
    probabilitas = model.predict_proba(daftar_teks)

    hasil = []
    for teks, p in zip(daftar_teks, probabilitas):
        k = int(np.argmax(p))
        hasil.append({'teks': teks, 'intent': str(model.classes_[k]), 'confidence': float(p[k])})

    return hasil


# 3. UNTUK API: model dimuat sekali, ditambah keputusan ambang
_model = joblib.load(PATH_MODEL)


def prediksi_pesan(teks, ambang=AMBANG):
    hasil = prediksi_intent(_model, teks)
    hasil['dialihkan_ke_admin'] = hasil['confidence'] < ambang
    return hasil