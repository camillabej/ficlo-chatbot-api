import re
from sklearn.base import BaseEstimator, TransformerMixin

# Kamus normalisasi kata tidak baku
KAMUS = {'ga': 'tidak', 'gak': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak', 'engga': 'tidak', 'enggak': 'tidak',
         'gk': 'tidak', 'tdk': 'tidak', 'gabisa': 'tidak bisa',
         'brp': 'berapa', 'berapaan': 'berapa', 'gimana': 'bagaimana', 'gmn': 'bagaimana', 'kpn': 'kapan', 'dmn': 'dimana',
         'yg': 'yang', 'dgn': 'dengan', 'tp': 'tapi', 'bs': 'bisa', 'kalo': 'kalau', 'klo': 'kalau',
         'udh': 'sudah', 'udah': 'sudah', 'sdh': 'sudah', 'blm': 'belum', 'pake': 'pakai',
         'rek': 'rekening', 'trf': 'transfer', 'tf': 'transfer', 'rb': 'ribu',
         'kk': 'kak', 'kakak': 'kak', 'admin': 'min', 'ongkos': 'ongkir',
         'open': 'buka', 'order': 'pesan', 'orderan': 'pesanan', 'stock': 'stok', 'password': 'sandi', 'pwd': 'sandi', 'no': 'nomor',
         'dong': '', 'deh': '', 'sih': '', 'nih': '', 'ya': '', 'yaa': '', 'lah': ''}



# 1. PREPROCESSING TEKS
def normalize(text):
    t = str(text).lower()

    # Normalisasi nomor pesanan
    t = re.sub(r'bf-?\d{8,}', ' kodepesanan ', t)

    # Normalisasi nominal uang
    t = re.sub(
        r'\d+[.,]?\d*\s*(rb|ribu|k|jt|juta)\b',
        ' nominal ',
        t)

    # Normalisasi format jam
    t = re.sub(r'\b\d{1,2}[.:]\d{2}\b', ' jamangka ', t)

    # Normalisasi angka lainnya
    t = re.sub(r'\d+', ' angka ', t)

    # Cleaning teks
    t = re.sub(r'(.)\1{2,}', r'\1', t)
    t = re.sub(r'[^a-z\s]', ' ', t)

    # Normalisasi kata tidak baku
    tokens = [KAMUS.get(w, w) for w in t.split()]

    return ' '.join(' '.join(tokens).split())


# 2. TRANSFORMER NORMALISASI
class TextNormalizer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize(x) for x in X]