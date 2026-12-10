
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import csr_matrix
from preprocessing import normalize
import numpy as np


# 1. KEYWORD FEATURES
class KeywordFeatures(BaseEstimator, TransformerMixin):
    """Fitur domain: untuk SETIAP intent, hitung berapa keyword-nya yang muncul di kalimat.
    keywords = dict {intent: [kata kunci, ...]} (isi keywords.json) -> menghasilkan 1 kolom per intent."""

    def __init__(self, keywords=None):
        self.keywords = keywords                       # simpan apa adanya

    def fit(self, X, y=None):
        daftar = self.keywords or {}
        if not isinstance(daftar, dict):               # daftar datar -> dianggap satu kelompok
            daftar = {'semua': list(daftar)}
        self.intent_ = sorted(daftar)
        # normalisasi kata kunci sekali saja, buang yang kosong
        self.kata_kunci_ = {i: [normalize(k) for k in daftar[i] if normalize(k)] for i in self.intent_}
        return self

    def transform(self, X):
        hasil = []
        for teks in X:
            padded = f' {normalize(teks)} '            # spasi di tepi supaya yang dicocokkan kata utuh
            hasil.append([sum(1 for k in self.kata_kunci_[i] if f' {k} ' in padded) for i in self.intent_])
        return csr_matrix(np.array(hasil, dtype=float))


# 2. KONFIGURASI EKSTRAKSI FITUR A-F
def make_features(kind, keywords=None, kw_weight=1.0):

    # A: Word Unigram tanpa normalisasi
    if kind == "A_word_raw":
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 1)
        )

    # B: Word Unigram dengan normalisasi
    elif kind == "B_word_norm":
        return TfidfVectorizer(
            preprocessor=normalize,
            analyzer="word",
            ngram_range=(1, 1)
        )

    # C: Word N-gram (1,2) dengan normalisasi
    elif kind == "C_word12_norm":
        return TfidfVectorizer(
            preprocessor=normalize,
            analyzer="word",
            ngram_range=(1, 2)
        )

    # D: Character N-gram (2,5) dengan normalisasi
    elif kind == "D_char_norm":
        return TfidfVectorizer(
            preprocessor=normalize,
            analyzer="char",
            ngram_range=(2, 5)
        )

    # E: Gabungan Word dan Character
    elif kind == "E_word12+char":
        return FeatureUnion([
            ("word", TfidfVectorizer(
                preprocessor=normalize,
                analyzer="word",
                ngram_range=(1, 2)
            )),
            ("char", TfidfVectorizer(
                preprocessor=normalize,
                analyzer="char",
                ngram_range=(2, 5)
            ))
        ])

    # F: Gabungan Word, Character, dan Keyword
    elif kind == "F_E+keyword":
        return FeatureUnion([
            ("word", TfidfVectorizer(
                preprocessor=normalize,
                analyzer="word",
                ngram_range=(1, 2)
            )),
            ("char", TfidfVectorizer(
                preprocessor=normalize,
                analyzer="char",
                ngram_range=(2, 5)
            )),
            ("keyword", KeywordFeatures(keywords))
        ], transformer_weights={"keyword": kw_weight})

    else:
        raise ValueError(
            f"Konfigurasi fitur '{kind}' tidak ditemukan"
        )


# 3. DAFTAR KONFIGURASI FITUR
FEATURE_CONFIGS = [
    "A_word_raw",
    "B_word_norm",
    "C_word12_norm",
    "D_char_norm",
    "E_word12+char",
    "F_E+keyword"
]
