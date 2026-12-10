"""
Preprocessing ringan untuk teks ulasan.
Fungsi ini dipakai oleh training dan inference agar konsisten.
"""

import re
import unicodedata


def normalize_review(text):
    if text is None:
        return ""

    text = unicodedata.normalize("NFKC", str(text)).lower()

    # Hapus URL dan tag HTML, tetapi pertahankan tanda baca serta emoji
    # karena keduanya dapat membawa sinyal sentimen.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text
