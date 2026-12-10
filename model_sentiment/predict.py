"""
Fungsi prediksi sentimen untuk digunakan oleh FastAPI.

Model dimuat secara lazy (saat pertama kali dipakai), sehingga
aplikasi FastAPI tetap dapat di-import sebelum model dilatih.
"""

from pathlib import Path
import joblib

from model_sentiment.preprocessing import normalize_review


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "sentiment_model.joblib"

_model = None


def load_model():
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model sentimen belum ditemukan: {MODEL_PATH}. "
                "Jalankan python -m scripts.train_sentiment terlebih dahulu."
            )

        _model = joblib.load(MODEL_PATH)

        if not hasattr(_model, "predict_proba"):
            raise TypeError(
                "Model tidak mendukung predict_proba."
            )

    return _model


def prediksi_sentimen(ulasan):
    """Memprediksi label sentimen dan probabilitas kelas."""
    teks = normalize_review(ulasan)

    if not teks:
        raise ValueError("Ulasan tidak boleh kosong.")

    model = load_model()

    probabilities = model.predict_proba([teks])[0]
    labels = model.classes_

    best_index = int(probabilities.argmax())
    best_label = str(labels[best_index])

    probability_by_label = {
        str(label): round(float(prob), 4)
        for label, prob in zip(labels, probabilities)
    }

    return {
        "sentimen": best_label,
        "confidence": round(float(probabilities[best_index]), 4),
        "probabilitas": probability_by_label,
    }
