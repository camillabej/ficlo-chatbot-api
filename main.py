import csv
import json
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from model_intent.predict import prediksi_pesan, AMBANG
from model_sentiment.predict import prediksi_sentimen
from chatbot_florist import jawab
from datetime import datetime, timedelta, timezone
from pathlib import Path

FAQ = json.loads(
    (Path(__file__).resolve().parent / "model" / "faq_answers.json").read_text(encoding="utf-8")
)
INTENT_DI_LUAR_TOPIK = "INT-016"
WIB = timezone(timedelta(hours=7))
LOG_PATH = Path(__file__).resolve().parent / "logs" / "percakapan.csv"


def toko_buka():
    # Senin-Sabtu 08.00-20.00 WIB (tanggal merah belum diperhitungkan)
    t = datetime.now(WIB)
    return t.weekday() <= 5 and 8 <= t.hour < 20


def pilih_jawaban(intent, dialihkan):
    if dialihkan:
        data = FAQ["FALLBACK"]
        return data["answer"], bool(data["escalate"])
    data = FAQ[intent]
    jawaban = data["answer"]
    if "answer_open" in data and toko_buka():
        jawaban = data["answer_open"]
    return jawaban, bool(data["escalate"])

app = FastAPI(title="by.ficlo Chatbot API", version="1.1")

# Agar website (alamat berbeda) boleh memanggil API ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(RequestValidationError)
async def handler_input_salah(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "input_tidak_valid",
                 "pesan": ("Periksa format JSON. Gunakan field 'text' untuk /predict-intent, "
                           "'pesan' untuk /chat, atau 'ulasan' untuk /v1/sentiment. "
                           "Teks tidak boleh kosong dan harus memenuhi batas panjang endpoint.")},
    )


class PermintaanIntent(BaseModel):
    text: str = Field(..., max_length=500, description="Pesan dari pengguna")

    @field_validator("text")
    @classmethod
    def tidak_boleh_kosong(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("text tidak boleh kosong")
        return v


class HasilIntent(BaseModel):
    intent: str
    confidence: float
    dialihkan_ke_admin: bool
    di_luar_topik: bool
    jawaban: str
    escalate: bool


# Chatbot: model intent + FAQ + RAG/Gemini + rekomendasi (chatbot_florist.py)
class ChatRequest(BaseModel):
    pesan: str = Field(..., min_length=1, max_length=500, description="Pesan pelanggan kepada chatbot")
    session_id: Optional[str] = Field(
        None, max_length=100,
        description="Opsional. ID unik per pengunjung agar alur rekomendasi tidak tercampur antar pelanggan."
    )

    @field_validator("pesan")
    @classmethod
    def validasi_pesan(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Pesan tidak boleh kosong")
        return v


class ChatResponse(BaseModel):
    jawaban: str


def simpan_log(pesan, jawaban):
    """Menyimpan setiap percakapan ke logs/percakapan.csv (waktu, pesan, jawaban)."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    baru = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        tulis = csv.writer(f)
        if baru:
            tulis.writerow(["waktu", "pesan", "jawaban"])
        tulis.writerow([datetime.now(WIB).isoformat(timespec="seconds"), pesan, jawaban])


# Model sentimen (dibuat oleh Angel) untuk ulasan pelanggan
class PermintaanSentimen(BaseModel):
    ulasan: str = Field(..., min_length=1, max_length=2000, description="Ulasan dari pelanggan")

    @field_validator("ulasan")
    @classmethod
    def validasi_ulasan(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Ulasan tidak boleh kosong.")
        return v


class HasilSentimen(BaseModel):
    sentimen: str
    confidence: float
    probabilitas: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "ambang_confidence": AMBANG, "service": "by.ficlo Chatbot API"}


@app.post("/predict-intent", response_model=HasilIntent)
def predict_intent(req: PermintaanIntent):
    try:
        hasil = prediksi_pesan(req.text)
    except Exception:
        raise HTTPException(status_code=500, detail="Model gagal memproses pesan.")
    dialihkan = hasil["dialihkan_ke_admin"]
    jawaban, escalate = pilih_jawaban(hasil["intent"], dialihkan)
    return {
        "intent": hasil["intent"],
        "confidence": round(hasil["confidence"], 4),
        "dialihkan_ke_admin": dialihkan,
        "di_luar_topik": hasil["intent"] == INTENT_DI_LUAR_TOPIK and not dialihkan,
        "jawaban": jawaban,
        "escalate": escalate,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        jawaban = jawab(req.pesan, req.session_id)
        if not jawaban:
            raise ValueError("Chatbot tidak menghasilkan jawaban.")
    except Exception as e:
        print(f"[CHAT ERROR] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Chatbot gagal memproses pesan.")
    try:
        simpan_log(req.pesan, jawaban)
    except Exception as e:
        # Log gagal disimpan tidak boleh menggagalkan jawaban ke pelanggan
        print(f"[LOG ERROR] {type(e).__name__}: {e}")
    return ChatResponse(jawaban=jawaban)


@app.post("/v1/sentiment", response_model=HasilSentimen)
def sentiment(req: PermintaanSentimen):
    try:
        hasil = prediksi_sentimen(req.ulasan)
        return HasilSentimen(**hasil)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model sentimen belum tersedia.")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        print(f"[SENTIMENT ERROR] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Model sentimen gagal memproses ulasan.")