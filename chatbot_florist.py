import os
import re
import time
import threading
import requests
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.retrieval import retrieve_context
from rag.prompts import (
    SYSTEM_PROMPT,
    FALLBACK_RAG,
    buat_prompt_rag
)
from rekomendasi.rekomendasi import (
    SesiRekomendasi,
    minta_rekomendasi,
    minta_rekomendasi_jelas
)


# ============================================================
# 1. KONFIGURASI PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY tidak ditemukan. Periksa file .env."
    )

# API Model Intent
URL_INTENT = os.getenv(
    "INTENT_API_URL",
    "http://127.0.0.1:8000/predict-intent"
)

# Model Gemini
MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

client_gemini = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=15000)
)

TIMEOUT = 5

# Intent eskalasi (perlu admin) dengan confidence di bawah angka ini
# dicek dulu lewat RAG sebelum memakai jawaban FAQ admin.
BATAS_YAKIN_ESKALASI = 0.6

# Nomor WhatsApp admin (hanya angka, diawali 62). Bisa diganti lewat .env: WA_ADMIN=62xxxx
# PASTIKAN nomor ini benar sebelum dipakai.
WA_ADMIN = os.getenv("WA_ADMIN", "62895358378840")
LINK_WA = f"https://wa.me/{WA_ADMIN}"


# Sesi fitur Tanya Rekomendasi (mengingat budget, momen, dan tema antar pesan).
# Setiap pelanggan punya sesi sendiri berdasarkan session_id dari website.
# Bila session_id tidak dikirim, dipakai satu sesi bersama "default".
SESI_DEFAULT = "default"
BATAS_SESI_DETIK = 30 * 60  # sesi yang tidak dipakai 30 menit dihapus
_sesi_rekom = {}            # session_id -> [SesiRekomendasi, waktu_terakhir_dipakai]
_kunci_sesi = threading.Lock()


def ambil_sesi(session_id=None):
    """Mengambil (atau membuat) sesi rekomendasi milik satu pelanggan."""
    sid = str(session_id).strip() if session_id else SESI_DEFAULT
    sekarang = time.time()
    with _kunci_sesi:
        # Bersihkan sesi lama agar memori server tidak terus bertambah
        for kunci in [k for k, (_, t) in _sesi_rekom.items() if sekarang - t > BATAS_SESI_DETIK]:
            del _sesi_rekom[kunci]
        if sid not in _sesi_rekom:
            _sesi_rekom[sid] = [SesiRekomendasi(), sekarang]
        _sesi_rekom[sid][1] = sekarang
        return _sesi_rekom[sid][0]


def reset_semua_sesi():
    """Menghapus semua sesi rekomendasi (dipakai saat pengujian)."""
    with _kunci_sesi:
        _sesi_rekom.clear()


# ============================================================
# 2. PEMETAAN INTENT
# ============================================================

# Intent yang lebih sesuai menggunakan RAG
# karena membutuhkan informasi detail dari Knowledge Base.

RAG_INTENTS = {
    "INT-003",  # Katalog dan produk
    "INT-012",  # Create Your Bouquet
    "INT-013",  # Rekomendasi produk (cadangan bila fitur rekomendasi tidak dipakai)
}

# Intent yang ditangani fitur Tanya Rekomendasi
INTENT_REKOMENDASI = "INT-013"

# Intent yang perlu ditangani admin.
# Daftar ini juga digunakan saat prediksi
# memiliki confidence di bawah threshold.

ADMIN_REQUIRED_INTENTS = {
    "INT-002",
    "INT-004",
    "INT-005",
    "INT-007",
    "INT-009",
    "INT-015",
    "INT-017",
    "INT-018",
    "INT-019",
    "INT-020",
}

PESAN_GAGAL = (
    "Maaf Kak, saya sedang mengalami kendala. "
    "Silakan hubungi admin by.ficlo melalui WhatsApp "
    "agar dapat dibantu lebih lanjut ya."
)


# ============================================================
# 3. MENGHUBUNGI MODEL INTENT
# ============================================================

def tanya_intent(teks):
    """
    Mengirim pesan pelanggan ke FastAPI Model Intent.
    Mengembalikan hasil prediksi dalam bentuk dictionary.
    """

    try:
        response = requests.post(
            URL_INTENT,
            json={"text": teks},
            timeout=TIMEOUT
        )

        response.raise_for_status()

        hasil = response.json()

        if not isinstance(hasil, dict):
            raise ValueError(
                "Format respons API Intent tidak valid."
            )

        return hasil

    except (requests.RequestException, ValueError) as e:

        print(f"[INFO] API Intent tidak tersedia: {e}")

        return None


# ============================================================
# 4. MEMBUAT JAWABAN MENGGUNAKAN RAG + GEMINI
# ============================================================

def jawab_dengan_rag(pesan, fallback_faq=None):
    """
    Mengambil konteks melalui ChromaDB,
    kemudian meminta Gemini menyusun jawaban.
    """

    try:

        # A. Mengambil informasi relevan dari ChromaDB
        hasil_retrieval = retrieve_context(pesan)

        print(
            "[RAG] Best Similarity Score:",
            hasil_retrieval["best_score"]
        )

        # B. Memeriksa relevansi hasil pencarian
        if not hasil_retrieval["is_relevant"]:

            print("[RAG] Tidak ditemukan konteks yang cukup relevan.")

            return fallback_faq or FALLBACK_RAG

        # C. Menyusun prompt menggunakan hasil retrieval
        prompt = buat_prompt_rag(
            pertanyaan=pesan,
            context=hasil_retrieval["context"]
        )

        # D. Mengirim konteks kepada Gemini
        response = client_gemini.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3
            )
        )

        jawaban = response.text

        if not jawaban or not jawaban.strip():

            return fallback_faq or PESAN_GAGAL

        print("[RAG] Jawaban berhasil dibuat oleh Gemini.")

        return jawaban.strip()

    except Exception as e:

        print(f"[RAG ERROR] {type(e).__name__}: {e}")

        return fallback_faq or PESAN_GAGAL



# ============================================================
# 5. ROUTING CHATBOT
# ============================================================

def tambah_link_wa(teks):
    """
    Link WhatsApp hanya muncul saat bot mengarahkan pelanggan ke admin.
    - Merapikan link wa.me yang berisi tanda hubung (tidak bisa dibuka).
    - Bila jawaban menyebut admin/WhatsApp tetapi belum ada link, link ditambahkan di akhir.
    """
    if not teks:
        return teks

    teks = re.sub(
        r"wa\.me/[\d\-\s]+\d",
        lambda m: re.sub(r"[\-\s]", "", m.group(0)),
        teks
    )

    menyebut_admin = re.search(r"admin|whatsapp", teks, re.IGNORECASE)

    if menyebut_admin and "wa.me/" not in teks:
        teks = f"{teks}\n\nHubungi admin via WhatsApp: {LINK_WA}"

    return teks


def jawab(pesan, session_id=None):
    """
    Jawaban akhir untuk pelanggan: hasil routing chatbot,
    ditambah link WhatsApp admin bila bot mengarahkan ke admin.
    session_id memisahkan alur rekomendasi antar pelanggan (opsional).
    """
    return tambah_link_wa(_jawab_inti(pesan, session_id))


def _jawab_inti(pesan, session_id=None):
    """
    Mengatur alur chatbot berdasarkan hasil Model Intent.

    1. FAQ dikenali     -> Rule-based
    2. Pertanyaan RAG  -> ChromaDB + Gemini
    3. Perlu admin     -> Eskalasi
    4. Di luar topik   -> Penolakan
    """

    pesan = str(pesan).strip()

    if not pesan:
        return "Silakan ketik pertanyaan Kakak ya."

    sesi_rekom = ambil_sesi(session_id)

    # A0. Jika pelanggan sedang di tengah alur rekomendasi,
    #     teruskan pesannya ke fitur rekomendasi.
    if sesi_rekom.aktif:
        out = sesi_rekom.proses(pesan)
        if not out["lanjut_normal"]:
            print("[ROUTING] Melanjutkan alur Tanya Rekomendasi.")
            return out["teks"]
        # Pesan di luar alur rekomendasi -> proses seperti biasa

    # A. Prediksi menggunakan Model Intent
    hasil = tanya_intent(pesan)

    # B. Jika API Intent tidak aktif,
    #    coba proses pertanyaan melalui RAG.
    if hasil is None:

        print("[ROUTING] Menggunakan RAG sebagai fallback.")

        return jawab_dengan_rag(pesan)

    intent = hasil.get("intent", "")
    dialihkan = bool(
        hasil.get("dialihkan_ke_admin", False)
    )
    di_luar_topik = bool(
        hasil.get("di_luar_topik", False)
    )
    escalate = bool(
        hasil.get("escalate", False)
    )

    jawaban_faq = hasil.get("jawaban")

    print(
        f"[INTENT] {intent} | "
        f"Confidence: {hasil.get('confidence', 0):.4f}"
    )

    # C. Pertanyaan di luar konteks
    if di_luar_topik:

        print("[ROUTING] Pertanyaan di luar konteks.")

        return jawaban_faq or FALLBACK_RAG

    # C2. Permintaan rekomendasi yang jelas (mis. "rekom buket dong"),
    #     atau intent rekomendasi yang sudah menyebut budget/momen/gaya,
    #     tetap masuk fitur Tanya Rekomendasi walau model intent ragu.
    if minta_rekomendasi_jelas(pesan) or (
        intent == INTENT_REKOMENDASI and minta_rekomendasi(pesan)
    ):

        print("[ROUTING] Permintaan rekomendasi terdeteksi. Menggunakan fitur Tanya Rekomendasi.")

        sesi_rekom.mulai()

        return sesi_rekom.proses(pesan)["teks"]

    
    # D. Confidence rendah
    if dialihkan:

        print(
            "[ROUTING] Confidence di bawah threshold. "
            "Memeriksa relevansi melalui RAG."
        )

        return jawab_dengan_rag(pesan)


    # E0. Permintaan rekomendasi produk -> fitur Tanya Rekomendasi
    #     Hanya bila pesannya memang meminta saran produk; selain itu
    #     tetap dijawab RAG (INT-013 masih ada di RAG_INTENTS).
    if intent == INTENT_REKOMENDASI and minta_rekomendasi(pesan):

        print("[ROUTING] Menggunakan fitur Tanya Rekomendasi.")

        sesi_rekom.mulai()

        return sesi_rekom.proses(pesan)["teks"]

    # E. Intent yang membutuhkan pencarian informasi KB
    if intent in RAG_INTENTS:

        print("[ROUTING] Menggunakan RAG + Gemini.")

        return jawab_dengan_rag(
            pesan,
            fallback_faq=jawaban_faq
        )

    # F. Intent yang membutuhkan penanganan admin
    if escalate:

        confidence = hasil.get("confidence", 0)

        # Model belum terlalu yakin -> cek dulu ke basis pengetahuan.
        # Bila RAG tidak menemukan info yang relevan, tetap pakai jawaban FAQ.
        if confidence < BATAS_YAKIN_ESKALASI:

            print("[ROUTING] Eskalasi dengan confidence rendah. Memeriksa melalui RAG.")

            return jawab_dengan_rag(pesan, fallback_faq=jawaban_faq)

        print("[ROUTING] Memerlukan penanganan admin.")

        return jawaban_faq or FALLBACK_RAG

    # G. FAQ yang sudah dikenali
    print("[ROUTING] Menggunakan jawaban FAQ.")

    return jawaban_faq or FALLBACK_RAG


# ============================================================
# 6. MENJALANKAN CHATBOT MELALUI TERMINAL
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("CHATBOT AI BY.FICLO")
    print("=" * 55)

    print("Chatbot siap digunakan.")
    print("Ketik 'keluar' untuk mengakhiri percakapan.")

    while True:

        pesan = input("\nPelanggan: ")

        if pesan.strip().lower() in ["keluar", "exit"]:
            print("\nChatbot dihentikan.")
            break

        jawaban = jawab(pesan)

        print("\nBot by.ficlo:", jawaban)