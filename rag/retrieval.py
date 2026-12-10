
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.vectorstore import search_by_embedding


# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_MODEL = "gemini-embedding-001"

DEFAULT_TOP_K = 3

# Nilai awal, nantinya harus dikalibrasi
MIN_SCORE = 0.60


# ============================================================
# 2. SETUP GEMINI
# ============================================================

load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY tidak ditemukan di file .env."
    )

client_gemini = genai.Client(
    api_key=API_KEY
)


# ============================================================
# 3. EMBEDDING PERTANYAAN
# ============================================================

def buat_embedding_query(query):
    """
    Mengubah pertanyaan pelanggan
    menjadi embedding menggunakan Gemini.
    """

    response = client_gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    if not response.embeddings:
        raise RuntimeError(
            "Gemini gagal menghasilkan embedding query."
        )

    return response.embeddings[0].values


# ============================================================
# 4. RETRIEVAL DARI CHROMADB
# ============================================================

def retrieve_context(
    query,
    top_k=DEFAULT_TOP_K,
    min_score=MIN_SCORE
):
    """
    Mengambil informasi paling relevan
    dari Knowledge Base menggunakan ChromaDB.
    """

    query = str(query).strip()

    if not query:
        raise ValueError(
            "Pertanyaan tidak boleh kosong."
        )

    if top_k < 1:
        raise ValueError(
            "top_k minimal bernilai 1."
        )

    # Membuat embedding pertanyaan
    query_embedding = buat_embedding_query(query)

    # Mencari dokumen pada ChromaDB
    results = search_by_embedding(
        query_embedding=query_embedding,
        top_k=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    ids = results["ids"][0]

    daftar_hasil = []

    # Mengubah distance menjadi similarity
    for doc_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances
    ):

        distance = float(distance)

        # ChromaDB menggunakan cosine distance
        similarity = 1.0 - distance

        daftar_hasil.append({
            "id": doc_id,
            "document": document,
            "metadata": metadata or {},
            "distance": distance,
            "similarity": similarity
        })

    # Mengambil dokumen yang melewati threshold
    hasil_relevan = [
        item for item in daftar_hasil
        if item["similarity"] >= min_score
    ]

    # Menyusun konteks untuk Gemini
    context_parts = []

    for item in hasil_relevan:

        section = item["metadata"].get(
            "section",
            "Informasi Toko"
        )

        context_parts.append(
            f"[Sumber: {section}]\n"
            f"{item['document']}"
        )

    context = "\n\n".join(context_parts)

    best_score = (
        daftar_hasil[0]["similarity"]
        if daftar_hasil else None
    )

    return {
        "query": query,
        "is_relevant": len(hasil_relevan) > 0,
        "best_score": best_score,
        "context": context,
        "results": daftar_hasil,
        "relevant_results": hasil_relevan
    }


# ============================================================
# 5. PENGUJIAN RETRIEVAL MANDIRI
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("TEST RETRIEVAL - BY.FICLO")
    print("=" * 55)

    while True:

        pertanyaan = input(
            "\nPertanyaan pelanggan: "
        ).strip()

        if pertanyaan.lower() in ["exit", "keluar"]:
            print("Pengujian selesai.")
            break

        try:

            hasil = retrieve_context(pertanyaan)

            print("\n" + "-" * 55)
            print("HASIL RETRIEVAL")
            print("-" * 55)

            print(
                f"Best Similarity Score: "
                f"{hasil['best_score']:.4f}"
                if hasil["best_score"] is not None
                else "Best Similarity Score: Tidak tersedia"
            )

            print(
                f"Status Relevansi: "
                f"{hasil['is_relevant']}"
            )

            for i, item in enumerate(
                hasil["results"], start=1
            ):

                print(f"\nDokumen {i}")

                print(
                    "Section:",
                    item["metadata"].get("section")
                )

                print(
                    f"Similarity: "
                    f"{item['similarity']:.4f}"
                )

                print("Isi:", item["document"])

            if hasil["is_relevant"]:

                print("\nKONTEKS TERPILIH:")
                print(hasil["context"])

            else:

                print(
                    "\n[INFO] Tidak ditemukan informasi "
                    "yang cukup relevan."
                )

        except Exception as e:

            print("\n[ERROR]", e)
