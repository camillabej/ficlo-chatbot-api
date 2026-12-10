
from pathlib import Path
import chromadb


# ============================================================
# 1. KONFIGURASI VECTOR DATABASE
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHROMA_PATH = ROOT / "chroma_db"

COLLECTION_NAME = "by_ficlo_kb"


# ============================================================
# 2. KONEKSI KE CHROMADB
# ============================================================

def get_collection():
    """
    Membuka database ChromaDB dan mengambil
    collection Knowledge Base by.ficlo.
    """

    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            "Database ChromaDB belum ditemukan. "
            "Jalankan scripts/build_index.py terlebih dahulu."
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collections = client.list_collections()

    collection_names = {
        item if isinstance(item, str) else item.name
        for item in collections
    }

    if COLLECTION_NAME not in collection_names:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' tidak ditemukan. "
            "Jalankan ulang build_index.py."
        )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    if collection.count() == 0:
        raise ValueError(
            "Collection Knowledge Base masih kosong."
        )

    return collection


# ============================================================
# 3. MENCARI DATA BERDASARKAN EMBEDDING
# ============================================================

def search_by_embedding(query_embedding, top_k=3):
    """
    Mencari dokumen paling relevan
    berdasarkan embedding pertanyaan.
    """

    if not query_embedding:
        raise ValueError("Query embedding tidak boleh kosong.")

    if top_k < 1:
        raise ValueError("top_k minimal bernilai 1.")

    collection = get_collection()

    jumlah_data = collection.count()

    jumlah_hasil = min(top_k, jumlah_data)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=jumlah_hasil,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results
