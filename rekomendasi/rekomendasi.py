"""
Fitur Tanya Rekomendasi untuk chatbot by.ficlo (berbasis aturan, tanpa training).

Data:
- data/produk.csv     : katalog asli dari tim Data Science.
- data/produk_tag.csv : tema, momen, dan warna tiap produk.
                        SEMENTARA, dibuat dari nama dan deskripsi produk.
                        Ganti dengan aturan dari tim Data Science bila sudah ada.

Alur: saring produk aktif yang stoknya ada dan harganya masuk budget,
lalu urutkan berdasarkan kecocokan momen, tema, dan warna. Tampilkan maks 3.

Kolom Persen_Margin TIDAK dibaca, jadi tidak mungkin tampil ke pelanggan.
"""

import csv
import re
from pathlib import Path

FOLDER_DATA = Path(__file__).resolve().parent.parent / "data" / "data_reko"
PRODUK_CSV = FOLDER_DATA / "produk.csv"
TAG_CSV = FOLDER_DATA / "produk_tag.csv"


# Kamus kata kunci (bahasa pelanggan -> nilai baku)
TEMA = {
    "romantis": ["romantis", "romantic", "pacar", "kekasih", "cinta", "sayang"],
    "manis": ["manis", "pastel", "lembut", "cute", "imut", "soft", "hangat"],
    "elegan": ["elegan", "mewah", "classy", "anggun", "formal", "eksklusif"],
    "ceria": ["ceria", "cerah", "colorful", "warna-warni", "happy", "seru", "fun"],
    "simple": ["simple", "simpel", "minimalis", "sederhana", "polos"],
}
MOMEN = {
    "ulang tahun": ["ulang tahun", "ultah", "birthday", "bday"],
    "wisuda": ["wisuda", "lulus", "graduation", "sidang"],
    "anniversary": ["anniversary", "anniv", "hari jadi", "jadian"],
    "valentine": ["valentine"],
    "hari ibu": ["hari ibu", "mama", "mamah"],
    "pernikahan": ["nikah", "pernikahan", "wedding", "lamaran"],
    "grand opening": ["grand opening", "pembukaan", "peresmian", "opening"],
}
WARNA = ["merah", "pink", "biru", "putih", "kuning", "ungu", "hijau", "cokelat", "oranye", "hitam"]
BEBAS = ["terserah", "bebas", "apa saja", "apa aja", "gak ada", "ga ada", "gaada", "gada", "nggak ada", "ngga ada", "engga ada",
         "enggak ada", "gk ada", "g ada", "belum ada", "belum tau", "belum tahu", "blum tau",
         "blm tau", "gatau", "ga tau", "gak tau", "nggak tau", "ngga tau", "engga tau",
         "tidak tahu", "belum pasti", "fleksibel",
         "tidak ada", "tanpa budget", "berapa aja", "berapa saja", "unlimited", "no limit"]
TANPA_BATAS = 10**12  # dipakai bila pelanggan tidak punya batas budget
BATAL = ["batal", "tidak jadi", "gak jadi", "ga jadi", "cancel"]


def _ada(teks, kata):
    """Cocokkan kata utuh (agar 'ibu' tidak cocok dengan 'ribu')."""
    return re.search(r"(?<!\w)" + re.escape(kata) + r"(?!\w)", teks) is not None


def _cari(teks, kamus):
    for nilai, daftar in kamus.items():
        if any(_ada(teks, k) for k in daftar):
            return nilai
    return None


def ambil_budget(teks):
    """'150 rb', '350rb', '150k', 'Rp 150.000', '150jt', '350000' -> angka rupiah.
    Mengembalikan None bila tidak ada angka yang valid atau angkanya negatif."""
    t = (teks or "").lower()
    if re.search(r"-\s*\d", t):
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(juta|jt)(?!\w)", t)
    if m:
        return int(float(m.group(1).replace(",", ".")) * 1_000_000)
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(ribu|rb|k)(?!\w)", t)
    if m:
        return int(float(m.group(1).replace(",", ".")) * 1_000)
    m = re.search(r"(\d{1,3}(?:\.\d{3})+|\d{4,})", t)
    if m:
        return int(m.group(1).replace(".", "")) or None
    return None


KATA_REKOMENDASI = [
    "rekomendasi", "rekomen", "rekom", "saran", "sarankan", "usul", "pilihin", "pilihkan",
    "cocok", "bagusnya", "enaknya", "yang bagus", "mending", "budget", "bajet", "dana",
    "kado", "hadiah", "ide",
]


KATA_REKOMENDASI_JELAS = [
    "rekomendasi", "rekomendasiin", "rekomen", "rekomenin", "rekom", "rekomin",
    "saran", "sarankan", "sarannya", "pilihin", "pilihkan", "usul",
    "bingung pilih", "bingung mau pilih", "bingung milih", "bingung mau beli",
    "bingung buket", "bingung mau buket", "bingung kado",
]


def minta_rekomendasi_jelas(teks):
    """True bila pesan secara jelas meminta rekomendasi (mis. 'rekom buket dong').
    Dipakai walau model intent ragu atau menebak intent lain."""
    t = (teks or "").lower()
    return any(_ada(t, k) for k in KATA_REKOMENDASI_JELAS)


def minta_rekomendasi(teks):
    """True bila pesan benar-benar meminta saran produk, atau sudah menyebut
    budget/momen/tema. Dipakai agar alur rekomendasi tidak dimulai untuk
    pertanyaan lain yang kebetulan ditebak sebagai intent rekomendasi."""
    t = (teks or "").lower()
    return (any(_ada(t, k) for k in KATA_REKOMENDASI)
            or ambil_budget(t) is not None
            or _cari(t, MOMEN) is not None
            or _cari(t, TEMA) is not None)


def rupiah(n):
    return "Rp" + f"{int(n):,}".replace(",", ".")



# Katalog
def _pisah(nilai):
    return [x.strip() for x in (nilai or "").split("|") if x.strip()]


def muat_katalog(path_produk=PRODUK_CSV, path_tag=TAG_CSV):
    tag = {}
    with open(path_tag, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            tag[r["ID_Produk"]] = r

    produk = []
    with open(path_produk, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("Status", "").strip().lower() != "aktif":
                continue
            t = tag.get(r["ID_Produk"], {})
            produk.append({
                "id": r["ID_Produk"],
                "nama": r["Nama_Produk"],
                "kategori": r["Kategori_Tampilan"],
                "deskripsi": r["Deskripsi_Konsumen"],
                "harga": int(float(r["Harga_Jual"])),
                "stok": int(float(r["Stok_Saat_Ini"])),
                "tema": _pisah(t.get("tema")),
                "momen": _pisah(t.get("momen")),
                "warna": _pisah(t.get("warna")),
                "foto_url": r.get("Foto_URL", ""),  # belum ada di data, diisi dari tim Full-Stack
            })
    return produk



# Validasi input (dipakai bila input datang dari form/kolom terpisah)
def validasi(budget_teks, tema, momen):
    """Mengembalikan (budget, daftar_field_error)."""
    error = []
    budget = ambil_budget(str(budget_teks or ""))
    if not budget or budget <= 0:
        error.append("budget")
    if not re.search(r"[a-zA-Z]", tema or ""):
        error.append("tema")
    if not re.search(r"[a-zA-Z]", momen or ""):
        error.append("momen")
    return budget, error


PESAN_ERROR = {
    "budget": "budget belum diisi atau tidak valid (contoh: 150 rb)",
    "tema": "tema belum diisi (contoh: romantis, manis, elegan)",
    "momen": "momen belum diisi (contoh: wisuda, ulang tahun)",
}


# Mesin rekomendasi
def _skor(p, budget, tema, momen, warna_diminta):
    cocok_momen = 0.5 if momen == "bebas" else (1.0 if momen in p["momen"] else 0.0)
    cocok_tema = 0.5 if tema == "bebas" else (1.0 if tema in p["tema"] else 0.0)
    cocok_warna = 1.0 if any(w in p["warna"] for w in warna_diminta) else 0.0
    dekat_budget = min(p["harga"] / budget, 1.0)
    skor = 0.45 * cocok_momen + 0.35 * cocok_tema + 0.10 * cocok_warna + 0.10 * dekat_budget
    return skor, cocok_momen, cocok_tema, cocok_warna


def rekomendasi(budget, tema, momen, catatan="", top=3, katalog=None):
    """
    tema dan momen boleh teks bebas dari pelanggan; dibakukan lewat kamus.
    Yang tidak dikenali dianggap 'bebas'.
    Mengembalikan dict: produk (maks `top`), di_atas_budget (True bila tidak ada
    produk dalam budget sehingga yang ditampilkan opsi termurah).
    """
    katalog = katalog if katalog is not None else muat_katalog()
    tema_baku = _cari((tema or "").lower(), TEMA) or "bebas"
    momen_baku = _cari((momen or "").lower(), MOMEN) or "bebas"
    teks_warna = f"{tema} {catatan}".lower()
    warna_diminta = [w for w in WARNA if _ada(teks_warna, w)]

    tersedia = [p for p in katalog if p["stok"] > 0]
    dalam_budget = [p for p in tersedia if p["harga"] <= budget]
    di_atas_budget = not dalam_budget
    kandidat = dalam_budget if dalam_budget else sorted(tersedia, key=lambda p: p["harga"])[:top]

    hasil = []
    for p in kandidat:
        skor, cm, ct, cw = _skor(p, budget, tema_baku, momen_baku, warna_diminta)
        if not di_atas_budget and cm == 0.0 and ct == 0.0:
            continue  # tidak nyambung sama sekali
        alasan = []
        if budget >= TANPA_BATAS:
            alasan.append(f"Harga {rupiah(p['harga'])}")
        elif p["harga"] <= budget:
            alasan.append(f"Harga {rupiah(p['harga'])}, masih dalam budget")
        else:
            alasan.append(f"Harga {rupiah(p['harga'])}, sedikit di atas budget")
        if cm == 1.0:
            alasan.append(f"Cocok untuk {momen_baku}")
        if ct == 1.0:
            alasan.append(f"Sesuai tema {tema_baku}")
        if cw:
            alasan.append("Warna sesuai permintaan Kakak")
        alasan.append("Stok tersedia")
        hasil.append({**p, "skor": round(skor, 4), "cocok_persen": round(skor * 100), "alasan": alasan})

    if not di_atas_budget:
        if budget >= TANPA_BATAS:
            # Tanpa batas budget: dahulukan yang paling cocok, lalu yang lebih lengkap/besar
            hasil.sort(key=lambda x: (-x["skor"], -x["harga"]))
        else:
            hasil.sort(key=lambda x: (-x["skor"], x["harga"]))
    hasil = hasil[:top]

    # Bila semua produk dalam budget tidak nyambung, tetap beri opsi terdekat.
    if not hasil and dalam_budget:
        for p in sorted(dalam_budget, key=lambda p: -p["harga"])[:top]:
            hasil.append({**p, "skor": 0, "cocok_persen": 0,
                          "alasan": [f"Harga {rupiah(p['harga'])}, masih dalam budget", "Stok tersedia"]})

    return {"produk": hasil, "di_atas_budget": di_atas_budget,
            "tema": tema_baku, "momen": momen_baku}


def format_jawaban(hasil, budget):
    """Jawaban teks untuk pelanggan (tanpa margin dan data penjualan)."""
    momen, tema = hasil["momen"], hasil["tema"]
    judul = momen if momen != "bebas" else "acara Kakak"
    if tema != "bebas":
        judul += f" bertema {tema}"

    if not hasil["produk"]:
        return ("Maaf Kak, saat ini stok produk sedang kosong. "
                "Silakan hubungi admin by.ficlo via WhatsApp ya.")

    teks_budget = "tanpa batas budget" if budget >= TANPA_BATAS else f"dengan budget {rupiah(budget)}"
    if hasil["di_atas_budget"]:
        baris = [f"Maaf Kak, belum ada produk dengan harga sampai {rupiah(budget)}. "
                 "Ini pilihan termurah kami yang bisa Kakak pertimbangkan:", ""]
    else:
        baris = [f"Untuk {judul} {teks_budget}, ini pilihan yang cocok untuk Kakak:", ""]

    for i, p in enumerate(hasil["produk"], 1):
        baris.append(f"{i}. {p['nama']} - {rupiah(p['harga'])}")
        baris.append(f"   {p['deskripsi']}")
        for a in p["alasan"]:
            baris.append(f"   - {a}")
        baris.append("")
    baris.append("Mau dibantu pesan, Kak? Silakan hubungi admin by.ficlo via WhatsApp ya.")
    return "\n".join(baris)


# Sesi percakapan (mengingat budget/momen/tema antar pesan)
class SesiRekomendasi:
    def __init__(self):
        self.reset()

    def reset(self):
        self.aktif = False
        self.budget = None
        self.momen = None
        self.tema = None
        self.catatan = ""
        self.ditanya = None
        self.sudah_ulang = False  # budget sudah diminta ulang sekali
        self.perkenalan = False   # tampilkan daftar kategori di balasan pertama

    def mulai(self, perkenalan=True):
        self.aktif = True
        self.perkenalan = perkenalan

    def _isi(self, pesan):
        t = pesan.lower()
        terisi = False
        b = ambil_budget(t)
        if b and self.budget is None:
            self.budget, terisi = b, True
        m = _cari(t, MOMEN)
        if m and self.momen is None:
            self.momen, terisi = m, True
        tm = _cari(t, TEMA)
        if tm and self.tema is None:
            self.tema, terisi = tm, True
        # "budget-nya nggak ada / bebas" disebut langsung, walau belum ditanya
        if (self.budget is None and any(_ada(t, k) for k in BEBAS)
                and any(_ada(t, k) for k in ["budget", "bajet", "dana", "harga"])):
            self.budget, terisi = TANPA_BATAS, True
        if not terisi and any(_ada(t, k) for k in BEBAS):
            if self.ditanya == "budget" and self.budget is None:
                self.budget, terisi = TANPA_BATAS, True
            elif self.ditanya == "momen" and self.momen is None:
                self.momen, terisi = "bebas", True
            elif self.ditanya == "tema" and self.tema is None:
                self.tema, terisi = "bebas", True
        self.catatan += " " + t
        return terisi

    def proses(self, pesan):
        """
        Mengembalikan dict:
          teks          : balasan untuk pelanggan
          produk        : daftar produk (untuk kartu di web)
          selesai       : True bila rekomendasi sudah diberikan
          lanjut_normal : True bila pesan di luar alur ini (chatbot proses normal)
        """
        t = pesan.lower()
        if any(_ada(t, k) for k in BATAL):
            self.reset()
            return {"teks": "Baik Kak, rekomendasi dibatalkan. Ada yang bisa kami bantu lagi?",
                    "produk": [], "selesai": True, "lanjut_normal": False}

        terisi = self._isi(pesan)
        if terisi and self.ditanya is None:
            # Pelanggan sudah menyebut budget/momen/gaya -> tidak perlu daftar kategori lagi
            self.perkenalan = False
        # Pertanyaan lain (mis. "jam buka kapan?") atau sudah diminta ulang sekali
        # -> keluar dari alur rekomendasi, chatbot memproses pesan seperti biasa.
        if not terisi and self.ditanya is not None and ("?" in pesan or self.sudah_ulang):
            self.reset()
            return {"teks": "", "produk": [], "selesai": False, "lanjut_normal": True}
        if not terisi and self.ditanya == "budget":
            self.sudah_ulang = True
            return {"teks": ("Untuk budget, mohon sebutkan angkanya ya Kak (contoh: 150 rb). "
                             "Kalau tidak ada batas, ketik saja \"bebas\"."),
                    "produk": [], "selesai": False, "lanjut_normal": False}
        if not terisi and self.ditanya is not None:
            self.reset()
            return {"teks": "", "produk": [], "selesai": False, "lanjut_normal": True}

        if self.budget is None:
            self.ditanya = "budget"
            teks = "Budget maksimal yang Kakak siapkan berapa ya? (contoh: 150 rb)"
        elif self.momen is None:
            self.ditanya = "momen"
            teks = ("Untuk momen apa Kak? (ulang tahun, wisuda, anniversary, valentine, "
                    "hari ibu, pernikahan, atau grand opening)")
        elif self.tema is None:
            self.ditanya = "tema"
            teks = ("Kakak mau gaya buket yang seperti apa? "
                    "(romantis, manis, elegan, ceria, atau simple). "
                    "Kalau belum tahu, ketik saja \"bebas\".")
        else:
            hasil = rekomendasi(self.budget, self.tema, self.momen, self.catatan)
            teks = format_jawaban(hasil, self.budget)
            self.reset()
            return {"teks": teks, "produk": hasil["produk"], "selesai": True, "lanjut_normal": False}

        if self.perkenalan:
            self.perkenalan = False
            lanjutan = teks if teks.startswith("Kakak") else teks[0].lower() + teks[1:]
            teks = pembuka() + "\n\nSupaya bisa kami pilihkan yang paling pas, " + lanjutan
        return {"teks": teks, "produk": [], "selesai": False, "lanjut_normal": False}


def pembuka(katalog=None):
    """Daftar kategori produk yang tersedia, diambil dari data katalog."""
    katalog = katalog if katalog is not None else muat_katalog()
    kategori = []
    for p in katalog:
        if p["stok"] > 0 and p["kategori"] not in kategori:
            kategori.append(p["kategori"])
    baris = ["Boleh, Kak! 🌸 Di by.ficlo ada beberapa pilihan:"]
    baris += [f"{i}. {k}" for i, k in enumerate(kategori, 1)]
    return "\n".join(baris)



# Coba langsung (dari folder utama): python -m rekomendasi.rekomendasi
if __name__ == "__main__":
    sesi = SesiRekomendasi()
    print("Coba fitur rekomendasi. Ketik 'keluar' untuk berhenti.")
    print("Contoh: kak minta rekomendasi buket wisuda budget 350 rb")
    while True:
        pesan = input("\nPelanggan: ")
        if pesan.strip().lower() in ("keluar", "exit"):
            break
        if not sesi.aktif:
            sesi.mulai()
        out = sesi.proses(pesan)
        print("\nBot:", out["teks"] if not out["lanjut_normal"] else "(pesan di luar alur rekomendasi)")