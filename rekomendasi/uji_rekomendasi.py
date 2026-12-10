"""
Menjalankan data/kasus_uji.csv terhadap fitur rekomendasi.
Cara pakai (dari folder utama): python -m rekomendasi.uji_rekomendasi
"""

import csv
from pathlib import Path

from rekomendasi.rekomendasi import validasi, rekomendasi, muat_katalog, rupiah

KASUS_CSV = Path(__file__).resolve().parent.parent / "data" / "data_reko" / "kasus_uji.csv"


def jalankan():
    katalog = muat_katalog()
    lulus = 0
    with open(KASUS_CSV, encoding="utf-8", newline="") as f:
        kasus = list(csv.DictReader(f))

    for k in kasus:
        budget, error = validasi(k["budget"], k["tema"], k["momen"])
        if error:
            hasil_status = "ditolak"
            detail = "field error: " + "|".join(error)
        else:
            hasil_status = "ok"
            h = rekomendasi(budget, k["tema"], k["momen"], k["catatan"], katalog=katalog)
            nama = ", ".join(f"{p['nama']} ({rupiah(p['harga'])})" for p in h["produk"])
            detail = ("[di atas budget] " if h["di_atas_budget"] else "") + nama

        harapan_error = sorted(x for x in k["field_error"].split("|") if x)
        sesuai = hasil_status == k["harapan"] and (hasil_status == "ok" or sorted(error) == harapan_error)
        lulus += sesuai
        print(f"{k['id']} {'LULUS' if sesuai else 'GAGAL'} | harapan={k['harapan']:<7} hasil={hasil_status:<7} | {detail}")

    print(f"\nLulus {lulus} dari {len(kasus)} kasus")


if __name__ == "__main__":
    jalankan()