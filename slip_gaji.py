"""
slip_gaji.py
Generate PDF slip gaji per-karyawan dari template asli `slip_gaji_template.docx`
(hasil isi ulang HUSNI.docx yang sudah ditambahkan placeholder Jinja, tanpa baris Status).

Alur: docxtpl isi placeholder -> simpan .docx sementara -> convert ke PDF
pakai Microsoft Word lewat docx2pdf -> baca hasilnya sebagai BytesIO.

WAJIB ada di komputer/server:
    - Microsoft Word ter-install (dipakai docx2pdf lewat COM automation)
    - pip install docxtpl docx2pdf pywin32

Catatan: docx2pdf HANYA jalan di Windows (atau macOS dengan Word ter-install).
Kalau nanti deploy ke server Linux, pendekatan ini tidak akan jalan lagi
(harus balik ke reportlab atau install LibreOffice di server Linux tsb).
"""
import io
import os
import tempfile
import threading
from datetime import datetime

from docxtpl import DocxTemplate
from docx2pdf import convert

try:
    import pythoncom
    _HAS_PYTHONCOM = True
except ImportError:
    _HAS_PYTHONCOM = False

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "slip_gaji_template.docx")

BULAN = ["", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
         "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

# docx2pdf pakai COM (Word) yang tidak thread-safe kalau dipanggil bersamaan
# dari beberapa request Flask sekaligus -> pakai lock supaya convert dilakukan
# satu per satu.
_convert_lock = threading.Lock()


def _fmt_tgl(iso_str: str, with_year: bool = True) -> str:
    """'2026-04-01' -> '1 April 2026' (atau '1 April' kalau with_year=False)"""
    try:
        d = datetime.strptime(iso_str, "%Y-%m-%d")
        return f"{d.day} {BULAN[d.month]}" + (f" {d.year}" if with_year else "")
    except Exception:
        return iso_str


def _fmt_periode(tgl_awal: str, tgl_akhir: str) -> tuple:
    """Kalau tahun awal & akhir sama, tanggal awal tidak usah pakai tahun."""
    try:
        d1 = datetime.strptime(tgl_awal, "%Y-%m-%d")
        d2 = datetime.strptime(tgl_akhir, "%Y-%m-%d")
        sama_tahun = d1.year == d2.year
    except Exception:
        sama_tahun = False
    return _fmt_tgl(tgl_awal, with_year=not sama_tahun), _fmt_tgl(tgl_akhir, with_year=True)


def _rp(v) -> str:
    """Format angka ke gaya template: '3.080.000,-' (tanpa 'Rp' di depan,
    karena label 'Rp' sudah ada di template)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = 0
    return f"{v:,.0f},-".replace(",", ".")


def _lembur_fmt(row: dict) -> str:
    return row.get("lembur_fmt") or "0j 0m"


def build_context(row: dict, tgl_awal: str, tgl_akhir: str, no: int = None,
                   jabatan: str = None,
                   penyesuaian: float = 0, potongan_pinjaman: float = 0) -> dict:
    """
    row: satu baris dict hasil get_laporan_gaji(), berisi antara lain:
         nama, nip, divisi, gaji_kotor, masuk, izin_sakit, lupa_absen,
         terlambat, lembur_jam, lembur_fmt, potongan_lupa, potongan_terlambat,
         bonus_lembur, total_terima

    penyesuaian / potongan_pinjaman: item manual yang belum ada di sistem
    (mis. "Perbaikan Absensi" / "Potongan Pinjaman") — default 0.
    """
    gaji_pokok   = row.get("gaji_kotor", 0)
    upah_lembur  = row.get("bonus_lembur", 0)
    total_pendapatan = gaji_pokok + upah_lembur + penyesuaian

    potongan_lupa      = row.get("potongan_lupa", 0)
    potongan_terlambat = row.get("potongan_terlambat", 0)
    total_potongan = potongan_lupa + potongan_terlambat + potongan_pinjaman

    total_terima = total_pendapatan - total_potongan

    tgl_awal_fmt, tgl_akhir_fmt = _fmt_periode(tgl_awal, tgl_akhir)

    return dict(
        tgl_awal=tgl_awal_fmt,
        tgl_akhir=tgl_akhir_fmt,
        no=row.get("nip") or no or row.get("no", "-"),
        nama=row.get("nama", "-"),
        jabatan=jabatan or row.get("divisi", "-"),
        masuk=row.get("masuk", 0),
        izin_sakit=row.get("izin_sakit", 0),
        lupa_absen=row.get("lupa_absen", 0),
        terlambat=row.get("terlambat", 0),
        lembur_jam=_lembur_fmt(row),
        gaji_pokok=_rp(gaji_pokok),
        upah_lembur=_rp(upah_lembur),
        penyesuaian=_rp(penyesuaian),
        total_pendapatan=_rp(total_pendapatan),
        potongan_lupa=_rp(potongan_lupa),
        potongan_terlambat=_rp(potongan_terlambat),
        potongan_pinjaman=_rp(potongan_pinjaman),
        total_potongan=_rp(total_potongan),
        total_terima=_rp(total_terima),
    )


def build_slip_gaji_pdf(row: dict, tgl_awal: str, tgl_akhir: str, no: int = None,
                        jabatan: str = None,
                        penyesuaian: float = 0, potongan_pinjaman: float = 0) -> io.BytesIO:
    """Isi template docx lalu convert ke PDF pakai Word (docx2pdf), kembalikan BytesIO."""
    ctx = build_context(row, tgl_awal, tgl_akhir, no, jabatan,
                        penyesuaian, potongan_pinjaman)

    tpl = DocxTemplate(TEMPLATE_PATH)
    tpl.render(ctx)

    with tempfile.TemporaryDirectory() as tmp:
        docx_path = os.path.join(tmp, "slip.docx")
        pdf_path  = os.path.join(tmp, "slip.pdf")
        tpl.save(docx_path)

        com_ready = False
        try:
            with _convert_lock:
                # Setiap thread Flask yang manggil COM (Word) wajib
                # CoInitialize dulu, kalau tidak akan error random
                # "CoInitialize has not been called" di sebagian request.
                if _HAS_PYTHONCOM:
                    pythoncom.CoInitialize()
                    com_ready = True
                convert(docx_path, pdf_path)
        except Exception as e:
            raise RuntimeError(
                f"Gagal convert docx ke PDF lewat Microsoft Word. "
                f"Pastikan MS Word ter-install & tidak sedang dalam mode trial/expired. "
                f"Detail: {e}"
            )
        finally:
            if com_ready:
                pythoncom.CoUninitialize()

        if not os.path.exists(pdf_path):
            raise RuntimeError("Convert selesai tapi file PDF tidak ditemukan.")

        with open(pdf_path, "rb") as f:
            buf = io.BytesIO(f.read())
        buf.seek(0)
        return buf