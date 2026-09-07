"""
slip_gaji.py (versi FIX: LibreOffice headless, bukan Word COM)

Kenapa diganti dari docx2pdf ke LibreOffice:
- docx2pdf butuh MS Word jalan lewat COM automation, yang cuma stabil
  kalau ada sesi Windows desktop yang AKTIF (nggak di-lock, nggak RDP
  disconnect). Kalau sesi ter-disconnect, Word tetap "jalan" tapi
  render font/spacing-nya jadi rusak (huruf jadi renggang-renggang).
- LibreOffice --headless didesain buat dipanggil dari command line /
  server tanpa butuh sesi desktop aktif sama sekali, jadi jauh lebih
  stabil untuk dipanggil dari Flask yang jalan terus-menerus.

WAJIB ada di komputer/server:
    - LibreOffice ter-install (https://www.libreoffice.org/)
    - Font Carlito & Caladea ter-install (pengganti open-source yang
      metric-compatible untuk Calibri & Cambria, biar layout & spacing
      di PDF persis sama kayak yang didesain pakai Word)
    - pip install docxtpl   (docx2pdf sudah TIDAK dipakai lagi)
"""
import io
import os
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime

from docxtpl import DocxTemplate

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "slip_gaji_template.docx")

BULAN = ["", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
         "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

# LibreOffice nggak suka dipanggil bersamaan dari banyak proses/thread
# sekaligus (bisa saling rebutan profile/lock file) -> tetap pakai lock
# supaya convert dilakukan satu per satu, sama seperti versi lama.
_convert_lock = threading.Lock()


def _find_soffice() -> str:
    """Cari path executable LibreOffice (soffice.exe di Windows)."""
    # 1) kalau sudah ada di PATH
    found = shutil.which("soffice") or shutil.which("soffice.exe")
    if found:
        return found

    # 2) lokasi default instalasi LibreOffice di Windows
    kandidat = [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ]
    for path in kandidat:
        if os.path.exists(path):
            return path

    raise RuntimeError(
        "LibreOffice (soffice) tidak ditemukan. Pastikan sudah ter-install "
        "dan/atau tambahkan folder 'LibreOffice\\program' ke PATH."
    )


def _fmt_tgl(iso_str: str, with_year: bool = True) -> str:
    try:
        d = datetime.strptime(iso_str, "%Y-%m-%d")
        return f"{d.day} {BULAN[d.month]}" + (f" {d.year}" if with_year else "")
    except Exception:
        return iso_str


def _fmt_periode(tgl_awal: str, tgl_akhir: str) -> tuple:
    try:
        d1 = datetime.strptime(tgl_awal, "%Y-%m-%d")
        d2 = datetime.strptime(tgl_akhir, "%Y-%m-%d")
        sama_tahun = d1.year == d2.year
    except Exception:
        sama_tahun = False
    return _fmt_tgl(tgl_awal, with_year=not sama_tahun), _fmt_tgl(tgl_akhir, with_year=True)


def _rp(v) -> str:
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
    gaji_pokok = row.get("gaji_kotor", 0)
    upah_lembur = row.get("bonus_lembur", 0)
    total_pendapatan = gaji_pokok + upah_lembur + penyesuaian

    potongan_lupa = row.get("potongan_lupa", 0)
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
    """Isi template docx lalu convert ke PDF pakai LibreOffice headless, kembalikan BytesIO."""
    ctx = build_context(row, tgl_awal, tgl_akhir, no, jabatan,
                        penyesuaian, potongan_pinjaman)

    tpl = DocxTemplate(TEMPLATE_PATH)
    tpl.render(ctx)

    with tempfile.TemporaryDirectory() as tmp:
        docx_path = os.path.join(tmp, "slip.docx")
        pdf_path = os.path.join(tmp, "slip.pdf")
        tpl.save(docx_path)

        soffice = _find_soffice()

        try:
            with _convert_lock:
                # --headless: tanpa GUI sama sekali
                # --convert-to pdf: output format
                # --outdir: folder tujuan
                # Pakai profile terpisah per-panggilan (-env:UserInstallation)
                # supaya beberapa request bersamaan nggak rebutan lock profile.
                user_profile_dir = os.path.join(tmp, "lo_profile")
                result = subprocess.run(
                    [
                        soffice,
                        "--headless",
                        "--norestore",
                        f"-env:UserInstallation=file:///{user_profile_dir.replace(os.sep, '/')}",
                        "--convert-to", "pdf",
                        "--outdir", tmp,
                        docx_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if result.returncode != 0:
                    raise RuntimeError(result.stderr or result.stdout)
        except subprocess.TimeoutExpired:
            raise RuntimeError("Convert PDF timeout (LibreOffice tidak merespon dalam 60 detik).")
        except Exception as e:
            raise RuntimeError(
                f"Gagal convert docx ke PDF lewat LibreOffice. "
                f"Pastikan LibreOffice ter-install dan font Carlito/Caladea sudah ada. "
                f"Detail: {e}"
            )

        if not os.path.exists(pdf_path):
            raise RuntimeError("Convert selesai tapi file PDF tidak ditemukan.")

        with open(pdf_path, "rb") as f:
            buf = io.BytesIO(f.read())
        buf.seek(0)
        return buf