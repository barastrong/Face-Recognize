import os, pickle, json
from pathlib import Path
from datetime import datetime, date, timedelta

import numpy as np
import cv2
from dotenv import load_dotenv
import psycopg2
import psycopg2.extras

load_dotenv()

# ── InsightFace ───────────────────────────────────────────────────────────────
try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False

# ── Konstanta ─────────────────────────────────────────────────────────────────
EMBEDDINGS_PATH   = Path("registered_faces/embeddings.pkl")
FACES_DIR         = Path("registered_faces")
SIMILARITY_THRESH = float(os.getenv("SIMILARITY_THRESH", "0.40"))
DET_SIZE          = (640, 640)

# PostgreSQL — satu-satunya sumber data (user, karyawan, absensi)
DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")
DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


#  POSTGRESQL HELPERS

def get_db_connection():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASSWORD,
    )


def _append_audit_log(event_type: str, payload: dict):
    try:
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "system.log"
        entry = {
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            **payload,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[ERROR] append audit log: {e}")


def test_connection() -> dict:
    """
    Cek koneksi ke PostgreSQL dan status model InsightFace.
    Dipakai oleh endpoint /health.
    """
    result = {
        "database":   {"status": "error", "detail": ""},
        "face_model": {"status": "error", "detail": ""},
        "embeddings": {"jumlah_karyawan": 0},
    }

    # Cek PostgreSQL
    try:
        conn = get_db_connection()
        conn.close()
        result["database"] = {"status": "ok", "detail": f"Terhubung ke {DB_NAME}@{DB_HOST}:{DB_PORT}"}
    except Exception as e:
        result["database"] = {"status": "error", "detail": str(e)}

    # Face model
    result["face_model"] = {
        "status": "ok" if INSIGHTFACE_AVAILABLE else "error",
        "detail": "InsightFace buffalo_l loaded" if INSIGHTFACE_AVAILABLE
                  else "insightface tidak terinstall",
    }

    # Embeddings lokal
    if EMBEDDINGS_PATH.exists():
        with open(EMBEDDINGS_PATH, "rb") as f:
            emb = pickle.load(f)
        result["embeddings"]["jumlah_karyawan"] = len(emb)

    return result


def init_db():
    """Cek koneksi ke PostgreSQL. Untuk setup tabel jalankan: python table.py"""
    try:
        conn = get_db_connection()
        conn.close()
        print("[INFO] Koneksi PostgreSQL OK")
    except Exception as e:
        print(f"[ERROR] Koneksi PostgreSQL gagal: {e}")


def seed_admin():
    """Buat user login admin default di PostgreSQL kalau belum ada."""
    from werkzeug.security import generate_password_hash
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT id FROM "user" WHERE email = %s', ("admin@local",))
        if cur.fetchone() is None:
            cur.execute(
                'INSERT INTO "user" (username, email, password, role, nip, is_login, address) '
                'VALUES (%s, %s, %s, %s, %s, %s, %s)',
                ("admin", "admin@local", generate_password_hash("admin123"), "admin", None, False, None)
            )
            conn.commit()
            print("[INFO] Akun admin default dibuat: admin@local / admin123")
        cur.close()
        conn.close()
    except Exception as e:
        print(f"[ERROR] Gagal seed admin: {e}")

def get_users():
    """List semua user dari tabel 'user' PostgreSQL."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('SELECT id, nip, username, email, role, is_login, address FROM "user" ORDER BY id')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f"[ERROR] get_users: {e}")
        return []


def get_user_by_email(email: str):
    """Ambil user dari tabel 'user' PostgreSQL berdasarkan email."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            'SELECT id, nip, username, email, password, role, is_login, address FROM "user" WHERE email = %s',
            (email,)
        )
        row = cur.fetchone()
        cur.close(); conn.close()
        return dict(row) if row else None
    except Exception as e:
        print(f"[ERROR] get_user_by_email: {e}")
        return None


def get_user_by_id(user_id: int):
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            'SELECT id, nip, username, email, password, role, is_login, address FROM "user" WHERE id = %s',
            (user_id,)
        )
        row = cur.fetchone()
        cur.close(); conn.close()
        return dict(row) if row else None
    except Exception as e:
        print(f"[ERROR] get_user_by_id: {e}")
        return None


def tambah_user(email, username, password, role="karyawan", nip=None) -> dict:
    """Buat user login baru langsung di PostgreSQL."""
    from werkzeug.security import generate_password_hash
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT id FROM "user" WHERE email = %s', (email,))
        if cur.fetchone():
            cur.close(); conn.close()
            return {"success": False, "msg": f"Email '{email}' sudah terdaftar"}
        cur.execute(
            'INSERT INTO "user" (nip, username, email, password, role) '
            'VALUES (%s, %s, %s, %s, %s)',
            (nip, username or email, email, generate_password_hash(password), role)
        )
        conn.commit()
        cur.close(); conn.close()
        return {"success": True, "msg": f"User '{email}' berhasil dibuat"}
    except Exception as e:
        return {"success": False, "msg": str(e)}


def hapus_user(user_id: int) -> bool:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM "user" WHERE id = %s', (user_id,))
        conn.commit()
        cur.close(); conn.close()
        return True
    except Exception as e:
        print(f"[ERROR] hapus_user: {e}")
        return False

def get_karyawan_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT k.id, k.nip, k.nama, k.divisi_id, d.nama AS divisi_nama,
                   k.terdaftar, k.foto_urls
            FROM karyawan k
            LEFT JOIN divisi d ON d.id = k.divisi_id
            ORDER BY k.id
        ''')
        rows = cur.fetchall()
        cur.close(); conn.close()
        return [{
            "id":        str(r["id"]),
            "nip":       r["nip"] or "-",
            "nama":      r["nama"],
            "divisi_id": r["divisi_id"],
            "divisi":    r["divisi_nama"] or "-",
            "terdaftar": r["terdaftar"].strftime("%Y-%m-%d") if r["terdaftar"] else "",
            "foto_urls": r["foto_urls"] or [],
        } for r in rows]
    except Exception as e:
        print(f"[ERROR] get_karyawan_list: {e}")
        return []

def register_karyawan_db(nip_input: str, nama: str, divisi_id, foto_urls: list = None) -> int:
    import json
    foto_json = json.dumps(foto_urls or [])
    conn = get_db_connection()
    cur  = conn.cursor()
    cur.execute("SELECT id FROM karyawan WHERE nama = %s", (nama,))
    row = cur.fetchone()
    if row:
        karyawan_id = row[0]
        cur.execute(
            "UPDATE karyawan SET divisi_id = %s, nip = %s, foto_urls = %s WHERE id = %s",
            (divisi_id or None, nip_input or None, foto_json, karyawan_id)
        )
    else:
        cur.execute(
            "INSERT INTO karyawan (nama, nip, divisi_id, foto_urls) VALUES (%s, %s, %s, %s) RETURNING id",
            (nama, nip_input or None, divisi_id or None, foto_json)
        )
        karyawan_id = cur.fetchone()[0]
    conn.commit()
    cur.close(); conn.close()
    return karyawan_id

def delete_karyawan_db(karyawan_id: int) -> bool:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute("DELETE FROM karyawan WHERE id = %s", (karyawan_id,))
        conn.commit()
        cur.close(); conn.close()
        return True
    except Exception as e:
        print(f"[ERROR] delete_karyawan_db: {e}")
        return False

def catat_absensi(nip: str, nama: str, tipe: str, confidence: float,
                  location: str = None, shift_id: int = None) -> dict:
    try:
        karyawan_id = int(nip)   # Penyimpanan NIP
    except (ValueError, TypeError):
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute("SELECT id FROM karyawan WHERE nama = %s", (nama,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if not row:
            _append_audit_log("absensi", {
                "status": "error",
                "reason": "karyawan tidak ditemukan",
                "input_nip": nip,
                "input_nama": nama,
                "tipe": tipe,
                "location": location,
                "shift_id": shift_id,
            })
            return {"success": False, "msg": f"Karyawan {nama} tidak ditemukan"}
        karyawan_id = row[0]

    now       = datetime.now()
    tanggal   = now.date()
    waktu_str = now.strftime("%H:%M:%S")

    if location and len(location) > 255:
        location = location[:252] + "..."

    log_payload = {
        "input_nip": nip,
        "input_nama": nama,
        "tipe": tipe,
        "location": location,
        "shift_id": shift_id,
        "karyawan_id": karyawan_id,
    }

    conn = get_db_connection()
    cur  = conn.cursor()
    try:
        cur.execute("SELECT nip, nama FROM karyawan WHERE id = %s", (karyawan_id,))
        k_row = cur.fetchone()
        if not k_row or not k_row[0]:
            _append_audit_log("absensi", {**log_payload,
                "status": "error",
                "reason": "NIP karyawan tidak ditemukan",
            })
            return {"success": False, "msg": "NIP karyawan tidak ditemukan, isi NIP terlebih dahulu"}
        nip_val  = k_row[0]
        nama_val = k_row[1]

        batas_awal = tanggal - timedelta(days=1)

        if tipe == "masuk":
            # ── Validasi jendela waktu shift untuk checkin ────────────────
            # Cegah checkin di luar rentang waktu shift yang dipilih, mis.
            # checkin siang hari untuk Shift 3 (23:00-07:00) yang sudah lewat.
            if shift_id:
                cur.execute(
                    "SELECT nama_shift, jam_masuk, jam_pulang, toleransi_menit, "
                    "melewati_tengah_malam FROM shift_master WHERE id = %s",
                    (shift_id,)
                )
                shift_row = cur.fetchone()
                if shift_row:
                    nama_shift, s_jam_masuk, s_jam_pulang, s_toleransi, s_melewati = shift_row
                    s_toleransi = s_toleransi or 0
                    dalam_window = False
                    # Cek 2 kemungkinan occurrence: mulai hari ini, atau mulai
                    # kemarin (relevan untuk shift yang melewati tengah malam).
                    for delta_hari in (0, -1):
                        tgl_mulai = tanggal + timedelta(days=delta_hari)
                        start_dt  = datetime.combine(tgl_mulai, s_jam_masuk)
                        tgl_akhir_shift = tgl_mulai + timedelta(days=1) if s_melewati else tgl_mulai
                        end_dt    = datetime.combine(tgl_akhir_shift, s_jam_pulang)
                        deadline_checkout = end_dt + timedelta(minutes=s_toleransi)
                        window_start = start_dt - timedelta(hours=2)
                        if window_start <= now <= deadline_checkout:
                            dalam_window = True
                            break
                    if not dalam_window:
                        jm_str = s_jam_masuk.strftime("%H:%M") if hasattr(s_jam_masuk, "strftime") else str(s_jam_masuk)[:5]
                        jp_str = s_jam_pulang.strftime("%H:%M") if hasattr(s_jam_pulang, "strftime") else str(s_jam_pulang)[:5]
                        _append_audit_log("absensi", {**log_payload,
                            "status": "error",
                            "reason": "checkin ditolak, di luar jendela waktu shift",
                            "nip": nip_val,
                            "nama": nama_val,
                            "nama_shift": nama_shift,
                            "jam_shift_masuk": jm_str,
                            "jam_shift_pulang": jp_str,
                            "jam_checkin_attempt": waktu_str,
                        })
                        return {"success": False,
                                "msg": f"Absen masuk ditolak: waktu {waktu_str} berada di luar jendela shift "
                                       f"{nama_shift} ({jm_str}-{jp_str})."}

            cur.execute(
                "SELECT id, tanggal, check_in FROM absensi "
                "WHERE karyawan_id = %s AND check_out IS NULL "
                "AND tanggal = %s ORDER BY id DESC LIMIT 1",
                (karyawan_id, tanggal)
            )
            open_today = cur.fetchone()
            if open_today:
                _append_audit_log("absensi", {**log_payload,
                    "status": "error",
                    "reason": "masih ada sesi belum checkout (hari ini)",
                    "sesi_tanggal": str(open_today[1]),
                    "sesi_check_in": str(open_today[2]),
                    "nip": nip_val,
                    "nama": nama_val,
                })
                return {"success": False,
                        "msg": f"{nama} masih memiliki sesi absen yang belum checkout "
                               f"(masuk {open_today[2].strftime('%d/%m %H:%M')}). "
                               f"Lakukan absen pulang terlebih dahulu."}

            cur.execute(
                "SELECT a.id, a.tanggal, a.check_in, sm.melewati_tengah_malam "
                "FROM absensi a LEFT JOIN shift_master sm ON sm.id = a.shift_id "
                "WHERE a.karyawan_id = %s AND a.check_out IS NULL "
                "AND a.tanggal = %s ORDER BY a.id DESC LIMIT 1",
                (karyawan_id, batas_awal)
            )
            open_yesterday = cur.fetchone()
            if open_yesterday and open_yesterday[3]:  # melewati_tengah_malam == True
                _append_audit_log("absensi", {**log_payload,
                    "status": "error",
                    "reason": "masih ada sesi shift malam belum checkout",
                    "sesi_tanggal": str(open_yesterday[1]),
                    "sesi_check_in": str(open_yesterday[2]),
                    "nip": nip_val,
                    "nama": nama_val,
                })
                return {"success": False,
                        "msg": f"{nama} masih memiliki sesi shift malam yang belum checkout "
                               f"(masuk {open_yesterday[2].strftime('%d/%m %H:%M')}). "
                               f"Lakukan absen pulang terlebih dahulu."}

            if open_yesterday:
                # Bukan shift malam -> catat di log saja untuk audit, tapi tetap lanjut
                _append_audit_log("absensi", {**log_payload,
                    "status": "info",
                    "reason": "sesi kemarin (bukan shift malam) dibiarkan terbuka, "
                              "dianggap lupa absen",
                    "sesi_tanggal": str(open_yesterday[1]),
                    "sesi_check_in": str(open_yesterday[2]),
                    "nip": nip_val,
                    "nama": nama_val,
                })

            cur.execute(
                "INSERT INTO absensi "
                "(nip, nama, tipe, waktu, confidence, karyawan_id, tanggal, "
                " check_in, confidence_in, location, shift_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (nip_val, nama_val, "masuk", now, confidence,
                 karyawan_id, tanggal, now, confidence, location, shift_id or None)
            )
            conn.commit()
            _append_audit_log("absensi", {**log_payload,
                "status": "success",
                "action": "masuk",
                "nip": nip_val,
                "nama": nama_val,
                "message": f"Absen masuk berhasil: {nama} pukul {waktu_str}",
            })
            return {"success": True, "msg": f"Absen masuk berhasil: {nama} pukul {waktu_str}"}

        else:  # pulang
            # Cek apakah sudah absen pulang hari ini (check_out sudah terisi)
            cur.execute(
                "SELECT id, check_out FROM absensi "
                "WHERE karyawan_id = %s AND tanggal = %s AND check_out IS NOT NULL "
                "ORDER BY id DESC LIMIT 1",
                (karyawan_id, tanggal)
            )
            already_out_today = cur.fetchone()
            if already_out_today:
                _append_audit_log("absensi", {**log_payload,
                    "status": "error",
                    "reason": "sudah absen pulang hari ini",
                    "nip": nip_val,
                    "nama": nama_val,
                })
                return {"success": False,
                        "msg": f"{nama} sudah absen pulang hari ini "
                               f"(pukul {already_out_today[1].strftime('%H:%M')}). "
                               f"Absen pulang hanya bisa 1x per hari."}

            # Cari sesi terbuka milik karyawan ini, tanpa syarat tanggal harus
            # persis "hari ini" -- supaya shift malam yang check-in kemarin
            # tetap ketemu saat check-out lewat tengah malam.
            cur.execute(
                "SELECT id, tanggal, check_in FROM absensi "
                "WHERE karyawan_id = %s AND check_out IS NULL "
                "AND tanggal >= %s ORDER BY id DESC LIMIT 1",
                (karyawan_id, batas_awal)
            )
            row = cur.fetchone()
            if not row:
                _append_audit_log("absensi", {**log_payload,
                    "status": "error",
                    "reason": "belum absen masuk hari ini",
                    "nip": nip_val,
                    "nama": nama_val,
                })
                return {"success": False, "msg": f"{nama} belum absen masuk hari ini"}

            absensi_id, tgl_masuk, check_in_time = row

            durasi_jam = (now - check_in_time).total_seconds() / 3600
            catatan_anomali = None
            if durasi_jam > 20:
                catatan_anomali = f"Durasi checkout {durasi_jam:.1f} jam (kemungkinan lupa checkout sebelumnya)"

            cur.execute(
                "UPDATE absensi "
                "SET check_out = %s, confidence_out = %s, waktu = %s, "
                "    confidence = %s, location = %s "
                "WHERE id = %s",
                (now, confidence, now, confidence, location, absensi_id)
            )
            conn.commit()
            _append_audit_log("absensi", {**log_payload,
                "status": "success",
                "action": "pulang",
                "nip": nip_val,
                "nama": nama_val,
                "sesi_tanggal_masuk": str(tgl_masuk),
                "durasi_jam": round(durasi_jam, 2),
                "anomali": catatan_anomali,
                "message": f"Absen pulang berhasil: {nama} pukul {waktu_str}",
            })
            return {"success": True, "msg": f"Absen pulang berhasil: {nama} pukul {waktu_str}"}

    except Exception as e:
        conn.rollback()
        _append_audit_log("absensi", {**log_payload,
            "status": "error",
            "reason": str(e),
        })
        return {"success": False, "msg": str(e)}
    finally:
        cur.close()
        conn.close()

def get_absensi_hari_ini():
    tanggal = date.today()

    try:
        conn = get_db_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        cur.execute("""
            SELECT
                a.id AS absensi_id,
                a.karyawan_id,
                a.nip,
                k.nama,
                a.check_in,
                a.check_out,
                a.confidence_in,
                a.confidence_out,
                a.location,
                sm.nama_shift,
                sm.jam_masuk,
                sm.jam_pulang,
                sm.melewati_tengah_malam,
                sm.toleransi_menit
            FROM absensi a
            JOIN karyawan k ON k.id = a.karyawan_id
            LEFT JOIN shift_master sm ON sm.id = a.shift_id
            WHERE a.tanggal = %s
            ORDER BY a.check_in
        """, (tanggal,))

        rows = cur.fetchall()

        cur.close()
        conn.close()

        result = []

        for r in rows:
            nip_val = r["nip"] or str(r["karyawan_id"])

            nama_shift = r["nama_shift"] or "-"
            jam_masuk  = str(r["jam_masuk"])[:5] if r["jam_masuk"] else "-"
            jam_pulang = str(r["jam_pulang"])[:5] if r["jam_pulang"] else "-"

            # Deteksi pulang lebih awal dari jam pulang shift
            pa, pa_menit = hitung_pulang_awal(
                r["check_in"], r["check_out"], r["jam_masuk"], r["jam_pulang"],
                r["toleransi_menit"], r["melewati_tengah_malam"])
            pa_fmt = _fmt_pulang_awal(pa_menit) if pa else "-"

            result.append({
                "absensi_id": r["absensi_id"],
                "nama": r["nama"],
                "nip": nip_val,
                "karyawan_id": r["karyawan_id"],
                "tipe": "masuk",
                "waktu": r["check_in"].strftime("%Y-%m-%d %H:%M:%S"),
                "confidence": round(r["confidence_in"] or 0, 4),
                "location": r["location"] or "",
                "nama_shift": nama_shift,
                "jam_shift_masuk": jam_masuk,
                "jam_shift_pulang": jam_pulang,
                "pulang_awal": pa,
                "pulang_awal_fmt": pa_fmt,
            })

            if r["check_out"]:
                result.append({
                    "absensi_id": r["absensi_id"],
                    "nama": r["nama"],
                    "nip": nip_val,
                    "karyawan_id": r["karyawan_id"],
                    "tipe": "pulang",
                    "waktu": r["check_out"].strftime("%Y-%m-%d %H:%M:%S"),
                    "confidence": round(r["confidence_out"] or 0, 4),
                    "location": r["location"] or "",
                    "nama_shift": nama_shift,
                    "jam_shift_masuk": jam_masuk,
                    "jam_shift_pulang": jam_pulang,
                    "pulang_awal": pa,
                    "pulang_awal_fmt": pa_fmt,
                })

        return sorted(result, key=lambda x: x["waktu"])

    except Exception as e:
        print(f"[ERROR] get_absensi_hari_ini: {e}")
        return []


def _cari_occurrence_shift(check_in, jam_masuk, jam_pulang, toleransi, melewati_tengah_malam):
    """
    Cari occurrence shift yang cocok dengan check_in (delta 0 atau -1 hari).
    Return tuple (start_dt, end_dt) atau None. end_dt None kalau jam_pulang kosong.
    """
    if not check_in or not jam_masuk:
        return None
    toleransi = toleransi or 0
    for delta_hari in (0, -1):
        tgl_mulai    = check_in.date() + timedelta(days=delta_hari)
        start_dt     = datetime.combine(tgl_mulai, jam_masuk)
        window_start = start_dt - timedelta(hours=2)
        if jam_pulang:
            tgl_akhir_shift = tgl_mulai + timedelta(days=1) if melewati_tengah_malam else tgl_mulai
            end_dt   = datetime.combine(tgl_akhir_shift, jam_pulang)
            deadline = end_dt + timedelta(minutes=toleransi)
        else:
            end_dt   = None
            deadline = start_dt + timedelta(minutes=toleransi)
        if window_start <= check_in <= deadline:
            return (start_dt, end_dt)
    return None


def get_tanggal_data_terawal():
    """Tanggal paling awal dari data absensi / izin / lembur (utk default filter laporan).
    Kalau tidak ada data sama sekali, return None."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute("SELECT MIN(tanggal) FROM absensi")
        min_absen = cur.fetchone()[0]
        cur.execute("SELECT MIN(tanggal) FROM overtime_request")
        min_ot = cur.fetchone()[0]
        cur.execute("SELECT MIN(tanggal) FROM izin_sakit")
        min_izin = cur.fetchone()[0]
        cur.close(); conn.close()
        dates = [d for d in (min_absen, min_ot, min_izin) if d]
        return min(dates) if dates else None
    except Exception as e:
        print(f"[ERROR] get_tanggal_data_terawal: {e}")
        return None


def hitung_pulang_awal(check_in, check_out, jam_masuk, jam_pulang,
                       toleransi, melewati_tengah_malam=False):
    """
    Deteksi pulang lebih awal dari jam pulang shift.
    Return (bool, menit_lebih_awal). Menangani shift yang melewati tengah malam
    (mis. 23:00-07:00) dengan mencocokkan occurrence shift yang sama seperti
    logika status kehadiran (delta 0 atau -1 hari relatif ke check_in).
    """
    if not check_in or not check_out or not jam_pulang:
        return (False, 0)
    occ = _cari_occurrence_shift(check_in, jam_masuk, jam_pulang, toleransi, melewati_tengah_malam)
    if not occ or occ[1] is None:
        return (False, 0)
    end_dt = occ[1]
    if check_out < end_dt:
        menit = int((end_dt - check_out).total_seconds() // 60)
        return (True, menit)
    return (False, 0)


def _fmt_pulang_awal(menit):
    if not menit:
        return "-"
    j, m = divmod(menit, 60)
    if j and m:
        return f"{j}j {m}m"
    if j:
        return f"{j}j"
    return f"{m} mnt"


def get_absensi_range(tgl_awal: str, tgl_akhir: str):
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT
                a.id AS absensi_id,
                a.karyawan_id, a.nip, k.nama, d.nama AS divisi,
                a.tanggal, a.check_in, a.check_out, a.shift_id,
                a.confidence_in, a.confidence_out, a.location,
                sm.nama_shift, sm.jam_masuk, sm.jam_pulang, sm.toleransi_menit,
                sm.melewati_tengah_malam
            FROM absensi a
            JOIN karyawan k ON k.id = a.karyawan_id
            LEFT JOIN divisi d ON d.id = k.divisi_id
            LEFT JOIN shift_master sm ON sm.id = a.shift_id
            WHERE a.tanggal BETWEEN %s AND %s
            ORDER BY a.tanggal DESC, a.check_in DESC
        ''', (tgl_awal, tgl_akhir))
        rows = cur.fetchall()
        cur.close(); conn.close()

        def hitung_status(check_in, jam_masuk, jam_pulang, toleransi, melewati_tengah_malam):
            """
            Tentukan status kehadiran berdasarkan check_in vs jendela waktu shift.

            Menangani shift yang melewati tengah malam (mis. 23:00-07:00) dengan
            mengecek 2 kemungkinan occurrence shift relatif ke tanggal check_in:
            occurrence yang mulai hari yang sama, dan occurrence yang mulai
            sehari sebelumnya. Kalau check_in tidak masuk ke jendela occurrence
            manapun, dianggap 'Anomali Jadwal' (data perlu dicek manual) alih-alih
            keliru ditandai 'Tepat Waktu'.
            """
            if not check_in or not jam_masuk:
                return '-'
            toleransi = toleransi or 0
            for delta_hari in (0, -1):
                tgl_mulai    = check_in.date() + timedelta(days=delta_hari)
                start_dt     = datetime.combine(tgl_mulai, jam_masuk)
                window_start = start_dt - timedelta(hours=2)
                if jam_pulang:
                    tgl_akhir_shift = tgl_mulai + timedelta(days=1) if melewati_tengah_malam else tgl_mulai
                    end_dt   = datetime.combine(tgl_akhir_shift, jam_pulang)
                    deadline = end_dt + timedelta(minutes=toleransi)
                else:
                    deadline = start_dt + timedelta(minutes=toleransi)

                if window_start <= check_in <= deadline:
                    batas = start_dt + timedelta(minutes=toleransi)
                    if check_in <= batas:
                        return 'Tepat Waktu'
                    selisih = int((check_in - batas).total_seconds() / 60)
                    return f'Terlambat {selisih} mnt'
            return 'Anomali Jadwal'

        result = []
        for r in rows:
            tgl_str    = r['tanggal'].strftime('%Y-%m-%d')
            nip_val    = r['nip'] or str(r['karyawan_id'])
            nama_shift = r['nama_shift'] or '-'
            jam_masuk  = r['jam_masuk']
            jam_pulang = r['jam_pulang']
            toleransi  = r['toleransi_menit']
            melewati_malam = r['melewati_tengah_malam']
            jam_masuk_str  = str(jam_masuk)[:5]  if jam_masuk  else '-'
            jam_pulang_str = str(jam_pulang)[:5] if jam_pulang else '-'

            status = hitung_status(r['check_in'], jam_masuk, jam_pulang, toleransi, melewati_malam)

            # Deteksi pulang lebih awal dari jam pulang shift
            pulang_awal, pa_menit = hitung_pulang_awal(
                r['check_in'], r['check_out'], jam_masuk, jam_pulang,
                toleransi, melewati_malam)
            pa_fmt = _fmt_pulang_awal(pa_menit) if pulang_awal else '-'

            # Hitung durasi (detik) untuk kolom Time
            check_in_ts = int(r['check_in'].timestamp()) if r['check_in'] else None
            if r['check_in'] and r['check_out']:
                durasi_detik = int((r['check_out'] - r['check_in']).total_seconds())
            else:
                durasi_detik = None

            def _fmt_durasi(detik):
                if detik is None:
                    return '-'
                h, rem = divmod(detik, 3600)
                m, s   = divmod(rem, 60)
                return f"{h:02d}:{m:02d}:{s:02d}"

            result.append({
                'absensi_id': r['absensi_id'],
                'tanggal':    tgl_str,
                'nip':        nip_val,
                'nama':       r['nama'],
                'divisi':     r['divisi'] or '-',
                'shift_id':   r['shift_id'],
                'nama_shift': nama_shift,
                'jam_shift_masuk':  jam_masuk_str,
                'jam_shift_pulang': jam_pulang_str,
                'check_in':   r['check_in'].strftime('%H:%M')  if r['check_in']  else '-',
                'check_out':  r['check_out'].strftime('%H:%M') if r['check_out'] else '-',
                'check_in_ts':  check_in_ts,
                'durasi_detik': durasi_detik,
                'durasi_fmt':   _fmt_durasi(durasi_detik),
                'status':     status,
                'pulang_awal': pulang_awal,
                'pulang_awal_menit': pa_menit,
                'pulang_awal_fmt': pa_fmt,
                'lupa_absen': bool(r['check_in'] and not r['check_out']),
                'location':   r['location'] or '-',
                # compat lama
                'tipe':  'masuk',
                'waktu': r['check_in'].strftime('%H:%M') if r['check_in'] else '-',
            })
        return result
    except Exception as e:
        print(f'[ERROR] get_absensi_range: {e}')
        return []

class FaceEngine:
    def __init__(self):
        self.app        = None
        self.embeddings = {}
        self._load_model()
        self._load_embeddings()

    def _load_model(self):
        if not INSIGHTFACE_AVAILABLE:
            return
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=DET_SIZE)

    def _load_embeddings(self):
        if EMBEDDINGS_PATH.exists():
            with open(EMBEDDINGS_PATH, "rb") as f:
                self.embeddings = pickle.load(f)

    def _save_embeddings(self):
        EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(EMBEDDINGS_PATH, "wb") as f:
            pickle.dump(self.embeddings, f)

    def _to_bgr(self, img):
        if img is None:
            return None
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def _cosine_sim(self, v1, v2):
        v1 = v1 / (np.linalg.norm(v1) + 1e-10)
        v2 = v2 / (np.linalg.norm(v2) + 1e-10)
        return float(np.dot(v1, v2))

    def get_best_embedding(self, img_bgr):
        if self.app is None:
            return None, None, 0.0
        faces = sorted(self.app.get(img_bgr), key=lambda f: f.det_score, reverse=True)
        if not faces:
            return None, None, 0.0
        best = faces[0]
        return best.embedding, best.bbox.astype(int), float(best.det_score)

    def recognize(self, img_bgr) -> dict:
        if self.app is None:
            return _unknown("Model belum dimuat")
        if not self.embeddings:
            return _unknown("Belum ada karyawan terdaftar")
        emb, bbox, det_score = self.get_best_embedding(img_bgr)
        if emb is None:
            return _unknown("Wajah tidak terdeteksi")
        best_nip, best_sim, best_nama = None, -1.0, None
        for nip, data in self.embeddings.items():
            avg = float(np.mean([self._cosine_sim(emb, v) for v in data["vecs"]]))
            if avg > best_sim:
                best_sim, best_nip, best_nama = avg, nip, data["nama"]
        if best_sim >= SIMILARITY_THRESH:
            return {"recognized": True, "nip": best_nip, "nama": best_nama,
                    "confidence": round(best_sim, 4), "bbox": bbox.tolist(),
                    "det_score": round(det_score, 4)}
        return _unknown(f"Similarity {best_sim:.3f} < threshold {SIMILARITY_THRESH}")

    def draw_result(self, img_bgr, result) -> np.ndarray:
        out = img_bgr.copy()
        if not result.get("bbox"):
            return out
        x1, y1, x2, y2 = result["bbox"]
        nama  = result.get("nama", "Unknown")
        conf  = result.get("confidence", 0)
        color = (0, 200, 80) if result["recognized"] else (0, 0, 220)
        label = f"{nama} {conf:.2f}" if result["recognized"] else "Unknown"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(out, (x1, y1 - 28), (x2, y1), color, -1)
        cv2.putText(out, label, (x1 + 4, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return out

    def register(self, nip: str, nama: str, divisi_id, images: list, base_url: str = "") -> dict:
        if self.app is None:
            return {"success": False, "msg": "Model belum dimuat"}
        vecs = []
        for img in images:
            bgr = self._to_bgr(img)
            emb, _, score = self.get_best_embedding(bgr)
            if emb is not None and score > 0.5:
                vecs.append(emb)
        if not vecs:
            return {"success": False, "msg": "Tidak ada wajah terdeteksi"}

        try:
            karyawan_id = register_karyawan_db(nip, nama, divisi_id, [])
            nip_key = str(karyawan_id)
        except Exception as e:
            return {"success": False, "msg": f"Gagal daftar ke database: {e}"}

        face_dir = FACES_DIR / nip_key
        face_dir.mkdir(parents=True, exist_ok=True)
        foto_urls = []
        for i, img in enumerate(images[:5]):
            filename = f"ref_{i}.jpg"
            cv2.imwrite(str(face_dir / filename), self._to_bgr(img))
            foto_urls.append(f"{base_url}/registered_faces/{karyawan_id}/{filename}")

        register_karyawan_db(nip, nama, divisi_id, foto_urls)

        self.embeddings[nip_key] = {"nama": nama, "vecs": vecs}
        self._save_embeddings()

        return {"success": True, "msg": f"Berhasil mendaftarkan {nama} ({len(vecs)} foto)"}

    def delete_karyawan(self, nip: str) -> bool:
        import shutil
        if nip in self.embeddings:
            del self.embeddings[nip]
            self._save_embeddings()
        # Hapus folder foto
        face_dir = FACES_DIR / nip
        if face_dir.exists():
            shutil.rmtree(face_dir)
        try:
            return delete_karyawan_db(int(nip))
        except Exception:
            return False


def _unknown(msg=""):
    return {"recognized": False, "nip": None, "nama": None,
            "confidence": 0.0, "bbox": None, "det_score": 0.0, "msg": msg}


#  SHIFT MASTER

def get_shift_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('SELECT * FROM shift_master ORDER BY jam_masuk')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['jam_masuk']  = str(r['jam_masuk'])[:5]
            r['jam_pulang'] = str(r['jam_pulang'])[:5]
        return rows
    except Exception as e:
        print(f"[ERROR] get_shift_list: {e}")
        return []


def tambah_shift(nama_shift, jam_masuk, jam_pulang, toleransi_menit=15,
                 melewati_tengah_malam=False, keterangan='') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO shift_master (nama_shift, jam_masuk, jam_pulang, '
            'toleransi_menit, melewati_tengah_malam, keterangan) '
            'VALUES (%s, %s, %s, %s, %s, %s)',
            (nama_shift, jam_masuk, jam_pulang,
             int(toleransi_menit), bool(melewati_tengah_malam), keterangan)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Shift '{nama_shift}' berhasil ditambahkan"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_shift(shift_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM shift_master WHERE id = %s', (shift_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Shift berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def edit_shift(shift_id: int, nama_shift, jam_masuk, jam_pulang,
              toleransi_menit=15, melewati_tengah_malam=False, keterangan='') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE shift_master SET nama_shift=%s, jam_masuk=%s, jam_pulang=%s, '
            'toleransi_menit=%s, melewati_tengah_malam=%s, keterangan=%s WHERE id=%s',
            (nama_shift, jam_masuk, jam_pulang,
             int(toleransi_menit), bool(melewati_tengah_malam), keterangan, shift_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Shift '{nama_shift}' berhasil diupdate"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}

def get_shift_karyawan():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT k.id AS karyawan_id, k.nama, k.nip, d.nama AS divisi,
                   sm.id AS shift_id, sm.nama_shift,
                   sm.jam_masuk, sm.jam_pulang,
                   sk.berlaku_dari, sk.berlaku_sampai
            FROM karyawan k
            LEFT JOIN divisi d ON d.id = k.divisi_id
            LEFT JOIN shift_karyawan sk
                ON sk.karyawan_id = k.id
                AND sk.berlaku_dari <= CURRENT_DATE
                AND (sk.berlaku_sampai IS NULL OR sk.berlaku_sampai >= CURRENT_DATE)
            LEFT JOIN shift_master sm ON sm.id = sk.shift_id
            ORDER BY k.nama
        ''')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            if r['jam_masuk']:  r['jam_masuk']  = str(r['jam_masuk'])[:5]
            if r['jam_pulang']: r['jam_pulang'] = str(r['jam_pulang'])[:5]
        return rows
    except Exception as e:
        print(f"[ERROR] get_shift_karyawan: {e}")
        return []


def assign_shift(karyawan_id: int, shift_id: int, berlaku_dari: str,
                 berlaku_sampai: str = None) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO shift_karyawan (karyawan_id, shift_id, berlaku_dari, berlaku_sampai)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (karyawan_id, berlaku_dari)
            DO UPDATE SET shift_id = EXCLUDED.shift_id,
                          berlaku_sampai = EXCLUDED.berlaku_sampai
        ''', (karyawan_id, shift_id, berlaku_dari, berlaku_sampai or None))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Shift karyawan berhasil diassign'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_shift_karyawan(sk_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM shift_karyawan WHERE id = %s', (sk_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Assignment shift dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}

def get_absensi_karyawan(karyawan_id: int, limit: int = 30) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT a.tanggal, a.check_in, a.check_out, a.location,
                   k.nip, sm.nama_shift, sm.jam_masuk, sm.jam_pulang,
                   sm.toleransi_menit, sm.melewati_tengah_malam
            FROM absensi a
            LEFT JOIN karyawan k ON k.id = a.karyawan_id
            LEFT JOIN shift_master sm ON sm.id = a.shift_id
            WHERE a.karyawan_id = %s
            ORDER BY a.tanggal DESC, a.check_in DESC
            LIMIT %s
        ''', (karyawan_id, limit))
        rows = cur.fetchall()
        cur.close(); conn.close()
        result = []
        for r in rows:
            ci = r['check_in']
            co = r['check_out']
            nip_val = r['nip'] or str(karyawan_id)
            # hitung durasi
            if ci and co:
                diff = int((co - ci).total_seconds())
                h, rem = divmod(diff, 3600)
                m, s   = divmod(rem, 60)
                durasi = f"{h:02d}:{m:02d}:{s:02d}"
            else:
                durasi = None
            # status: Lupa Absen jika check_in ada tapi check_out tidak;
            # Pulang Awal jika checkout sebelum jam pulang shift
            pulang_awal, pa_menit = hitung_pulang_awal(
                ci, co, r['jam_masuk'], r['jam_pulang'],
                r['toleransi_menit'], r['melewati_tengah_malam'])
            if ci and not co:
                status_absen = 'Lupa Absen'
            elif not ci:
                status_absen = 'Tidak Hadir'
            elif pulang_awal:
                status_absen = 'Pulang Awal'
            else:
                status_absen = 'Selesai'
            result.append({
                'tanggal':    r['tanggal'].strftime('%Y-%m-%d'),
                'check_in':   ci.strftime('%H:%M') if ci else '-',
                'check_in_ts': int(ci.timestamp()) if ci else None,
                'check_out':  co.strftime('%H:%M') if co else '-',
                'durasi':     durasi,
                'nama_shift': r['nama_shift'] or '-',
                'jam_shift':  (str(r['jam_masuk'])[:5] + '–' + str(r['jam_pulang'])[:5]) if r['jam_masuk'] else '-',
                'location':   r['location'] or '-',
                'nip':        nip_val,
                'status_absen': status_absen,
                'pulang_awal': pulang_awal,
                'pulang_awal_fmt': _fmt_pulang_awal(pa_menit) if pulang_awal else '-',
            })
        return result
    except Exception as e:
        print(f'[ERROR] get_absensi_karyawan: {e}')
        return []


# ── OVERTIME REQUEST ─────────────────────────────────────────────────────────

def buat_overtime_request(karyawan_id: int, nip: str, nama: str,
                           tanggal: str, jam_mulai: str, jam_selesai: str,
                           alasan: str) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO overtime_request '
            '(karyawan_id, nip, nama, tanggal, jam_mulai, jam_selesai, alasan) '
            'VALUES (%s, %s, %s, %s, %s, %s, %s)',
            (karyawan_id, nip, nama, tanggal, jam_mulai, jam_selesai, alasan)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Permintaan lembur berhasil diajukan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def get_overtime_requests(karyawan_id: int = None) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        if karyawan_id:
            cur.execute('SELECT * FROM overtime_request WHERE karyawan_id = %s ORDER BY dibuat DESC', (karyawan_id,))
        else:
            cur.execute('SELECT * FROM overtime_request ORDER BY dibuat DESC')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['tanggal']          = r['tanggal'].strftime('%Y-%m-%d') if r['tanggal'] else '-'
            r['jam_mulai']        = str(r['jam_mulai'])[:5] if r['jam_mulai'] else '-'
            r['jam_selesai']      = str(r['jam_selesai'])[:5] if r['jam_selesai'] else '-'
            r['dibuat']           = r['dibuat'].strftime('%Y-%m-%d %H:%M') if r['dibuat'] else '-'
        return rows
    except Exception as e:
        print(f'[ERROR] get_overtime_requests: {e}')
        return []


def update_overtime_status(req_id: int, status: str, catatan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE overtime_request SET status = %s, catatan_admin = %s WHERE id = %s',
            (status, catatan, req_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f'Status diubah ke {status}'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── HOME EARLY REQUEST ────────────────────────────────────────────────────────

def buat_home_early_request(karyawan_id: int, nip: str, nama: str,
                             tanggal: str, jam_pulang_normal: str,
                             jam_pulang_awal: str, alasan: str) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO home_early_request '
            '(karyawan_id, nip, nama, tanggal, jam_pulang_normal, jam_pulang_awal, alasan) '
            'VALUES (%s, %s, %s, %s, %s, %s, %s)',
            (karyawan_id, nip, nama, tanggal, jam_pulang_normal or None, jam_pulang_awal, alasan)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Permintaan pulang awal berhasil diajukan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def get_home_early_requests(karyawan_id: int = None) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        if karyawan_id:
            cur.execute('SELECT * FROM home_early_request WHERE karyawan_id = %s ORDER BY dibuat DESC', (karyawan_id,))
        else:
            cur.execute('SELECT * FROM home_early_request ORDER BY dibuat DESC')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['tanggal']           = r['tanggal'].strftime('%Y-%m-%d') if r['tanggal'] else '-'
            r['jam_pulang_normal'] = str(r['jam_pulang_normal'])[:5] if r['jam_pulang_normal'] else '-'
            r['jam_pulang_awal']   = str(r['jam_pulang_awal'])[:5] if r['jam_pulang_awal'] else '-'
            r['dibuat']            = r['dibuat'].strftime('%Y-%m-%d %H:%M') if r['dibuat'] else '-'
        return rows
    except Exception as e:
        print(f'[ERROR] get_home_early_requests: {e}')
        return []


def update_home_early_status(req_id: int, status: str, catatan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE home_early_request SET status = %s, catatan_admin = %s WHERE id = %s',
            (status, catatan, req_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f'Status diubah ke {status}'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── DIVISI ───────────────────────────────────────────────────────────────────

def get_divisi_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('SELECT * FROM divisi ORDER BY nama')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f'[ERROR] get_divisi_list: {e}')
        return []


def tambah_divisi(nama: str, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO divisi (nama, keterangan) VALUES (%s, %s)',
            (nama, keterangan or None)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Divisi '{nama}' berhasil ditambahkan"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def edit_divisi(divisi_id: int, nama: str, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE divisi SET nama=%s, keterangan=%s WHERE id=%s',
            (nama, keterangan or None, divisi_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Divisi '{nama}' berhasil diupdate"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_divisi(divisi_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM divisi WHERE id=%s', (divisi_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Divisi berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── EDIT KARYAWAN ────────────────────────────────────────────────────────────

def edit_karyawan(karyawan_id: int, nama: str, nip: str, divisi_id) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE karyawan SET nama=%s, nip=%s, divisi_id=%s WHERE id=%s',
            (nama, nip or None, divisi_id or None, karyawan_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Karyawan '{nama}' berhasil diupdate"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── EDIT USER ─────────────────────────────────────────────────────────────────

def edit_user(user_id: int, email: str, username: str, role: str, nip: str = None,
              password: str = None) -> dict:
    from werkzeug.security import generate_password_hash
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        if password:
            cur.execute(
                'UPDATE "user" SET email=%s, username=%s, role=%s, nip=%s, password=%s WHERE id=%s',
                (email, username, role, nip or None, generate_password_hash(password), user_id)
            )
        else:
            cur.execute(
                'UPDATE "user" SET email=%s, username=%s, role=%s, nip=%s WHERE id=%s',
                (email, username, role, nip or None, user_id)
            )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"User '{email}' berhasil diupdate"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── GAJI POKOK ────────────────────────────────────────────────────────────────

def get_gaji_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT g.id, g.karyawan_id, k.nama, k.nip, d.nama AS divisi, g.gaji_harian, g.diupdate
            FROM gaji_pokok g
            JOIN karyawan k ON k.id = g.karyawan_id
            LEFT JOIN divisi d ON d.id = k.divisi_id
            ORDER BY k.nama
        ''')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f'[ERROR] get_gaji_list: {e}')
        return []


def upsert_gaji(karyawan_id: int, gaji_harian: float) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO gaji_pokok (karyawan_id, gaji_harian)
            VALUES (%s, %s)
            ON CONFLICT (karyawan_id)
            DO UPDATE SET gaji_harian=EXCLUDED.gaji_harian, diupdate=NOW()
        ''', (karyawan_id, gaji_harian))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Gaji pokok berhasil disimpan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_gaji(gaji_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM gaji_pokok WHERE id=%s', (gaji_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Gaji pokok berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── POTONGAN CONFIG ───────────────────────────────────────────────────────────

def get_potongan_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('SELECT * FROM potongan_config ORDER BY jenis')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f'[ERROR] get_potongan_list: {e}')
        return []


def upsert_potongan(jenis: str, nominal: float, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO potongan_config (jenis, nominal, keterangan)
            VALUES (%s, %s, %s)
            ON CONFLICT (jenis)
            DO UPDATE SET nominal=EXCLUDED.nominal, keterangan=EXCLUDED.keterangan, diupdate=NOW()
        ''', (jenis, nominal, keterangan))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Potongan '{jenis}' berhasil disimpan"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_potongan(potongan_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM potongan_config WHERE id=%s', (potongan_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Potongan berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── LEMBUR RATE ───────────────────────────────────────────────────────────────

def get_lembur_rate_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT lr.id, lr.divisi_id, d.nama AS jabatan, lr.rate_per_jam, lr.keterangan, lr.diupdate
            FROM lembur_rate lr
            JOIN divisi d ON d.id = lr.divisi_id
            ORDER BY d.nama
        ''')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f'[ERROR] get_lembur_rate_list: {e}')
        return []


def upsert_lembur_rate(divisi_id: int, rate_per_jam: float, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO lembur_rate (divisi_id, rate_per_jam, keterangan)
            VALUES (%s, %s, %s)
            ON CONFLICT (divisi_id)
            DO UPDATE SET rate_per_jam=EXCLUDED.rate_per_jam, keterangan=EXCLUDED.keterangan, diupdate=NOW()
        ''', (divisi_id, rate_per_jam, keterangan))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Rate lembur berhasil disimpan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_lembur_rate(rate_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM lembur_rate WHERE id=%s', (rate_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Rate lembur berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── LAPORAN GAJI ──────────────────────────────────────────────────────────────

def get_laporan_gaji(tgl_awal: str, tgl_akhir: str) -> list:
    """
    Hitung laporan gaji per karyawan dalam rentang tanggal.
    Gaji harian DIPRORATA sesuai jam kerja aktual vs jam kerja normal shift:
        gaji_hari = (gaji_harian / jam_normal_shift) * jam_kerja_dibayar
    Jam kerja dibayar = min(durasi_aktual, jam_normal_shift) -> kelebihan jam
    dianggap lembur dan dibayar terpisah lewat overtime_request yang approved.
    Selisih (jam_normal - durasi_aktual) dicatat sebagai "pulang cepat".
    """
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # Ambil semua absensi dalam range (+ melewati_tengah_malam utk hitung durasi shift normal)
        cur.execute('''
            SELECT a.karyawan_id, k.nama, k.nip, k.divisi_id, d.nama AS divisi,
                   a.tanggal, a.check_in, a.check_out,
                   sm.jam_masuk, sm.jam_pulang, sm.toleransi_menit,
                   sm.melewati_tengah_malam
            FROM absensi a
            JOIN karyawan k ON k.id = a.karyawan_id
            LEFT JOIN divisi d ON d.id = k.divisi_id
            LEFT JOIN shift_master sm ON sm.id = a.shift_id
            WHERE a.tanggal BETWEEN %s AND %s
            ORDER BY a.karyawan_id, a.tanggal
        ''', (tgl_awal, tgl_akhir))
        absensi_rows = cur.fetchall()

        # Izin sakit
        cur.execute('''
            SELECT karyawan_id, COUNT(*) as jumlah
            FROM izin_sakit
            WHERE tanggal BETWEEN %s AND %s
            GROUP BY karyawan_id
        ''', (tgl_awal, tgl_akhir))
        izin_map = {r['karyawan_id']: int(r['jumlah']) for r in cur.fetchall()}

        # Overtime approved
        cur.execute('''
            SELECT karyawan_id, tanggal, jam_mulai, jam_selesai
            FROM overtime_request
            WHERE status='approved'
              AND tanggal BETWEEN %s AND %s
        ''', (tgl_awal, tgl_akhir))
        overtime_rows = cur.fetchall()

        # Gaji pokok per karyawan (gaji harian penuh, dasar prorata)
        cur.execute('SELECT karyawan_id, gaji_harian FROM gaji_pokok')
        gaji_map = {r['karyawan_id']: float(r['gaji_harian']) for r in cur.fetchall()}

        # Potongan config
        cur.execute('SELECT jenis, nominal FROM potongan_config')
        pot_map = {r['jenis']: float(r['nominal']) for r in cur.fetchall()}
        pot_terlambat  = pot_map.get('terlambat', 0)
        pot_lupa_absen = pot_map.get('lupa_absen', 0)

        # Rate lembur per divisi
        cur.execute('SELECT divisi_id, rate_per_jam FROM lembur_rate')
        lembur_map = {r['divisi_id']: float(r['rate_per_jam']) for r in cur.fetchall()}

        # Bonus bulanan
        cur.execute('''
            SELECT karyawan_id, SUM(nominal) as total_bonus
            FROM bonus_bulanan
            WHERE periode BETWEEN DATE_TRUNC('month', %s::date) AND DATE_TRUNC('month', %s::date)
            GROUP BY karyawan_id
        ''', (tgl_awal, tgl_akhir))
        bonus_map = {r['karyawan_id']: float(r['total_bonus']) for r in cur.fetchall()}

        cur.close(); conn.close()

        # Kelompokkan overtime per karyawan (dalam jam)
        ot_per_kar = {}
        for ot in overtime_rows:
            kid = ot['karyawan_id']
            ot_per_kar.setdefault(kid, 0.0)
            try:
                from datetime import datetime as dt
                t1 = dt.strptime(str(ot['jam_mulai'])[:5], '%H:%M')
                t2 = dt.strptime(str(ot['jam_selesai'])[:5], '%H:%M')
                jam = max(0, (t2 - t1).total_seconds() / 3600)
                ot_per_kar[kid] += jam
            except Exception:
                pass

        def _jam_normal_shift(jam_masuk, jam_pulang, melewati_malam):
            """Durasi normal shift dalam jam. Default 8 jam kalau karyawan tidak
            punya shift terdaftar di hari itu (supaya tidak divide-by-zero / bias)."""
            if not jam_masuk or not jam_pulang:
                return 8.0
            base = date.today()
            t_masuk  = datetime.combine(base, jam_masuk)
            t_pulang = datetime.combine(base, jam_pulang)
            if melewati_malam or t_pulang <= t_masuk:
                t_pulang += timedelta(days=1)
            return max((t_pulang - t_masuk).total_seconds() / 3600, 0.01)

        # Kelompokkan absensi per karyawan + PRORATA GAJI PER HARI
        kar_map = {}
        for r in absensi_rows:
            kid = r['karyawan_id']
            if kid not in kar_map:
                kar_map[kid] = {
                    'nama': r['nama'], 'nip': r['nip'],
                    'divisi': r['divisi'] or '-', 'divisi_id': r['divisi_id'],
                    'masuk': 0, 'lupa_absen': 0, 'terlambat': 0,
                    'gaji_kotor': 0.0,
                    'pulang_cepat_jam': 0.0,
                }

            ci = r['check_in']
            co = r['check_out']
            gaji_harian_kar = gaji_map.get(kid, 0.0)
            jam_normal = _jam_normal_shift(r['jam_masuk'], r['jam_pulang'], r['melewati_tengah_malam'])
            rate_per_jam = (gaji_harian_kar / jam_normal) if jam_normal else 0.0

            if ci:
                kar_map[kid]['masuk'] += 1

                # cek terlambat (tetap dihitung utk potongan, tidak pengaruhi prorata)
                if r['jam_masuk'] and r['toleransi_menit'] is not None:
                    batas = (datetime.combine(ci.date(), r['jam_masuk'])
                             + timedelta(minutes=int(r['toleransi_menit'])))
                    if ci > batas:
                        kar_map[kid]['terlambat'] += 1

                if co:
                    durasi_kerja_jam = max((co - ci).total_seconds() / 3600, 0)
                    # cap ke jam normal -> kelebihan jam dihitung sbg lembur terpisah
                    jam_dibayar = min(durasi_kerja_jam, jam_normal)
                    kar_map[kid]['gaji_kotor'] += rate_per_jam * jam_dibayar

                    # catat selisih jam kalau pulang sebelum jam normal habis
                    if durasi_kerja_jam < jam_normal:
                        kar_map[kid]['pulang_cepat_jam'] += (jam_normal - durasi_kerja_jam)
                else:
                    # belum checkout -> tidak digaji hari itu, kena potongan lupa_absen
                    kar_map[kid]['lupa_absen'] += 1
            else:
                kar_map[kid]['lupa_absen'] += 1

        result = []
        for i, (kid, d) in enumerate(sorted(kar_map.items(), key=lambda x: x[1]['nama'])):
            gaji_harian  = gaji_map.get(kid, 0)
            lembur_jam   = round(ot_per_kar.get(kid, 0), 2)
            _lj_total_menit = int(lembur_jam * 60)
            _lj_jam, _lj_menit = divmod(_lj_total_menit, 60)
            lembur_fmt = f"{_lj_jam}j {_lj_menit}m" if _lj_total_menit > 0 else "0j 0m"

            # format pulang cepat
            pulang_cepat_jam = round(d['pulang_cepat_jam'], 2)
            _pc_total_menit = int(pulang_cepat_jam * 60)
            _pc_jam, _pc_menit = divmod(_pc_total_menit, 60)
            pulang_cepat_fmt = f"{_pc_jam}j {_pc_menit}m" if _pc_total_menit > 0 else "-"

            rate_lembur = lembur_map.get(d['divisi_id'], list(lembur_map.values())[0] if lembur_map else 0)

            izin_sakit_count = izin_map.get(kid, 0)
            gaji_kotor        = round(d['gaji_kotor'], 2)   # sudah prorata per hari
            p_lupa_absen      = pot_lupa_absen * d['lupa_absen']
            p_terlambat       = pot_terlambat * d['terlambat']
            bonus_lembur      = rate_lembur * lembur_jam
            bonus_bulanan     = bonus_map.get(kid, 0)
            total_terima      = gaji_kotor - p_lupa_absen - p_terlambat + bonus_lembur + bonus_bulanan

            result.append({
                'no':                 i + 1,
                'karyawan_id':        kid,
                'nama':               d['nama'],
                'nip':                d['nip'] or '-',
                'divisi':             d['divisi'],
                'gaji_harian':        gaji_harian,
                'masuk':              d['masuk'],
                'izin_sakit':         izin_sakit_count,
                'lupa_absen':         d['lupa_absen'],
                'terlambat':          d['terlambat'],
                'lembur_jam':         lembur_jam,
                'lembur_fmt':         lembur_fmt,
                'pulang_cepat_jam':   pulang_cepat_jam,
                'pulang_cepat_fmt':   pulang_cepat_fmt,
                'gaji_kotor':         gaji_kotor,
                'potongan_lupa':      p_lupa_absen,
                'potongan_terlambat': p_terlambat,
                'bonus_lembur':       bonus_lembur,
                'bonus_bulanan':      bonus_bulanan,
                'total_terima':       total_terima,
            })
        return result
    except Exception as e:
        print(f'[ERROR] get_laporan_gaji: {e}')
        return []

# ── IZIN SAKIT ───────────────────────────────────────────────────────────────

def get_izin_sakit_list(karyawan_id: int = None, tgl_awal: str = None, tgl_akhir: str = None) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        if karyawan_id:
            cur.execute('''
                SELECT iz.id, iz.karyawan_id, k.nama, k.nip, d.nama AS divisi,
                       iz.tanggal, iz.jenis, iz.keterangan, iz.dibuat
                FROM izin_sakit iz JOIN karyawan k ON k.id = iz.karyawan_id
                LEFT JOIN divisi d ON d.id = k.divisi_id
                WHERE iz.karyawan_id = %s ORDER BY iz.tanggal DESC
            ''', (karyawan_id,))
        elif tgl_awal and tgl_akhir:
            cur.execute('''
                SELECT iz.id, iz.karyawan_id, k.nama, k.nip, d.nama AS divisi,
                       iz.tanggal, iz.jenis, iz.keterangan, iz.dibuat
                FROM izin_sakit iz JOIN karyawan k ON k.id = iz.karyawan_id
                LEFT JOIN divisi d ON d.id = k.divisi_id
                WHERE iz.tanggal BETWEEN %s AND %s ORDER BY iz.tanggal DESC
            ''', (tgl_awal, tgl_akhir))
        else:
            cur.execute('''
                SELECT iz.id, iz.karyawan_id, k.nama, k.nip, d.nama AS divisi,
                       iz.tanggal, iz.jenis, iz.keterangan, iz.dibuat
                FROM izin_sakit iz JOIN karyawan k ON k.id = iz.karyawan_id
                LEFT JOIN divisi d ON d.id = k.divisi_id
                ORDER BY iz.tanggal DESC
            ''')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['tanggal'] = r['tanggal'].strftime('%Y-%m-%d') if r['tanggal'] else '-'
            r['dibuat']  = r['dibuat'].strftime('%Y-%m-%d %H:%M') if r['dibuat'] else '-'
        return rows
    except Exception as e:
        print(f'[ERROR] get_izin_sakit_list: {e}')
        return []


def tambah_izin_sakit(karyawan_id: int, tanggal: str, jenis: str, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO izin_sakit (karyawan_id, tanggal, jenis, keterangan) VALUES (%s, %s, %s, %s)',
            (karyawan_id, tanggal, jenis, keterangan or None)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Data izin/sakit berhasil ditambahkan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def edit_izin_sakit(izin_id: int, tanggal: str, jenis: str, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE izin_sakit SET tanggal=%s, jenis=%s, keterangan=%s WHERE id=%s',
            (tanggal, jenis, keterangan or None, izin_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Data izin/sakit berhasil diupdate'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_izin_sakit(izin_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM izin_sakit WHERE id=%s', (izin_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Data izin/sakit berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── EDIT / HAPUS ABSENSI (Admin) ─────────────────────────────────────────────

def get_absensi_by_id(absensi_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT a.id, a.karyawan_id, k.nama, a.tanggal,
                   a.check_in, a.check_out, a.location, a.shift_id
            FROM absensi a JOIN karyawan k ON k.id = a.karyawan_id
            WHERE a.id = %s
        ''', (absensi_id,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if not row:
            return None
        r = dict(row)
        r['check_in_str']  = r['check_in'].strftime('%H:%M')  if r['check_in']  else ''
        r['check_out_str'] = r['check_out'].strftime('%H:%M') if r['check_out'] else ''
        r['tanggal_str']   = r['tanggal'].strftime('%Y-%m-%d') if r['tanggal'] else ''
        return r
    except Exception as e:
        print(f'[ERROR] get_absensi_by_id: {e}')
        return None


def edit_absensi(absensi_id: int, tanggal: str, check_in: str,
                 check_out: str, location: str, admin_id, shift_id=None) -> dict:
    """
    Update data absensi. shift_id opsional: kalau diisi (bukan None), shift
    yang tercatat pada baris absensi ini ikut diperbarui. Ini penting karena
    kolom Status ('Tepat Waktu' / 'Terlambat X mnt') di Laporan Absensi
    dihitung langsung dari shift_id + jam shift tsb (lihat hitung_status()
    di get_absensi_range) -- jadi kalau shift-nya salah/kosong, status di
    laporan juga akan salah sampai shift_id diperbaiki lewat sini.
    """
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        check_in_dt  = datetime.strptime(f"{tanggal} {check_in}",  "%Y-%m-%d %H:%M") if check_in  else None
        check_out_dt = datetime.strptime(f"{tanggal} {check_out}", "%Y-%m-%d %H:%M") if check_out else None
        cur.execute('''
            UPDATE absensi
            SET tanggal=%s, check_in=%s, check_out=%s, location=%s, shift_id=%s,
                waktu=COALESCE(%s, check_in)
            WHERE id=%s
        ''', (tanggal, check_in_dt, check_out_dt, location or None, shift_id,
              check_out_dt or check_in_dt, absensi_id))
        conn.commit(); cur.close(); conn.close()
        _append_audit_log('admin_edit_absensi', {
            'absensi_id': absensi_id, 'tanggal': tanggal,
            'check_in': check_in, 'check_out': check_out, 'shift_id': shift_id,
            'edited_by': admin_id, 'success': True
        })
        return {'success': True, 'msg': 'Data absensi berhasil diupdate'}
    except Exception as e:
        _append_audit_log('admin_edit_absensi', {'absensi_id': absensi_id, 'success': False, 'error': str(e)})
        return {'success': False, 'msg': str(e)}


def hapus_absensi(absensi_id: int, admin_id) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT karyawan_id, tanggal, check_in FROM absensi WHERE id=%s', (absensi_id,))
        row = cur.fetchone()
        cur.execute('DELETE FROM absensi WHERE id=%s', (absensi_id,))
        conn.commit(); cur.close(); conn.close()
        _append_audit_log('admin_hapus_absensi', {
            'absensi_id': absensi_id,
            'karyawan_id': row[0] if row else None,
            'tanggal': str(row[1]) if row else None,
            'deleted_by': admin_id, 'success': True
        })
        return {'success': True, 'msg': 'Data absensi berhasil dihapus'}
    except Exception as e:
        _append_audit_log('admin_hapus_absensi', {'absensi_id': absensi_id, 'success': False, 'error': str(e)})
        return {'success': False, 'msg': str(e)}


def get_shift_aktif_karyawan(karyawan_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT sm.* FROM shift_karyawan sk
            JOIN shift_master sm ON sm.id = sk.shift_id
            WHERE sk.karyawan_id = %s
              AND sk.berlaku_dari <= CURRENT_DATE
              AND (sk.berlaku_sampai IS NULL OR sk.berlaku_sampai >= CURRENT_DATE)
            ORDER BY sk.berlaku_dari DESC LIMIT 1
        ''', (karyawan_id,))
        row = cur.fetchone()
        cur.close(); conn.close()
        return dict(row) if row else None
    except Exception as e:
        print(f"[ERROR] get_shift_aktif_karyawan: {e}")
        return None

# Gaji Bulanan Page
# ── BONUS BULANAN ─────────────────────────────────────────────────────────

def get_bonus_list(periode: str = None) -> list:
    """List bonus bulanan. periode format 'YYYY-MM-01' (opsional filter per bulan)."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        if periode:
            cur.execute('''
                SELECT b.id, b.karyawan_id, k.nama, k.nip, d.nama AS divisi,
                       b.periode, b.nominal, b.keterangan, b.diupdate
                FROM bonus_bulanan b
                JOIN karyawan k ON k.id = b.karyawan_id
                LEFT JOIN divisi d ON d.id = k.divisi_id
                WHERE b.periode = %s
                ORDER BY k.nama
            ''', (periode,))
        else:
            cur.execute('''
                SELECT b.id, b.karyawan_id, k.nama, k.nip, d.nama AS divisi,
                       b.periode, b.nominal, b.keterangan, b.diupdate
                FROM bonus_bulanan b
                JOIN karyawan k ON k.id = b.karyawan_id
                LEFT JOIN divisi d ON d.id = k.divisi_id
                ORDER BY b.periode DESC, k.nama
            ''')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['periode'] = r['periode'].strftime('%Y-%m-%d') if r['periode'] else '-'
        return rows
    except Exception as e:
        print(f'[ERROR] get_bonus_list: {e}')
        return []


def upsert_bonus(karyawan_id: int, periode: str, nominal: float, keterangan: str = '') -> dict:
    """periode boleh dikirim 'YYYY-MM' atau 'YYYY-MM-DD', otomatis dinormalkan ke tgl 1."""
    try:
        if len(periode) == 7:  # 'YYYY-MM'
            periode = f'{periode}-01'
        else:
            periode = periode[:7] + '-01'
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO bonus_bulanan (karyawan_id, periode, nominal, keterangan)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (karyawan_id, periode)
            DO UPDATE SET nominal=EXCLUDED.nominal, keterangan=EXCLUDED.keterangan, diupdate=NOW()
        ''', (karyawan_id, periode, nominal, keterangan or None))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Bonus bulanan berhasil disimpan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_bonus(bonus_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM bonus_bulanan WHERE id=%s', (bonus_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Bonus bulanan berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}

def get_shift_karyawan_tanggal(tanggal: str = None):
    """List shift assignment karyawan untuk tanggal tertentu (default hari ini).
    Beda dengan get_shift_karyawan(): ini bisa cek tanggal spesifik, bukan cuma 'aktif sekarang'."""
    if not tanggal:
        tanggal = date.today().isoformat()
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT k.id AS karyawan_id, k.nama, k.nip, dv.nama AS divisi,
                   sk.id AS sk_id, sm.id AS shift_id, sm.nama_shift,
                   sm.jam_masuk, sm.jam_pulang
            FROM karyawan k
            LEFT JOIN divisi dv ON dv.id = k.divisi_id
            LEFT JOIN shift_karyawan sk
                ON sk.karyawan_id = k.id
                AND sk.berlaku_dari <= %s
                AND (sk.berlaku_sampai IS NULL OR sk.berlaku_sampai >= %s)
            LEFT JOIN shift_master sm ON sm.id = sk.shift_id
            ORDER BY k.nama
        ''', (tanggal, tanggal))
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            if r['jam_masuk']:  r['jam_masuk']  = str(r['jam_masuk'])[:5]
            if r['jam_pulang']: r['jam_pulang'] = str(r['jam_pulang'])[:5]
        return rows
    except Exception as e:
        print(f"[ERROR] get_shift_karyawan_tanggal: {e}")
        return []


# ── GRUP SHIFT ────────────────────────────────────────────────────────────────

def get_grup_shift_list() -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute('''
            SELECT g.id, g.nama_grup, g.tanggal_mulai, g.keterangan,
                   COUNT(a.id) AS jumlah_anggota
            FROM grup_shift g
            LEFT JOIN grup_shift_anggota a ON a.grup_id = g.id
            GROUP BY g.id ORDER BY g.nama_grup
        ''')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            if r['tanggal_mulai']:
                r['tanggal_mulai'] = r['tanggal_mulai'].isoformat()
        return rows
    except Exception as e:
        print(f'[ERROR] get_grup_shift_list: {e}')
        return []


def get_grup_shift_detail(grup_id: int) -> dict:
    """Return grup + pola (4 minggu) + anggota."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        cur.execute('SELECT * FROM grup_shift WHERE id=%s', (grup_id,))
        grup = dict(cur.fetchone() or {})
        if not grup:
            cur.close(); conn.close()
            return {}
        if grup.get('tanggal_mulai'):
            grup['tanggal_mulai'] = grup['tanggal_mulai'].isoformat()

        cur.execute('''
            SELECT p.minggu_ke, p.shift_id, s.nama_shift, s.jam_masuk, s.jam_pulang
            FROM grup_shift_pola p
            JOIN shift_master s ON s.id = p.shift_id
            WHERE p.grup_id = %s ORDER BY p.minggu_ke
        ''', (grup_id,))
        pola = [dict(r) for r in cur.fetchall()]
        for p in pola:
            if p.get('jam_masuk'):  p['jam_masuk']  = str(p['jam_masuk'])[:5]
            if p.get('jam_pulang'): p['jam_pulang'] = str(p['jam_pulang'])[:5]

        cur.execute('''
            SELECT a.id AS anggota_id, k.id AS karyawan_id, k.nama, k.nip
            FROM grup_shift_anggota a
            JOIN karyawan k ON k.id = a.karyawan_id
            WHERE a.grup_id = %s ORDER BY k.nama
        ''', (grup_id,))
        anggota = [dict(r) for r in cur.fetchall()]

        cur.close(); conn.close()
        grup['pola']    = pola
        grup['anggota'] = anggota
        return grup
    except Exception as e:
        print(f'[ERROR] get_grup_shift_detail: {e}')
        return {}


def tambah_grup_shift(nama_grup: str, tanggal_mulai: str, keterangan: str = '') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO grup_shift (nama_grup, tanggal_mulai, keterangan)
            VALUES (%s, %s, %s) RETURNING id
        ''', (nama_grup.strip(), tanggal_mulai, keterangan or None))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f'Grup {nama_grup} berhasil dibuat'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_grup_shift(grup_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM grup_shift WHERE id=%s', (grup_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Grup berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def set_pola_grup_shift(grup_id: int, pola: dict) -> dict:
    """pola = {1: shift_id, 2: shift_id, 3: shift_id, 4: shift_id}"""
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        for minggu_ke, shift_id in pola.items():
            cur.execute('''
                INSERT INTO grup_shift_pola (grup_id, minggu_ke, shift_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (grup_id, minggu_ke)
                DO UPDATE SET shift_id = EXCLUDED.shift_id
            ''', (grup_id, int(minggu_ke), int(shift_id)))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Pola rotasi berhasil disimpan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def set_anggota_grup_shift(grup_id: int, karyawan_ids: list) -> dict:
    """Replace semua anggota grup dengan list baru."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        # Hapus dari grup lain dulu (1 karyawan hanya boleh 1 grup)
        if karyawan_ids:
            cur.execute(
                'DELETE FROM grup_shift_anggota WHERE karyawan_id = ANY(%s)',
                (karyawan_ids,)
            )
        # Hapus anggota lama grup ini
        cur.execute('DELETE FROM grup_shift_anggota WHERE grup_id=%s', (grup_id,))
        # Insert baru
        for kid in karyawan_ids:
            cur.execute(
                'INSERT INTO grup_shift_anggota (grup_id, karyawan_id) VALUES (%s, %s)',
                (grup_id, int(kid))
            )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f'{len(karyawan_ids)} anggota berhasil disimpan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_anggota_grup_shift(anggota_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM grup_shift_anggota WHERE id=%s', (anggota_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Anggota berhasil dihapus dari grup'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def get_jadwal_grup_4minggu(karyawan_id: int) -> list:
    """
    Hitung jadwal shift 4 minggu ke depan untuk karyawan berdasarkan grup & pola rotasi.
    Return list of {minggu, tgl_mulai, tgl_akhir, shift_id, nama_shift, jam_masuk, jam_pulang}
    """
    from datetime import date, timedelta
    try:
        conn = get_db_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # Cari grup karyawan
        cur.execute('''
            SELECT g.id AS grup_id, g.nama_grup, g.tanggal_mulai,
                   p.minggu_ke, p.shift_id,
                   s.nama_shift, s.jam_masuk, s.jam_pulang
            FROM grup_shift_anggota a
            JOIN grup_shift g ON g.id = a.grup_id
            JOIN grup_shift_pola p ON p.grup_id = g.id
            JOIN shift_master s ON s.id = p.shift_id
            WHERE a.karyawan_id = %s
            ORDER BY p.minggu_ke
        ''', (karyawan_id,))
        rows = cur.fetchall()
        cur.close(); conn.close()

        if not rows:
            return []

        grup_info   = rows[0]
        tanggal_mulai = grup_info['tanggal_mulai']
        nama_grup   = grup_info['nama_grup']

        # Buat dict pola: {minggu_ke: {...}}
        pola = {r['minggu_ke']: dict(r) for r in rows}

        # Hitung minggu ke berapa sekarang relatif dari tanggal_mulai
        today = date.today()
        # Mulai dari Senin minggu ini
        senin_ini = today - timedelta(days=today.weekday())

        selisih_hari = (senin_ini - tanggal_mulai).days
        minggu_offset = selisih_hari // 7  # bisa negatif kalau belum mulai

        hasil = []
        for i in range(4):
            senin = senin_ini + timedelta(weeks=i)
            minggu_absolut = minggu_offset + i
            # Rotasi 4 minggu (1-indexed)
            minggu_ke = (minggu_absolut % 4) + 1
            shift = pola.get(minggu_ke, {})
            hasil.append({
                'minggu'     : i + 1,
                'nama_grup'  : nama_grup,
                'minggu_ke'  : minggu_ke,
                'tgl_mulai'  : senin.isoformat(),
                'tgl_akhir'  : (senin + timedelta(days=6)).isoformat(),
                'shift_id'   : shift.get('shift_id'),
                'nama_shift' : shift.get('nama_shift', '-'),
                'jam_masuk'  : str(shift.get('jam_masuk', '') or '')[:5],
                'jam_pulang' : str(shift.get('jam_pulang', '') or '')[:5],
            })
        return hasil
    except Exception as e:
        print(f'[ERROR] get_jadwal_grup_4minggu: {e}')
        return []