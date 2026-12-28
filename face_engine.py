import os, pickle, json, re
from pathlib import Path
from datetime import datetime, date, time, timedelta

import numpy as np
import cv2
from dotenv import load_dotenv
import pymysql
import pymysql.cursors
import pymysql.converters
from pymysql.constants import FIELD_TYPE

load_dotenv()

# ── InsightFace ───────────────────────────────────────────────────────────────
try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False

# ── Konstanta ─────────────────────────────────────────────────────────────────
EMBEDDINGS_PATH   = Path("data/registered_faces/embeddings.pkl")
FACES_DIR         = Path("data/registered_faces")
SIMILARITY_THRESH = float(os.getenv("SIMILARITY_THRESH", "0.40"))
DET_SIZE          = (640, 640)
# ponytail: ambang kualitas frame heuristik; kalibrasi ulang bila kamera lapangan beda
QUALITY_MIN_DIM        = 160
QUALITY_MIN_BRIGHTNESS = 50
QUALITY_MAX_BRIGHTNESS = 220
QUALITY_MIN_SHARPNESS  = 60
# ponytail: ambang EAR blink heuristik; kalibrasi ulang per kamera/pencahayaan
LIVENESS_EAR_OPEN       = float(os.getenv("LIVENESS_EAR_OPEN", "0.20"))
LIVENESS_EAR_DROP       = float(os.getenv("LIVENESS_EAR_DROP", "0.70"))
LIVENESS_EAR_CLOSED_MAX = float(os.getenv("LIVENESS_EAR_CLOSED_MAX", "0.18"))
LIVENESS_MAX_FRAMES     = int(os.getenv("LIVENESS_MAX_FRAMES", "10"))


def haversine_m(lat1, lon1, lat2, lon2):
    import math
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(a))


def get_geofence_config():
    """(lat, lon, radius_m) atau None bila OFFICE_* belum diisi / radius 0."""
    try:
        lat = float(os.getenv("OFFICE_LAT") or "")
        lon = float(os.getenv("OFFICE_LON") or "")
        radius = float(os.getenv("OFFICE_RADIUS_M") or "0")
    except ValueError:
        return None
    return (lat, lon, radius) if radius > 0 else None


def assess_face_quality(img_bgr) -> dict:
    """Heuristik kualitas frame: resolusi, pencahayaan, ketajaman (Laplacian variance)."""
    issues = []
    h, w = img_bgr.shape[:2]
    if min(h, w) < QUALITY_MIN_DIM:
        issues.append(f"Resolusi foto terlalu kecil ({w}x{h}, minimal {QUALITY_MIN_DIM}px)")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness < QUALITY_MIN_BRIGHTNESS:
        issues.append("Pencahayaan terlalu gelap")
    elif brightness > QUALITY_MAX_BRIGHTNESS:
        issues.append("Pencahayaan terlalu terang")
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < QUALITY_MIN_SHARPNESS:
        issues.append("Gambar buram, tahan kamera lebih stabil")
    return {
        "ok": not issues,
        "score": max(0, 100 - 30 * len(issues)),
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "issues": issues,
    }


def frame_signature(img_bgr):
    """Signature 64x64 grayscale float32 untuk deteksi frame statis (liveness)."""
    return cv2.cvtColor(cv2.resize(img_bgr, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _ear(pts) -> float:
    """Eye Aspect Ratio dari 6 titik mata (landmark 68)."""
    p = np.asarray(pts, dtype=np.float64)[:, :2]
    vert = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    hori = 2.0 * np.linalg.norm(p[0] - p[3]) + 1e-9
    return float(vert / hori)


def eye_aspect_ratio(lm68) -> float:
    pts = np.asarray(lm68, dtype=np.float64)
    return (_ear(pts[36:42]) + _ear(pts[42:48])) / 2.0


def blink_decision(ears: list) -> tuple:
    """(ok, reason, detail) dari deretan EAR burst frame."""
    vals = [float(e) for e in ears if e is not None]
    detail = {
        'max_ear': round(max(vals), 3) if vals else None,
        'min_ear': round(min(vals), 3) if vals else None,
    }
    if len(vals) < 2:
        return False, "Wajah tidak terdeteksi stabil. Posisikan wajah di tengah kamera lalu ulangi.", detail
    mx, mn = max(vals), min(vals)
    if mx < LIVENESS_EAR_OPEN:
        return False, "Mata tidak terlihat terbuka. Buka mata lalu kedipkan saat diminta.", detail
    if mn > min(LIVENESS_EAR_CLOSED_MAX, mx * LIVENESS_EAR_DROP):
        return False, "Kedipan mata tidak terdeteksi. Kedipkan mata saat diminta lalu ulangi.", detail
    return True, "Kedipan mata terverifikasi.", detail

# MySQL — satu-satunya sumber data (user, karyawan, absensi)
DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")
DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


#  MYSQL HELPERS

def _conv_time(value):
    """MySQL TIME -> datetime.time supaya pemakaian str()/datetime.combine sama seperti MySQL."""
    if value is None:
        return None
    s = value.decode() if isinstance(value, bytes) else value
    h, m, sec = s.split(":")
    h, m, sec = int(h), int(m), int(float(sec))
    # ponytail: TIME >=24 jam / negatif jatuh ke timedelta; aplikasi hanya menulis jam 00:00-23:59
    return time(h, m, sec) if 0 <= h < 24 else timedelta(hours=h, minutes=m, seconds=sec)


_CONV = pymysql.converters.conversions.copy()
_CONV[FIELD_TYPE.TIME] = _conv_time


def get_db_connection():
    return pymysql.connect(
        host=DB_HOST, port=int(DB_PORT or 3306), database=DB_NAME,
        user=DB_USER, password=DB_PASSWORD, charset="utf8mb4",
        conv=_CONV, autocommit=False,
    )


def _append_audit_log(event_type: str, payload: dict):
    try:
        log_dir = Path("data/logs")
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
    Cek koneksi ke MySQL dan status model InsightFace.
    Dipakai oleh endpoint /health.
    """
    result = {
        "database":   {"status": "error", "detail": ""},
        "face_model": {"status": "error", "detail": ""},
        "embeddings": {"jumlah_karyawan": 0},
    }

    # Cek MySQL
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
    """Cek koneksi ke MySQL. Untuk setup tabel jalankan: python table.py"""
    try:
        conn = get_db_connection()
        conn.close()
        print("[INFO] Koneksi MySQL OK")
    except Exception as e:
        print(f"[ERROR] Koneksi MySQL gagal: {e}")


def seed_admin():
    """Buat akun admin awal dari env ADMIN_EMAIL/ADMIN_PASSWORD bila belum ada."""
    import secrets
    from werkzeug.security import generate_password_hash
    try:
        email = (os.getenv("ADMIN_EMAIL") or "admin@local").strip().lower()
        password = os.getenv("ADMIN_PASSWORD")
        generated = not password
        if generated:
            password = secrets.token_urlsafe(12)
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT id FROM `user` WHERE email = %s', (email,))
        if cur.fetchone() is None:
            cur.execute(
                'INSERT INTO `user` (username, email, password, role, nip, is_login, address) '
                'VALUES (%s, %s, %s, %s, %s, %s, %s)',
                ("admin", email, generate_password_hash(password), "admin", None, False, None)
            )
            conn.commit()
            if generated:
                print(f"[INFO] Akun admin awal dibuat: {email} / {password}")
            else:
                print(f"[INFO] Akun admin awal dibuat: {email}")
        cur.close()
        conn.close()
    except Exception as e:
        print(f"[ERROR] Gagal seed admin: {e}")

def get_users():
    """List semua user dari tabel 'user' MySQL."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('SELECT id, nip, username, email, role, is_login, address FROM `user` ORDER BY id')
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f"[ERROR] get_users: {e}")
        return []


def get_user_by_email(email: str):
    """Ambil user dari tabel 'user' MySQL berdasarkan email."""
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute(
            'SELECT id, nip, username, email, password, role, is_login, address, session_version '
            'FROM `user` WHERE email = %s',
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute(
            'SELECT id, nip, username, email, password, role, is_login, address, session_version '
            'FROM `user` WHERE id = %s',
            (user_id,)
        )
        row = cur.fetchone()
        cur.close(); conn.close()
        return dict(row) if row else None
    except Exception as e:
        print(f"[ERROR] get_user_by_id: {e}")
        return None


def get_session_version(user_id: int):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('SELECT session_version FROM `user` WHERE id = %s', (user_id,))
        row = cur.fetchone()
        cur.close(); conn.close()
        return row[0] if row else None
    except Exception as e:
        print(f"[ERROR] get_session_version: {e}")
        return None


def tambah_user(email, username, password, role="karyawan", nip=None) -> dict:
    """Buat user login baru langsung di MySQL."""
    from werkzeug.security import generate_password_hash
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT id FROM `user` WHERE email = %s', (email,))
        if cur.fetchone():
            cur.close(); conn.close()
            return {"success": False, "msg": f"Email '{email}' sudah terdaftar"}
        cur.execute(
            'INSERT INTO `user` (nip, username, email, password, role) '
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
        cur.execute('DELETE FROM `user` WHERE id = %s', (user_id,))
        conn.commit()
        cur.close(); conn.close()
        return True
    except Exception as e:
        print(f"[ERROR] hapus_user: {e}")
        return False

def get_karyawan_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
            "foto_urls": json.loads(r["foto_urls"]) if isinstance(r["foto_urls"], str) else (r["foto_urls"] or []),
        } for r in rows]
    except Exception as e:
        print(f"[ERROR] get_karyawan_list: {e}")
        return []

def register_karyawan_db(nip_input: str, nama: str, divisi_id, foto_urls: list = None,
                         karyawan_id: int = None) -> int:
    import json
    foto_json = json.dumps(foto_urls or [])
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        if karyawan_id:
            cur.execute(
                "UPDATE karyawan SET nama = %s, divisi_id = %s, nip = %s, foto_urls = %s WHERE id = %s",
                (nama, divisi_id or None, nip_input or None, foto_json, karyawan_id)
            )
            if cur.rowcount == 0:
                raise ValueError("Karyawan tidak ditemukan")
        else:
            if nip_input:
                cur.execute("SELECT id FROM karyawan WHERE nip = %s LIMIT 1", (nip_input,))
                if cur.fetchone():
                    raise ValueError("NIP sudah terdaftar — gunakan Registrasi Ulang Wajah")
            cur.execute(
                "INSERT INTO karyawan (nama, nip, divisi_id, foto_urls) VALUES (%s, %s, %s, %s)",
                (nama, nip_input or None, divisi_id or None, foto_json)
            )
            karyawan_id = cur.lastrowid
        conn.commit()
    finally:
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

def _reverse_geocode(lat: float, lon: float, attempts: int = 3) -> str:
    """Reverse-geocode koordinat jadi teks alamat pakai Nominatim (OSM).
    Kalau gagal atau kosong, kembalikan label koordinat singkat."""
    import urllib.request, urllib.error, json as _json, time as _time

    url = (
        "https://nominatim.openstreetmap.org/reverse?"
        f"lat={lat}&lon={lon}&format=json&addressdetails=1&accept-language=id"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "AbsensiSystem/1.0"})

    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
            a = data.get("address", {})
            if not a:
                return f"({_fmt_coord(lat)}, {_fmt_coord(lon)})"

            road_raw = a.get("road") or a.get("pedestrian") or a.get("footway") or a.get("path") or ""
            jalan = road_raw
            if jalan and not re.match(r"^(jl\.?|jalan|gg\.?|gang)\\s", jalan, re.I):
                jalan = "Jl. " + jalan
            if a.get("house_number") and jalan:
                jalan += " No." + a["house_number"]
            if not jalan and a.get("municipality"):
                jalan = "Jl. " + a["municipality"]

            kel = (a.get("suburb") or a.get("quarter") or a.get("neighbourhood") or a.get("village") or "").strip()
            raw_kec = a.get("city_district") or a.get("district") or a.get("municipality") or ""
            kec = raw_kec if raw_kec.lower().startswith("kec") else (f"Kec. {raw_kec}" if raw_kec else "")

            kabkota = ""
            if a.get("county"):
                c = a["county"]
                kabkota = c if re.match(r"^(kabupaten|kota)", c, re.I) else f"Kabupaten {c}"
            elif a.get("city"):
                c = a["city"]
                kabkota = c if re.match(r"^(kabupaten|kota)", c, re.I) else f"Kota {c}"

            provinsi = a.get("state", "").strip()
            kodepos  = a.get("postcode", "").strip()

            parts = [jalan, kel, kec, kabkota, provinsi, kodepos]
            parts = [p for p in parts if p]
            return ", ".join(parts) if parts else data.get("display_name", f"({_fmt_coord(lat)}, {_fmt_coord(lon)})")

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            last_err = e
            if attempt < attempts:
                _time.sleep(2 * attempt)
            continue

    # semua attempt gagal — kembalikan label koordinat singkat
    return f"({_fmt_coord(lat)}, {_fmt_coord(lon)})"


def _fmt_coord(v: float) -> str:
    v = abs(v)
    if v == int(v):
        return str(int(v))
    return f"{v:.5f}".rstrip("0").rstrip(".")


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

    # Jika location masih berupa koordinat mentah (mis. "-7.23136, 112.76195"),
    # ubah jadi teks yang lebih terbaca sebelum disimpan.
    if location and re.match(r'^-?\d+\.?\d*\s*,\s*-?\d+\.?\d*$', location.strip()):
        parts = [p.strip() for p in location.split(",")]
        if len(parts) == 2:
            try:
                lat = float(parts[0]); lon = float(parts[1])
                lat_d = "Lintang " + (str(abs(lat)) if lat == int(lat) else f"{lat:.5f}").rstrip("0").rstrip(".")
                lon_d = "Bujur " + (str(abs(lon)) if lon == int(lon) else f"{lon:.5f}").rstrip("0").rstrip(".")
                loc_label = "(" + ", ".join([lat_d, lon_d]) + ")"
                if location.strip() != loc_label:
                    location = loc_label
            except (ValueError, TypeError):
                pass

    # ── Reverse-geocode koordinat mentah jadi teks alamat (server-side) ──
    coord_match = None
    if location and isinstance(location, str):
        lm = re.match(r"^\\(Lintang\\s+(-?[\\d.]+)\\s*,\\s*Bujur\\s+(-?[\\d.]+)\\)$", location.strip())
        if lm:
            coord_match = (float(lm.group(1)), float(lm.group(2)))
        else:
            rm = re.match(r"^(-?[\\d.]+)\\s*,\\s*(-?[\\d.]+)$", location.strip())
            if rm:
                coord_match = (float(rm.group(1)), float(rm.group(2)))

    if coord_match:
        lat, lon = coord_match
        try:
            location = _reverse_geocode(lat, lon)
        except Exception:
            # fallback: label koordinat yang lebih ringkas
            def _f(v):
                v = abs(v)
                if v == int(v):
                    return str(int(v))
                return f"{v:.5f}".rstrip("0").rstrip(".")
            location = f"({_f(lat)}, {_f(lon)})"

    if location and len(location) > 255:
        location = location[:252] + " ..."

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
        cur = conn.cursor(pymysql.cursors.DictCursor)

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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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

    def blink_liveness(self, frames_bgr) -> dict:
        """Deteksi kedipan dari burst frame (anti foto/video statis)."""
        if self.app is None:
            return {"ok": False, "method": "blink", "frames": len(frames_bgr), "face_frames": 0,
                    "max_ear": None, "min_ear": None,
                    "reason": "Mesin pengenalan wajah belum siap."}
        det = getattr(self.app, "det_model", None)
        lm  = getattr(self.app, "models", {}).get("landmark_3d_68")
        ears, face_frames = [], 0
        for img in frames_bgr:
            try:
                if det is not None and lm is not None:
                    from insightface.app.common import Face
                    bboxes, kpss = det.detect(img, max_num=1, metric="default")
                    if bboxes is None or len(bboxes) == 0:
                        ears.append(None); continue
                    face = Face(bbox=bboxes[0, :4],
                                kps=kpss[0] if kpss is not None else None,
                                det_score=float(bboxes[0][4]))
                    lm.get(img, face)
                    lm68 = face["landmark_3d_68"]
                else:
                    faces = self.app.get(img)
                    if not faces:
                        ears.append(None); continue
                    lm68 = max(faces, key=lambda f: f.det_score).landmark_3d_68
                if lm68 is None:
                    ears.append(None); continue
                face_frames += 1
                ears.append(eye_aspect_ratio(lm68))
            except Exception:
                ears.append(None)
        ok, reason, detail = blink_decision(ears)
        # ponytail: max_num=1, belum anti replay video yang menampilkan kedipan;
        # tambah challenge acak (senyum/tengok) atau model anti-spoof bila perlu.
        return {"ok": ok, "method": "blink", "reason": reason,
                "frames": len(frames_bgr), "face_frames": face_frames, **detail}

    def register(self, nip: str, nama: str, divisi_id, images: list, base_url: str = "",
                 karyawan_id: int = None) -> dict:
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
            if karyawan_id:
                karyawan_id = register_karyawan_db(nip, nama, divisi_id, [], karyawan_id=karyawan_id)
            else:
                karyawan_id = register_karyawan_db(nip, nama, divisi_id, [])
            nip_key = str(karyawan_id)
        except Exception as e:
            return {"success": False, "msg": f"Gagal daftar ke database: {e}"}

        face_dir = FACES_DIR / nip_key
        face_dir.mkdir(parents=True, exist_ok=True)
        foto_urls = []
        written = set()
        for i, img in enumerate(images[:5]):
            filename = f"ref_{i}.jpg"
            cv2.imwrite(str(face_dir / filename), self._to_bgr(img))
            written.add(filename)
            foto_urls.append(f"{base_url}/registered_faces/{karyawan_id}/{filename}")
        for old in face_dir.glob("ref_*.jpg"):
            if old.name not in written:
                old.unlink(missing_ok=True)

        register_karyawan_db(nip, nama, divisi_id, foto_urls, karyawan_id=karyawan_id)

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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
            ON DUPLICATE KEY UPDATE shift_id = VALUES(shift_id),
                                    berlaku_sampai = VALUES(berlaku_sampai)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('''
            SELECT a.id AS absensi_id, a.tanggal, a.check_in, a.check_out, a.location,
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
                'absensi_id': r['absensi_id'],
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('SELECT nip, tanggal FROM overtime_request WHERE id = %s', (req_id,))
        req = cur.fetchone()
        cur.execute(
            'UPDATE overtime_request SET status = %s, catatan_admin = %s WHERE id = %s',
            (status, catatan, req_id)
        )
        conn.commit(); cur.close(); conn.close()
        if req:
            tgl = req['tanggal'].strftime('%Y-%m-%d') if req['tanggal'] else '-'
            pesan = f"Pengajuan lembur tanggal {tgl}: {status}." + (f" Catatan: {catatan}" if catatan else '')
            buat_notifikasi_nip(req['nip'], 'Status Lembur', pesan, '/overtime')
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('SELECT nip, tanggal FROM home_early_request WHERE id = %s', (req_id,))
        req = cur.fetchone()
        cur.execute(
            'UPDATE home_early_request SET status = %s, catatan_admin = %s WHERE id = %s',
            (status, catatan, req_id)
        )
        conn.commit(); cur.close(); conn.close()
        if req:
            tgl = req['tanggal'].strftime('%Y-%m-%d') if req['tanggal'] else '-'
            pesan = f"Pengajuan pulang awal tanggal {tgl}: {status}." + (f" Catatan: {catatan}" if catatan else '')
            buat_notifikasi_nip(req['nip'], 'Status Pulang Awal', pesan, '/home-early')
        return {'success': True, 'msg': f'Status diubah ke {status}'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── DIVISI ───────────────────────────────────────────────────────────────────

def get_divisi_list():
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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


# ── LOKASI KANTOR (multi-geofence) ────────────────────────────────────────────

def get_lokasi_list(only_active: bool = False):
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        sql = 'SELECT * FROM lokasi_kantor'
        if only_active:
            sql += ' WHERE aktif = 1'
        sql += ' ORDER BY nama'
        cur.execute(sql)
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        return rows
    except Exception as e:
        print(f'[ERROR] get_lokasi_list: {e}')
        return []


def get_nearest_lokasi(lat, lon, lokasi_list=None):
    """Lokasi aktif terdekat dari (lat, lon) beserta distance_m, atau None."""
    rows = lokasi_list if lokasi_list is not None else get_lokasi_list(only_active=True)
    best = None
    for r in rows:
        try:
            d = haversine_m(float(lat), float(lon), float(r['lat']), float(r['lon']))
        except (TypeError, ValueError):
            continue
        if best is None or d < best['distance_m']:
            best = dict(r, distance_m=d)
    return best


def tambah_lokasi(nama: str, lat: float, lon: float, radius_m: int = 100, aktif: bool = True) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO lokasi_kantor (nama, lat, lon, radius_m, aktif) VALUES (%s, %s, %s, %s, %s)',
            (nama, lat, lon, radius_m, 1 if aktif else 0)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Lokasi '{nama}' berhasil ditambahkan"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def edit_lokasi(lokasi_id: int, nama: str, lat: float, lon: float, radius_m: int = 100, aktif: bool = True) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'UPDATE lokasi_kantor SET nama=%s, lat=%s, lon=%s, radius_m=%s, aktif=%s WHERE id=%s',
            (nama, lat, lon, radius_m, 1 if aktif else 0, lokasi_id)
        )
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': f"Lokasi '{nama}' berhasil diupdate"}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_lokasi(lokasi_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('DELETE FROM lokasi_kantor WHERE id=%s', (lokasi_id,))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Lokasi berhasil dihapus'}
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
                'UPDATE `user` SET email=%s, username=%s, role=%s, nip=%s, password=%s WHERE id=%s',
                (email, username, role, nip or None, generate_password_hash(password), user_id)
            )
        else:
            cur.execute(
                'UPDATE `user` SET email=%s, username=%s, role=%s, nip=%s WHERE id=%s',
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
            ON DUPLICATE KEY UPDATE gaji_harian=VALUES(gaji_harian), diupdate=NOW()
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
            ON DUPLICATE KEY UPDATE nominal=VALUES(nominal), keterangan=VALUES(keterangan), diupdate=NOW()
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
            ON DUPLICATE KEY UPDATE rate_per_jam=VALUES(rate_per_jam), keterangan=VALUES(keterangan), diupdate=NOW()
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
    dianggap lembur dan dibayar terpisah lewat overtime_request yang diajukan
    (approved + pending, kecuali ditolak).
    Selisih (jam_normal - durasi_aktual) dicatat sebagai "pulang cepat".
    """
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)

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
            WHERE tanggal BETWEEN %s AND %s AND status = 'approved'
            GROUP BY karyawan_id
        ''', (tgl_awal, tgl_akhir))
        izin_map = {r['karyawan_id']: int(r['jumlah']) for r in cur.fetchall()}

        # Overtime: semua request yang DIAJUKAN (approved + pending),
        # kecuali yang ditolak — kolom Lembur dihitung dari request karyawan
        cur.execute('''
            SELECT karyawan_id, tanggal, jam_mulai, jam_selesai
            FROM overtime_request
            WHERE status <> 'rejected'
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
            WHERE periode BETWEEN %s AND %s
            GROUP BY karyawan_id
        ''', (str(tgl_awal)[:7] + '-01', str(tgl_akhir)[:7] + '-01'))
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
            pot_pulang_cepat  = pot_map.get('pulang_cepat', 0) * d['pulang_cepat_jam']
            bonus_lembur      = rate_lembur * lembur_jam
            bonus_bulanan     = bonus_map.get(kid, 0)
            total_terima      = gaji_kotor - p_lupa_absen - p_terlambat - pot_pulang_cepat + bonus_lembur + bonus_bulanan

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
                'potongan_pulang_cepat': pot_pulang_cepat,
                'bonus_lembur':       bonus_lembur,
                'bonus_bulanan':      bonus_bulanan,
                'total_terima':       total_terima,
            })
        return result
    except Exception as e:
        print(f'[ERROR] get_laporan_gaji: {e}')
        return []

# ── IZIN SAKIT ───────────────────────────────────────────────────────────────

def _sesuaikan_saldo_izin(cur, karyawan_id: int, tambah: bool):
    if tambah:
        cur.execute('''
            INSERT INTO saldo_cuti (karyawan_id, jatah_cuti, terpakai) VALUES (%s, 12, 1)
            ON DUPLICATE KEY UPDATE terpakai = terpakai + 1
        ''', (karyawan_id,))
    else:
        cur.execute('UPDATE saldo_cuti SET terpakai = GREATEST(terpakai - 1, 0) WHERE karyawan_id=%s', (karyawan_id,))


def get_izin_sakit_list(karyawan_id: int = None, tgl_awal: str = None, tgl_akhir: str = None, status: str = None) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        where, params = [], []
        if karyawan_id:
            where.append('iz.karyawan_id = %s'); params.append(karyawan_id)
        if tgl_awal and tgl_akhir:
            where.append('iz.tanggal BETWEEN %s AND %s'); params.extend([tgl_awal, tgl_akhir])
        if status:
            where.append('iz.status = %s'); params.append(status)
        cur.execute(
            'SELECT iz.id, iz.karyawan_id, k.nama, k.nip, d.nama AS divisi, '
            'iz.tanggal, iz.jenis, iz.keterangan, iz.bukti_file, iz.dibuat, '
            'iz.status, iz.catatan_admin, iz.diproses, iz.diproses_oleh '
            'FROM izin_sakit iz JOIN karyawan k ON k.id = iz.karyawan_id '
            'LEFT JOIN divisi d ON d.id = k.divisi_id '
            + ('WHERE ' + ' AND '.join(where) + ' ' if where else '')
            + 'ORDER BY iz.tanggal DESC', tuple(params)
        )
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['tanggal']  = r['tanggal'].strftime('%Y-%m-%d') if r['tanggal'] else '-'
            r['dibuat']   = r['dibuat'].strftime('%Y-%m-%d %H:%M') if r['dibuat'] else '-'
            r['diproses'] = r['diproses'].strftime('%Y-%m-%d %H:%M') if r['diproses'] else '-'
            r['status']   = r['status'] or 'approved'
        return rows
    except Exception as e:
        print(f'[ERROR] get_izin_sakit_list: {e}')
        return []


def tambah_izin_sakit(karyawan_id: int, tanggal: str, jenis: str, keterangan: str = '',
                      bukti_file: str = None, status: str = 'approved') -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO izin_sakit (karyawan_id, tanggal, jenis, keterangan, bukti_file, status) '
            'VALUES (%s, %s, %s, %s, %s, %s)',
            (karyawan_id, tanggal, jenis, keterangan or None, bukti_file, status)
        )
        new_id = cur.lastrowid
        cur.execute('SELECT nip FROM karyawan WHERE id = %s', (karyawan_id,))
        row = cur.fetchone()
        if status == 'approved' and (jenis or '').strip().lower() == 'izin':
            _sesuaikan_saldo_izin(cur, karyawan_id, True)
        conn.commit(); cur.close(); conn.close()
        if row and row[0]:
            if status == 'pending':
                pesan = f"Pengajuan {(jenis or '').lower()} tanggal {tanggal} menunggu persetujuan admin."
                buat_notifikasi_nip(row[0], 'Pengajuan Izin / Sakit', pesan, '/surat-izin')
            else:
                pesan = f"{(jenis or '').capitalize()} tanggal {tanggal} telah dicatat." + (f" Keterangan: {keterangan}" if keterangan else '')
                buat_notifikasi_nip(row[0], 'Izin / Sakit Dicatat', pesan, '/surat-izin')
        return {'success': True, 'msg': 'Data izin/sakit berhasil ditambahkan', 'id': new_id}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def update_izin_sakit_status(izin_id: int, status: str, catatan: str = '', diproses_oleh: int = None) -> dict:
    if status not in ('pending', 'approved', 'rejected'):
        return {'success': False, 'msg': 'Status tidak valid'}
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('SELECT karyawan_id, tanggal, jenis, status FROM izin_sakit WHERE id = %s', (izin_id,))
        row = cur.fetchone()
        if not row:
            cur.close(); conn.close()
            return {'success': False, 'msg': 'Data izin/sakit tidak ditemukan'}
        lama = row['status'] or 'approved'
        cur.execute(
            'UPDATE izin_sakit SET status = %s, catatan_admin = %s, diproses_oleh = %s, diproses = NOW() WHERE id = %s',
            (status, catatan or None, diproses_oleh, izin_id)
        )
        if lama != status and (row['jenis'] or '').strip().lower() == 'izin':
            if status == 'approved':
                _sesuaikan_saldo_izin(cur, row['karyawan_id'], True)
            elif lama == 'approved':
                _sesuaikan_saldo_izin(cur, row['karyawan_id'], False)
        cur.execute('SELECT nip FROM karyawan WHERE id = %s', (row['karyawan_id'],))
        k = cur.fetchone()
        conn.commit(); cur.close(); conn.close()
        if k and k.get('nip') and lama != status:
            tgl = row['tanggal'].strftime('%Y-%m-%d') if row['tanggal'] else '-'
            label = {'approved': 'disetujui', 'rejected': 'ditolak',
                     'pending': 'dikembalikan ke menunggu'}[status]
            pesan = f"Pengajuan {(row['jenis'] or '').lower()} tanggal {tgl} {label}." + (f" Catatan: {catatan}" if catatan else '')
            buat_notifikasi_nip(k['nip'], 'Status Izin / Sakit', pesan, '/surat-izin')
        return {'success': True, 'msg': 'Status pengajuan berhasil diperbarui'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def edit_izin_sakit(izin_id: int, tanggal: str, jenis: str, keterangan: str = '', bukti_file: str = None) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('SELECT karyawan_id, jenis, status FROM izin_sakit WHERE id = %s', (izin_id,))
        old = cur.fetchone()
        cur.execute(
            'UPDATE izin_sakit SET tanggal=%s, jenis=%s, keterangan=%s, bukti_file=COALESCE(%s, bukti_file) WHERE id=%s',
            (tanggal, jenis, keterangan or None, bukti_file, izin_id)
        )
        if old and (old['status'] or 'approved') == 'approved':
            before = (old['jenis'] or '').strip().lower() == 'izin'
            after  = (jenis or '').strip().lower() == 'izin'
            if before != after:
                _sesuaikan_saldo_izin(cur, old['karyawan_id'], after)
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Data izin/sakit berhasil diupdate'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def hapus_izin_sakit(izin_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('SELECT karyawan_id, jenis, status FROM izin_sakit WHERE id=%s', (izin_id,))
        row = cur.fetchone()
        cur.execute('DELETE FROM izin_sakit WHERE id=%s', (izin_id,))
        if row and (row['status'] or 'approved') == 'approved' and (row['jenis'] or '').strip().lower() == 'izin':
            _sesuaikan_saldo_izin(cur, row['karyawan_id'], False)
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Data izin/sakit berhasil dihapus'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


def get_saldo_cuti_list() -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('''
            SELECT k.id AS karyawan_id, k.nip, k.nama, d.nama AS divisi,
                   COALESCE(s.jatah_cuti, 12) AS jatah_cuti,
                   COALESCE(s.terpakai, 0) AS terpakai
            FROM karyawan k
            LEFT JOIN divisi d ON d.id = k.divisi_id
            LEFT JOIN saldo_cuti s ON s.karyawan_id = k.id
            ORDER BY k.nama
        ''')
        rows = cur.fetchall()
        cur.close(); conn.close()
        return [{
            'karyawan_id': r['karyawan_id'],
            'nip': r['nip'] or '-',
            'nama': r['nama'],
            'divisi': r['divisi'] or '-',
            'jatah_cuti': int(r['jatah_cuti']),
            'terpakai': int(r['terpakai']),
            'sisa': int(r['jatah_cuti']) - int(r['terpakai']),
        } for r in rows]
    except Exception as e:
        print(f'[ERROR] get_saldo_cuti_list: {e}')
        return []


def set_saldo_cuti(karyawan_id: int, jatah_cuti: int, terpakai: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            INSERT INTO saldo_cuti (karyawan_id, jatah_cuti, terpakai) VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE jatah_cuti = VALUES(jatah_cuti), terpakai = VALUES(terpakai)
        ''', (karyawan_id, jatah_cuti, terpakai))
        conn.commit(); cur.close(); conn.close()
        return {'success': True, 'msg': 'Saldo cuti berhasil disimpan'}
    except Exception as e:
        return {'success': False, 'msg': str(e)}


# ── NOTIFIKASI IN-APP ────────────────────────────────────────────────────────

def buat_notifikasi(user_id: int, judul: str, pesan: str = '', link: str = None):
    if not user_id:
        return
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute(
            'INSERT INTO notifikasi (user_id, judul, pesan, link) VALUES (%s, %s, %s, %s)',
            (user_id, judul, pesan or None, link)
        )
        conn.commit(); cur.close(); conn.close()
    except Exception as e:
        print(f'[ERROR] buat_notifikasi: {e}')


def buat_notifikasi_nip(nip: str, judul: str, pesan: str = '', link: str = None):
    if not nip:
        return
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT id FROM `user` WHERE nip = %s LIMIT 1', (nip,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if row:
            buat_notifikasi(row[0], judul, pesan, link)
    except Exception as e:
        print(f'[ERROR] buat_notifikasi_nip: {e}')


def get_notifikasi(user_id: int, limit: int = 20) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute(
            'SELECT id, judul, pesan, link, dibaca, dibuat FROM notifikasi '
            'WHERE user_id = %s ORDER BY id DESC LIMIT %s',
            (user_id, int(limit))
        )
        rows = [dict(r) for r in cur.fetchall()]
        cur.close(); conn.close()
        for r in rows:
            r['dibaca'] = int(r['dibaca'] or 0)
            r['dibuat'] = r['dibuat'].strftime('%Y-%m-%d %H:%M') if r['dibuat'] else '-'
        return rows
    except Exception as e:
        print(f'[ERROR] get_notifikasi: {e}')
        return []


def jumlah_notif_belum_dibaca(user_id: int) -> int:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT COUNT(*) FROM notifikasi WHERE user_id = %s AND dibaca = 0', (user_id,))
        n = int(cur.fetchone()[0] or 0)
        cur.close(); conn.close()
        return n
    except Exception as e:
        print(f'[ERROR] jumlah_notif_belum_dibaca: {e}')
        return 0


def tandai_notifikasi_dibaca(user_id: int, notif_id: int = None) -> int:
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        if notif_id:
            cur.execute('UPDATE notifikasi SET dibaca = 1 WHERE id = %s AND user_id = %s', (notif_id, user_id))
        else:
            cur.execute('UPDATE notifikasi SET dibaca = 1 WHERE user_id = %s AND dibaca = 0', (user_id,))
        n = cur.rowcount
        conn.commit(); cur.close(); conn.close()
        return n
    except Exception as e:
        print(f'[ERROR] tandai_notifikasi_dibaca: {e}')
        return 0


def kirim_pengingat_absensi(now_hm: str = None) -> int:
    """Kirim pengingat absen masuk/pulang sesuai jam env. Dedupe per user/hari/judul."""
    now_hm = now_hm or datetime.now().strftime('%H:%M')
    jadwal = []
    if os.getenv('REMINDER_MASUK', '07:45') == now_hm:
        jadwal.append(('masuk', 'Pengingat Absen Masuk', 'Jangan lupa absen masuk hari ini.', '/'))
    if os.getenv('REMINDER_PULANG', '17:00') == now_hm:
        jadwal.append(('pulang', 'Pengingat Absen Pulang', 'Anda sudah absen masuk tetapi belum absen pulang.', '/'))
    sent = 0
    for jenis, judul, pesan, link in jadwal:
        try:
            conn = get_db_connection()
            cur  = conn.cursor()
            if jenis == 'masuk':
                cur.execute(
                    "SELECT id FROM `user` WHERE nip IS NOT NULL AND nip <> '' "
                    "AND NOT EXISTS (SELECT 1 FROM notifikasi n WHERE n.user_id = `user`.id "
                    "AND n.judul = %s AND DATE(n.dibuat) = CURDATE())",
                    (judul,)
                )
            else:
                cur.execute(
                    "SELECT DISTINCT u.id FROM absensi a "
                    "JOIN karyawan k ON k.id = a.karyawan_id "
                    "JOIN `user` u ON u.nip = k.nip "
                    "WHERE a.tanggal = CURDATE() AND a.check_in IS NOT NULL AND a.check_out IS NULL "
                    "AND NOT EXISTS (SELECT 1 FROM notifikasi n WHERE n.user_id = u.id "
                    "AND n.judul = %s AND DATE(n.dibuat) = CURDATE())",
                    (judul,)
                )
            ids = [r[0] for r in cur.fetchall()]
            cur.close(); conn.close()
            for uid in ids:
                buat_notifikasi(uid, judul, pesan, link)
                sent += 1
        except Exception as e:
            print(f'[ERROR] kirim_pengingat_absensi {jenis}: {e}')
    return sent


# ── EDIT / HAPUS ABSENSI (Admin) ─────────────────────────────────────────────

def get_absensi_by_id(absensi_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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


def _fmt_jam(v):
    if v is None:
        return None
    if hasattr(v, 'strftime'):
        return v.strftime('%H:%M')
    if hasattr(v, 'total_seconds'):
        total = int(v.total_seconds())
        return f'{total // 3600:02d}:{(total % 3600) // 60:02d}'
    return str(v)[:5]


def ajukan_koreksi_absensi(absensi_id: int, karyawan_id: int, check_in_baru: str,
                           check_out_baru: str, alasan: str, diajukan_oleh) -> dict:
    """Karyawan mengajukan koreksi jam absensi untuk baris absensi miliknya."""
    try:
        alasan = (alasan or '').strip()
        if not alasan:
            return {'success': False, 'msg': 'Alasan wajib diisi.'}
        check_in_baru = (check_in_baru or '').strip()
        check_out_baru = (check_out_baru or '').strip()
        if not check_in_baru and not check_out_baru:
            return {'success': False, 'msg': 'Isi minimal jam masuk atau jam pulang baru.'}
        for label, val in (('Jam masuk baru', check_in_baru), ('Jam pulang baru', check_out_baru)):
            if val:
                try:
                    datetime.strptime(val, '%H:%M')
                except ValueError:
                    return {'success': False, 'msg': f'{label} tidak valid (format HH:MM).'}
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT tanggal FROM absensi WHERE id=%s AND karyawan_id=%s',
                    (absensi_id, karyawan_id))
        row = cur.fetchone()
        if not row:
            cur.close(); conn.close()
            return {'success': False, 'msg': 'Data absensi tidak ditemukan.'}
        cur.execute("SELECT id FROM koreksi_absensi WHERE absensi_id=%s AND status='pending' LIMIT 1",
                    (absensi_id,))
        if cur.fetchone():
            cur.close(); conn.close()
            return {'success': False, 'msg': 'Koreksi untuk absensi ini masih menunggu persetujuan admin.'}
        cur.execute(
            'INSERT INTO koreksi_absensi '
            '(absensi_id, karyawan_id, tanggal, check_in_baru, check_out_baru, alasan, diajukan_oleh) '
            'VALUES (%s, %s, %s, %s, %s, %s, %s)',
            (absensi_id, karyawan_id, row[0], check_in_baru or None, check_out_baru or None,
             alasan, diajukan_oleh)
        )
        conn.commit()
        new_id = cur.lastrowid
        cur.close(); conn.close()
        _append_audit_log('ajukan_koreksi_absensi', {
            'koreksi_id': new_id, 'absensi_id': absensi_id, 'karyawan_id': karyawan_id,
            'check_in_baru': check_in_baru, 'check_out_baru': check_out_baru,
            'diajukan_oleh': diajukan_oleh, 'success': True
        })
        return {'success': True, 'msg': 'Pengajuan koreksi absensi terkirim, menunggu persetujuan admin.'}
    except Exception as e:
        _append_audit_log('ajukan_koreksi_absensi', {'absensi_id': absensi_id, 'success': False, 'error': str(e)})
        return {'success': False, 'msg': str(e)}


def get_koreksi_absensi(status: str = None, karyawan_id: int = None) -> list:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        sql = '''
            SELECT ka.id, ka.absensi_id, ka.karyawan_id, ka.tanggal,
                   ka.check_in_baru, ka.check_out_baru, ka.alasan, ka.status,
                   ka.catatan_admin, ka.dibuat, ka.diproses,
                   k.nama, k.nip,
                   a.check_in AS check_in_lama, a.check_out AS check_out_lama
            FROM koreksi_absensi ka
            JOIN karyawan k ON k.id = ka.karyawan_id
            JOIN absensi a ON a.id = ka.absensi_id
            WHERE 1=1
        '''
        params = []
        if status:
            sql += ' AND ka.status = %s'
            params.append(status)
        if karyawan_id:
            sql += ' AND ka.karyawan_id = %s'
            params.append(karyawan_id)
        sql += ' ORDER BY ka.dibuat DESC'
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.close(); conn.close()
        result = []
        for r in rows:
            result.append({
                'id': r['id'],
                'absensi_id': r['absensi_id'],
                'karyawan_id': r['karyawan_id'],
                'nama': r['nama'],
                'nip': r['nip'] or '-',
                'tanggal': r['tanggal'].strftime('%Y-%m-%d') if r['tanggal'] else '-',
                'check_in_lama': _fmt_jam(r['check_in_lama']) or '-',
                'check_out_lama': _fmt_jam(r['check_out_lama']) or '-',
                'check_in_baru': _fmt_jam(r['check_in_baru']) or '-',
                'check_out_baru': _fmt_jam(r['check_out_baru']) or '-',
                'alasan': r['alasan'] or '',
                'status': r['status'],
                'catatan_admin': r['catatan_admin'] or '',
                'dibuat': r['dibuat'].strftime('%Y-%m-%d %H:%M') if r['dibuat'] else '-',
                'diproses': r['diproses'].strftime('%Y-%m-%d %H:%M') if r['diproses'] else '-',
            })
        return result
    except Exception as e:
        print(f'[ERROR] get_koreksi_absensi: {e}')
        return []


def proses_koreksi_absensi(koreksi_id: int, keputusan: str, catatan_admin: str, admin_id) -> dict:
    """Setujui (terapkan lewat edit_absensi) atau tolak pengajuan koreksi absensi."""
    if keputusan not in ('disetujui', 'ditolak'):
        return {'success': False, 'msg': 'Keputusan tidak valid.'}
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute('''
            SELECT ka.*, a.location AS lokasi_lama, a.shift_id AS shift_lama,
                   a.check_in AS check_in_lama, a.check_out AS check_out_lama,
                   a.tanggal AS tanggal_absensi
            FROM koreksi_absensi ka
            JOIN absensi a ON a.id = ka.absensi_id
            WHERE ka.id = %s
        ''', (koreksi_id,))
        row = cur.fetchone()
        if not row:
            cur.close(); conn.close()
            return {'success': False, 'msg': 'Pengajuan koreksi tidak ditemukan.'}
        if row['status'] != 'pending':
            cur.close(); conn.close()
            return {'success': False, 'msg': f'Pengajuan sudah diproses ({row["status"]}).'}
        cur.close(); conn.close()
        if keputusan == 'disetujui':
            ci_s = _fmt_jam(row['check_in_baru']) or _fmt_jam(row['check_in_lama']) or ''
            co_s = _fmt_jam(row['check_out_baru']) or _fmt_jam(row['check_out_lama']) or ''
            r = edit_absensi(
                row['absensi_id'],
                row['tanggal_absensi'].strftime('%Y-%m-%d') if row['tanggal_absensi'] else row['tanggal'].strftime('%Y-%m-%d'),
                ci_s, co_s, row['lokasi_lama'], admin_id, shift_id=row['shift_lama'],
            )
            if not r['success']:
                return r
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('''
            UPDATE koreksi_absensi
            SET status=%s, diproses_oleh=%s, catatan_admin=%s, diproses=NOW()
            WHERE id=%s
        ''', (keputusan, admin_id, (catatan_admin or '').strip() or None, koreksi_id))
        conn.commit(); cur.close(); conn.close()
        _append_audit_log('proses_koreksi_absensi', {
            'koreksi_id': koreksi_id, 'absensi_id': row['absensi_id'],
            'karyawan_id': row['karyawan_id'], 'keputusan': keputusan,
            'diproses_oleh': admin_id, 'success': True
        })
        msg = 'Koreksi absensi disetujui dan diterapkan.' if keputusan == 'disetujui' else 'Koreksi absensi ditolak.'
        return {'success': True, 'msg': msg}
    except Exception as e:
        _append_audit_log('proses_koreksi_absensi', {'koreksi_id': koreksi_id, 'success': False, 'error': str(e)})
        return {'success': False, 'msg': str(e)}


def get_shift_aktif_karyawan(karyawan_id: int) -> dict:
    try:
        conn = get_db_connection()
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
        if periode:
            cur.execute('''
                SELECT b.id, b.karyawan_id, k.nama, k.nip, d.nama AS divisi,
                       b.periode, b.nominal, b.keterangan, b.diupdate
                FROM bonus_bulanan b
                JOIN karyawan k ON k.id = b.karyawan_id
                LEFT JOIN divisi d ON d.id = k.divisi_id
                WHERE b.periode = %s
                ORDER BY k.nama
            ''', (periode[:7] + '-01',))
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
            ON DUPLICATE KEY UPDATE nominal=VALUES(nominal), keterangan=VALUES(keterangan), diupdate=NOW()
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)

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
            VALUES (%s, %s, %s)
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
                ON DUPLICATE KEY UPDATE shift_id = VALUES(shift_id)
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
            placeholders = ','.join(['%s'] * len(karyawan_ids))
            cur.execute(
                f'DELETE FROM grup_shift_anggota WHERE karyawan_id IN ({placeholders})',
                karyawan_ids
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
        cur  = conn.cursor(pymysql.cursors.DictCursor)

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

def get_tren_kehadiran(tgl_awal: str, tgl_akhir: str, divisi: str = None) -> dict:
    """Agregasi tren kehadiran bulanan + skor disiplin + deteksi anomali (rule-based).

    ponytail: heuristik skor & anomali sederhana (bobot konstan); kalibrasi ulang
    kalau data historisnya sudah cukup untuk model statistik.
    """
    rows = get_absensi_range(tgl_awal, tgl_akhir)
    izin = get_izin_sakit_list(tgl_awal=tgl_awal, tgl_akhir=tgl_akhir, status='approved')
    nama_bulan = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']

    def _bulan_kosong(bl):
        return {'bulan': bl, 'hadir': 0, 'tepat': 0, 'terlambat': 0,
                'lupa': 0, 'pulang_awal': 0, 'anomali': 0, 'izin': 0}

    bulan = {}
    for iz in izin:
        bl = str(iz.get('tanggal') or '')[:7]
        if bl:
            bulan.setdefault(bl, _bulan_kosong(bl))['izin'] += 1

    per_k = {}

    def _hitung(bl, r):
        b = bulan.setdefault(bl, _bulan_kosong(bl))
        k = per_k.setdefault(r['nip'], {'nip': r['nip'], 'nama': r['nama'],
                                         'divisi': r['divisi'] or '-', 'hadir': 0,
                                         'tepat': 0, 'terlambat': 0, 'lupa': 0,
                                         'pulang_awal': 0, 'anomali': 0})
        for d in (b, k):
            d['hadir'] += 1
        st = r.get('status') or ''
        if st == 'Tepat Waktu':
            b['tepat'] += 1; k['tepat'] += 1
        elif st.startswith('Terlambat'):
            b['terlambat'] += 1; k['terlambat'] += 1
        elif st == 'Anomali Jadwal':
            b['anomali'] += 1; k['anomali'] += 1
        if r.get('lupa_absen'):
            b['lupa'] += 1; k['lupa'] += 1
        if r.get('pulang_awal'):
            b['pulang_awal'] += 1; k['pulang_awal'] += 1

    for r in rows:
        _hitung(str(r.get('tanggal') or '')[:7], r)

    bulan_list = []
    for bl in sorted(bulan.keys()):
        b = bulan[bl]
        if not b.get('hadir') and not b.get('izin'):
            continue
        try:
            y, m = bl.split('-')
            b['label'] = f"{nama_bulan[int(m) - 1]} {y}"
        except Exception:
            b['label'] = bl
        bulan_list.append(b)
    max_hadir = max([b.get('hadir', 0) for b in bulan_list] or [0])

    peringkat = []
    for k in per_k.values():
        k['skor'] = max(0, 100 - 2 * k['terlambat'] - 5 * k['lupa']
                        - 1 * k['pulang_awal'] - 3 * k['anomali'])
        k['predikat'] = 'Baik' if k['skor'] >= 90 else ('Cukup' if k['skor'] >= 75 else 'Perlu Pembinaan')
        catatan = []
        if k['lupa'] >= 2:
            catatan.append(f"{k['lupa']}x lupa absen pulang")
        if k['terlambat'] >= 2 and k['terlambat'] >= 0.25 * k['hadir']:
            catatan.append(f"Sering terlambat ({k['terlambat']}x)")
        if k['anomali'] >= 2:
            catatan.append(f"{k['anomali']}x anomali jadwal")
        if k['hadir'] <= 2:
            catatan.append(f"Kehadiran rendah ({k['hadir']} hari)")
        k['catatan'] = catatan
        peringkat.append(k)
    if divisi:
        peringkat = [k for k in peringkat if k['divisi'] == divisi]
    peringkat.sort(key=lambda x: (-x['skor'], -x['hadir'], x['nama'] or ''))
    for i, k in enumerate(peringkat, 1):
        k['no'] = i
    anomali = sorted([k for k in peringkat if k['catatan']],
                     key=lambda x: (x['skor'], -len(x['catatan']), x['nama'] or ''))

    return {'bulan': bulan_list, 'peringkat': peringkat,
            'anomali': anomali, 'max_hadir': max_hadir}
