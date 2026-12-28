import os, base64, io, json, re, time, csv, secrets, hashlib, smtplib, threading
from collections import defaultdict, deque
from datetime import date, timedelta, datetime
from functools import wraps
from email.message import EmailMessage
import socket
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from flask import (Flask, render_template, request, redirect,
                   url_for, session, jsonify, flash, send_file, abort)
from werkzeug.security import check_password_hash, generate_password_hash
from dotenv import load_dotenv
import pandas as pd
from slip_gaji import build_slip_gaji_pdf

from face_engine import (
    FaceEngine, init_db, test_connection, seed_admin,
    catat_absensi, get_absensi_hari_ini, get_absensi_range,
    get_karyawan_list, get_user_by_email, get_user_by_id, get_session_version,
    tambah_user, hapus_user, get_users,
    get_shift_list, tambah_shift, hapus_shift, edit_shift,
    get_absensi_karyawan,
    buat_overtime_request, get_overtime_requests, update_overtime_status,
    buat_home_early_request, get_home_early_requests, update_home_early_status,
    get_shift_aktif_karyawan, get_db_connection,
    _append_audit_log,
    edit_karyawan, edit_user,
    get_gaji_list, upsert_gaji, hapus_gaji,
    get_potongan_list, upsert_potongan, hapus_potongan,
    get_lembur_rate_list, upsert_lembur_rate, hapus_lembur_rate,
    get_laporan_gaji,
    get_izin_sakit_list, tambah_izin_sakit, edit_izin_sakit, hapus_izin_sakit,
    update_izin_sakit_status,
    get_saldo_cuti_list, set_saldo_cuti,
    get_tanggal_data_terawal,
    get_divisi_list, tambah_divisi, edit_divisi, hapus_divisi,
    get_bonus_list, upsert_bonus, hapus_bonus,
    get_absensi_by_id, edit_absensi, hapus_absensi,
    ajukan_koreksi_absensi, get_koreksi_absensi, proses_koreksi_absensi,
    get_shift_karyawan_tanggal, assign_shift, hapus_shift_karyawan,
    get_grup_shift_list, get_grup_shift_detail, tambah_grup_shift, hapus_grup_shift,
    set_pola_grup_shift, set_anggota_grup_shift, hapus_anggota_grup_shift,
    get_jadwal_grup_4minggu,
    haversine_m, get_geofence_config,
    assess_face_quality, frame_signature, LIVENESS_MAX_FRAMES,
    get_lokasi_list, get_nearest_lokasi, tambah_lokasi, edit_lokasi, hapus_lokasi,
    get_notifikasi, jumlah_notif_belum_dibaca, tandai_notifikasi_dibaca, kirim_pengingat_absensi,
    get_tren_kehadiran,
)

load_dotenv()

# ponytail: limiter in-memory per-proses; ganti Redis/flask-limiter kalau multi-worker
_RATE_HITS = defaultdict(deque)
_LOGIN_FAILS = defaultdict(deque)
# ponytail: cooldown per-karyawan in-memory per-proses; reset saat restart, pindah DB kalau perlu persisten
_LAST_SCAN = {}
# ponytail: frame terakhir per-IP untuk liveness preview statis; in-memory per-proses, prune kasar saat >1000 IP
_LAST_PREVIEW = {}
LIVENESS_MIN_DIFF = float(os.getenv("LIVENESS_MIN_DIFF", "1.2"))
LIVENESS_ALLOW_UPLOAD = os.getenv("LIVENESS_ALLOW_UPLOAD", "0") == "1"

def _rate_limited(bucket: str, limit: int, window_s: int) -> bool:
    now = time.monotonic()
    q = _RATE_HITS[(bucket, request.remote_addr or "-")]
    while q and now - q[0] > window_s:
        q.popleft()
    if len(q) >= limit:
        return True
    q.append(now)
    return False

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")
if not app.secret_key:
    raise RuntimeError("SECRET_KEY wajib diisi di .env")

engine = FaceEngine()


def csrf_token() -> str:
    tok = session.get("_csrf")
    if not tok:
        tok = secrets.token_urlsafe(32)
        session["_csrf"] = tok
    return tok


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def _csrf_protect():
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        sent = request.headers.get("X-CSRF-Token") or request.form.get("_csrf") or ""
        if not sent or not secrets.compare_digest(str(sent), str(session.get("_csrf", ""))):
            abort(403)


@app.before_request
def _check_session_version():
    if request.endpoint in ("login", "static", "health", "lupa_password", "reset_password"):
        return
    user_id = session.get("user_id")
    if not user_id:
        return
    ver = get_session_version(user_id)
    if ver is None or int(session.get("sv", -1)) != int(ver):
        session.clear()
        if request.path.startswith("/api/"):
            return jsonify({"error": "Sesi berakhir, silakan login ulang."}), 401
        flash("Sesi Anda telah berakhir. Silakan login kembali.", "warning")
        return redirect(url_for("login"))


_REMINDER_STARTED = False


@app.before_request
def _start_reminder_thread():
    global _REMINDER_STARTED
    if _REMINDER_STARTED:
        return
    _REMINDER_STARTED = True

    def _loop():
        while True:
            try:
                kirim_pengingat_absensi()
            except Exception as e:
                print(f"[ERROR] reminder loop: {e}")
            time.sleep(30)

    threading.Thread(target=_loop, daemon=True).start()


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("Akses ditolak. Halaman ini khusus admin.", "danger")
            return redirect(url_for("absensi"))
        return f(*args, **kwargs)
    return decorated


def decode_b64_image(b64_str: str) -> np.ndarray:
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]
    img_bytes = base64.b64decode(b64_str)
    pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def bgr_to_b64(img_bgr: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()

@app.route("/sw.js")
def service_worker():
    resp = send_file(os.path.join(app.static_folder, "sw.js"),
                     mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    resp.headers["Service-Worker-Allowed"] = "/"
    return resp


@app.route("/health")
def health():
    result      = test_connection()
    db_ok       = result["database"]["status"] == "ok"
    model_ok    = result["face_model"]["status"] == "ok"
    status_code = 200 if (db_ok and model_ok) else 503
    return jsonify({
        "status":    "ok" if status_code == 200 else "degraded",
        "timestamp": datetime.now().isoformat(),
        "checks":    result,
    }), status_code

# ── Shared: izin/sakit upload folder & helper ──────────────────────────────────────
IZIN_UPLOAD_FOLDER = Path('data/uploads/izin')
IZIN_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_BUKTI_EXTS = {'.pdf', '.jpg', '.jpeg', '.png'}
MAX_BUKTI_SIZE = 5 * 1024 * 1024  # 5 MB

def _save_bukti_file(izin_id: int, file) -> str:
    """Simpan file bukti ke uploads/izin/<izin_id>/ dan kembalikan nama file."""
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_BUKTI_EXTS:
        raise ValueError(f'Format file tidak didukung: {ext}. Gunakan PDF, JPG, atau PNG.')
    if file.content_length and file.content_length > MAX_BUKTI_SIZE:
        raise ValueError('Ukuran file maksimal 5 MB.')
    folder = IZIN_UPLOAD_FOLDER / str(izin_id)
    folder.mkdir(parents=True, exist_ok=True)
    safe_name = (Path(file.filename).stem[:50] + ext).lower()
    dest = folder / safe_name
    file.save(str(dest))
    return safe_name


@app.route("/admin/shift-harian")
@admin_required
def admin_shift_harian():
    tanggal = request.args.get("tanggal", date.today().isoformat())
    return render_template("admin/admin_shift_harian.html",
        data=get_shift_karyawan_tanggal(tanggal),
        shifts=get_shift_list(),
karyawan=get_karyawan_list(),
        tanggal=tanggal)


@app.route("/admin/shift-harian/simpan", methods=["POST"])
@admin_required
def admin_simpan_shift_harian():
    karyawan_ids = request.form.getlist("karyawan_id")
    shift_id     = request.form.get("shift_id", type=int)
    tanggal      = request.form.get("tanggal", date.today().isoformat())
    if not karyawan_ids or not shift_id:
        flash("Karyawan dan shift wajib dipilih.", "danger")
        return redirect(url_for("admin_shift_harian", tanggal=tanggal))
    results = []
    for kid in karyawan_ids:
        try:
            kid = int(kid)
        except (ValueError, TypeError):
            continue
        r = assign_shift(kid, shift_id, tanggal, tanggal)
        results.append(r["success"])
        _append_audit_log("admin_set_shift_harian", {
            "karyawan_id": kid, "shift_id": shift_id, "tanggal": tanggal,
            "set_by": session.get("user_id"), "success": r["success"]
        })
    ok = all(results)
    flash(f"Shift berhasil disimpan untuk {len(results)} karyawan." if ok else "Sebagian shift gagal disimpan.",
          "success" if ok else "warning")
    return redirect(url_for("admin_shift_harian", tanggal=tanggal))


@app.route("/admin/shift-harian/hapus/<int:sk_id>", methods=["POST"])
@admin_required
def admin_hapus_shift_harian(sk_id):
    tanggal = request.form.get("tanggal", date.today().isoformat())
    r = hapus_shift_karyawan(sk_id)
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("admin_shift_harian", tanggal=tanggal))

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("admin_dashboard") if session.get("role") == "admin" else url_for("absensi"))
    return redirect(url_for("absensi"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("index"))
    if request.method == "POST":
        ip = request.remote_addr or "-"
        fails = _RATE_HITS[("login", ip)]
        now = time.monotonic()
        while fails and now - fails[0] > 300:
            fails.popleft()
        if len(fails) >= 10:
            flash("Terlalu banyak percobaan login. Coba lagi dalam 5 menit.", "danger")
            return render_template("login.html"), 429
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        # ponytail: lockout per-email in-memory per-proses; pindah ke DB kalau multi-worker
        acc_fails = _LOGIN_FAILS[email]
        while acc_fails and now - acc_fails[0] > 600:
            acc_fails.popleft()
        if email and len(acc_fails) >= 5:
            flash("Terlalu banyak percobaan untuk akun ini. Coba lagi dalam 10 menit.", "danger")
            return render_template("login.html"), 429
        user = get_user_by_email(email)
        if user and check_password_hash(user["password"], password):
            fails.clear()
            acc_fails.clear()
            try:
                hostname = socket.gethostname()
                ipv4_address = socket.gethostbyname(hostname)
            except:
                ipv4_address = "Tidak diketahui"
            session["user_id"]  = user["id"]
            session["email"]    = user["email"]
            session["username"] = user.get("username")
            session["role"]     = user["role"]
            session["nip"]      = user.get("nip")
            session["is_login"] = True
            session["sv"]       = user.get("session_version") or 0
            session['address'] = ipv4_address
            flash(f"Selamat datang, {user.get('username') or user['email']}!", "success")
            conn = get_db_connection()
            cur = conn.cursor()

            cur.execute("""
                UPDATE `user`
                SET
                    is_login = %s,
                    address = %s
                WHERE id = %s
            """, (True, ipv4_address, user["id"]))
        
            conn.commit()
            cur.close()
            conn.close()
            _append_audit_log("user_login", {
                "user_id": user["id"],
                "email": user["email"],
                "role": user["role"],
                "ip_address": ipv4_address,
                "success": True
            })
            if user["role"] == "admin":
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("absensi"))
        fails.append(time.monotonic())
        acc_fails.append(now)
        flash("Email atau password salah.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():

    user_id = session.get("user_id")

    if user_id:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute(""" 
                UPDATE `user` 
                SET 
                    is_login = %s,
                    address = %s
                WHERE id = %s
        """, (False, "None", user_id))

        conn.commit()
        cur.close()
        conn.close()
    _append_audit_log("user_logout", {
        "user_id": user_id,
        "ip_address": session.get('address'),
        "success": True
    })
    session.clear()
    return redirect(url_for("login"))


@app.route("/logout-semua", methods=["POST"])
@login_required
def logout_semua():
    user_id = session["user_id"]
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        UPDATE `user` SET session_version = session_version + 1,
            is_login = %s, address = %s
        WHERE id = %s
    """, (False, "None", user_id))
    conn.commit()
    cur.close()
    conn.close()
    _append_audit_log("user_logout_all", {"user_id": user_id, "success": True})
    session.clear()
    flash("Semua sesi berhasil dikeluarkan. Silakan login kembali.", "success")
    return redirect(url_for("login"))


RESET_TOKEN_TTL_MIN = 60


def _send_reset_email(to_email: str, reset_url: str) -> bool:
    host = os.getenv("SMTP_HOST")
    if not host:
        return False
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "")
    password = os.getenv("SMTP_PASS", "")
    sender = os.getenv("SMTP_FROM") or user or "no-reply@localhost"
    msg = EmailMessage()
    msg["Subject"] = "Reset Password - Absensi Face ID"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(
        "Klik tautan berikut untuk mereset password Anda "
        f"(berlaku {RESET_TOKEN_TTL_MIN} menit):\n\n{reset_url}\n\n"
        "Abaikan email ini jika Anda tidak meminta reset password."
    )
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=10) as s:
                if user:
                    s.login(user, password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=10) as s:
                if os.getenv("SMTP_TLS", "1") != "0":
                    s.starttls()
                if user:
                    s.login(user, password)
                s.send_message(msg)
        return True
    except Exception as e:
        print(f"[ERROR] kirim email reset: {e}")
        return False


@app.route("/lupa-password", methods=["GET", "POST"])
def lupa_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = get_user_by_email(email) if email else None
        if user:
            raw = secrets.token_urlsafe(32)
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("UPDATE password_reset SET used_at = NOW() WHERE user_id = %s AND used_at IS NULL",
                        (user["id"],))
            cur.execute(
                "INSERT INTO password_reset (user_id, token_hash, expires_at) VALUES (%s, %s, %s)",
                (user["id"], hashlib.sha256(raw.encode()).hexdigest(),
                 datetime.now() + timedelta(minutes=RESET_TOKEN_TTL_MIN)),
            )
            conn.commit()
            cur.close()
            conn.close()
            reset_url = url_for("reset_password", token=raw, _external=True)
            sent = _send_reset_email(user["email"], reset_url)
            _append_audit_log("password_reset_request", {
                "user_id": user["id"], "email": user["email"],
                "email_sent": sent, "reset_url": reset_url,
            })
        flash("Jika email terdaftar, tautan reset password telah dibuat. Periksa email Anda atau hubungi admin.", "info")
        return redirect(url_for("login"))
    return render_template("lupa_password.html")


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    th = hashlib.sha256((token or "").encode()).hexdigest()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, user_id, expires_at, used_at FROM password_reset "
        "WHERE token_hash = %s ORDER BY id DESC LIMIT 1", (th,)
    )
    row = cur.fetchone()
    valid = bool(row and row[3] is None and row[2] and row[2] >= datetime.now())
    if not valid:
        cur.close()
        conn.close()
        flash("Tautan reset tidak valid atau sudah kedaluwarsa.", "danger")
        return redirect(url_for("lupa_password"))
    if request.method == "POST":
        new = request.form.get("new_password", "")
        confirm = request.form.get("confirm_password", "")
        if len(new) < 6:
            flash("Password baru minimal 6 karakter.", "danger")
        elif new != confirm:
            flash("Konfirmasi password baru tidak cocok.", "danger")
        else:
            cur.execute(
                "UPDATE `user` SET password = %s, session_version = session_version + 1 WHERE id = %s",
                (generate_password_hash(new), row[1]),
            )
            cur.execute("UPDATE password_reset SET used_at = NOW() WHERE user_id = %s AND used_at IS NULL",
                        (row[1],))
            conn.commit()
            cur.close()
            conn.close()
            _append_audit_log("password_reset_done", {"user_id": row[1], "success": True})
            flash("Password berhasil direset. Silakan login dengan password baru.", "success")
            return redirect(url_for("login"))
    cur.close()
    conn.close()
    return render_template("reset_password.html", token=token)


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    user = get_user_by_id(session["user_id"])
    if not user:
        session.clear()
        return redirect(url_for("login"))
    if request.method == "POST":
        old = request.form.get("old_password", "")
        new = request.form.get("new_password", "")
        confirm = request.form.get("confirm_password", "")
        if not check_password_hash(user["password"], old):
            flash("Password lama salah.", "danger")
        elif len(new) < 6:
            flash("Password baru minimal 6 karakter.", "danger")
        elif new != confirm:
            flash("Konfirmasi password baru tidak cocok.", "danger")
        else:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("UPDATE `user` SET password = %s WHERE id = %s",
                        (generate_password_hash(new), user["id"]))
            conn.commit()
            cur.close()
            conn.close()
            _append_audit_log("user_ganti_password", {"user_id": user["id"], "success": True})
            flash("Password berhasil diganti.", "success")
            return redirect(url_for("profile"))
    return render_template("profile.html", user=user)

@app.route("/absensi")
def absensi():
    shift_harian = [s for s in get_shift_karyawan_tanggal() if s.get("shift_id")]
    return render_template("absensi.html",
        absensi=get_absensi_hari_ini(),
        shifts=get_shift_list(),
        shift_harian=shift_harian)

@app.route("/api/absen", methods=["POST"])
def api_absen():
    data = request.get_json(force=True)
    if not data or "image" not in data:
        return jsonify({"error": "Field image wajib ada"}), 400

    tipe = data.get("tipe", "masuk")
    if tipe not in ("masuk", "pulang", "__preview__"):
        return jsonify({"error": "Tipe harus masuk atau pulang"}), 400

    bucket, limit = ("absen_prev", 120) if tipe == "__preview__" else ("absen_submit", 20)
    if _rate_limited(bucket, limit, 60):
        return jsonify({"error": "Terlalu banyak permintaan. Coba lagi sebentar."}), 429

    location = data.get("location") or None
    shift_id  = data.get("shift_id") or None
    if shift_id:
        try: shift_id = int(shift_id)
        except: shift_id = None

    try:
        img_bgr = decode_b64_image(data["image"])
    except Exception as e:
        return jsonify({"error": f"Gagal decode gambar: {e}"}), 400

    quality = assess_face_quality(img_bgr)

    upload_bypass = bool(data.get("upload"))
    if tipe == "__preview__" or upload_bypass:
        sig       = frame_signature(img_bgr)
        client_ip = request.remote_addr or "-"
        prev_sig  = _LAST_PREVIEW.get(client_ip)
        if upload_bypass or prev_sig is None or prev_sig.shape != sig.shape:
            liveness = {"ok": True, "method": "upload" if upload_bypass else "preview", "diff": None}
        else:
            diff = float(np.abs(sig - prev_sig).mean())
            liveness = {"ok": diff >= LIVENESS_MIN_DIFF, "method": "preview", "diff": round(diff, 2),
                        "reason": "Wajah terlihat statis. Gerakkan wajah lalu scan ulang."}
        if upload_bypass and not LIVENESS_ALLOW_UPLOAD:
            liveness = {"ok": False, "method": "upload",
                        "reason": "Foto upload tidak dapat diverifikasi liveness. Gunakan kamera langsung."}
        if len(_LAST_PREVIEW) > 1000:
            _LAST_PREVIEW.clear()
        _LAST_PREVIEW[client_ip] = sig
    else:
        raw_frames = data.get("frames")
        frames_bgr = []
        if isinstance(raw_frames, list):
            for f in raw_frames[:LIVENESS_MAX_FRAMES]:
                try:
                    frames_bgr.append(decode_b64_image(f))
                except Exception:
                    continue
        if len(frames_bgr) < 2:
            liveness = {"ok": False, "method": "blink", "frames": len(frames_bgr), "face_frames": 0,
                        "reason": "Verifikasi liveness memerlukan kamera langsung. Tekan Scan Ulang lalu kedipkan mata saat diminta."}
        else:
            liveness = engine.blink_liveness(frames_bgr)

    result       = engine.recognize(img_bgr)
    out_bgr      = engine.draw_result(img_bgr, result)
    face_b64     = bgr_to_b64(out_bgr)
    absen_result = {"success": False, "msg": "Wajah tidak dikenali"}

    geo_msg = None
    if result["recognized"] and tipe != "__preview__" and quality["ok"] and liveness["ok"]:
        coords = data.get("coords") or {}
        try:
            lat, lon = float(coords["lat"]), float(coords["lon"])
        except (KeyError, TypeError, ValueError):
            lat = lon = None
        lokasi_aktif = get_lokasi_list(only_active=True)
        if lokasi_aktif:
            if lat is None or lon is None:
                geo_msg = "Koordinat GPS tidak tersedia — aktifkan izin lokasi lalu scan ulang"
            else:
                nearest = get_nearest_lokasi(lat, lon, lokasi_aktif)
                if nearest and nearest["distance_m"] > nearest["radius_m"]:
                    geo_msg = (f"Di luar area {nearest['nama']} "
                               f"({nearest['distance_m']:.0f} m, maks {nearest['radius_m']:.0f} m)")
                    _append_audit_log("absen_ditolak_geofence", {
                        "nip": result["nip"], "nama": result["nama"], "tipe": tipe,
                        "distance_m": round(nearest["distance_m"]), "radius_m": nearest["radius_m"],
                        "lokasi": nearest["nama"], "location": location,
                    })
        else:
            geo = get_geofence_config()
            if geo:
                if lat is None or lon is None:
                    geo_msg = "Koordinat GPS tidak tersedia — aktifkan izin lokasi lalu scan ulang"
                else:
                    dist = haversine_m(lat, lon, geo[0], geo[1])
                    if dist > geo[2]:
                        geo_msg = f"Di luar area kantor ({dist:.0f} m, maks {geo[2]:.0f} m)"
                        _append_audit_log("absen_ditolak_geofence", {
                            "nip": result["nip"], "nama": result["nama"], "tipe": tipe,
                            "distance_m": round(dist), "radius_m": geo[2], "location": location,
                        })

    if result["recognized"] and tipe != "__preview__":
        if not quality["ok"]:
            absen_result = {"success": False,
                            "msg": "Kualitas foto kurang: " + "; ".join(quality["issues"])}
        elif not liveness["ok"]:
            absen_result = {"success": False,
                            "msg": liveness.get("reason") or "Wajah terlihat statis (kemungkinan foto). Gerakkan wajah lalu scan ulang."}
        elif geo_msg:
            absen_result = {"success": False, "msg": geo_msg}
        else:
            key = str(result["nip"] or result["nama"])
            now_m = time.monotonic()
            cooldown = float(os.getenv("ABSEN_COOLDOWN_S", "180"))
            last = _LAST_SCAN.get(key)
            if last is not None and now_m - last < cooldown:
                sisa = int(cooldown - (now_m - last)) + 1
                absen_result = {
                    "success": False,
                    "msg": f"Sudah absen baru-baru ini. Tunggu {sisa} detik sebelum scan lagi.",
                }
            else:
                absen_result = catat_absensi(
                    result["nip"], result["nama"], tipe,
                    result["confidence"], location, shift_id
                )
                if absen_result.get("success"):
                    _LAST_SCAN[key] = now_m
    elif result["recognized"]:
        absen_result = {"success": True, "msg": "Wajah dikenali"}

    return jsonify({
        "recognized":   result["recognized"],
        "nama":         result.get("nama"),
        "nip":          result.get("nip"),
        "confidence":   result.get("confidence", 0),
        "absen_result": absen_result,
        "face_image":   face_b64,
        "location":     location,
        "quality":      quality,
        "liveness":     liveness,
    })

@app.route("/api/absensi-hari-ini")
def api_absensi_hari_ini():
    return jsonify(get_absensi_hari_ini())


@app.route("/api/notifikasi")
@login_required
def api_notifikasi():
    uid = session["user_id"]
    return jsonify({
        "unread": jumlah_notif_belum_dibaca(uid),
        "items": get_notifikasi(uid, 20),
    })


@app.route("/api/notifikasi/baca", methods=["POST"])
@login_required
def api_notifikasi_baca():
    uid = session["user_id"]
    payload = request.get_json(silent=True) or {}
    notif_id = payload.get("id") or request.form.get("id")
    try:
        notif_id = int(notif_id) if notif_id else None
    except (TypeError, ValueError):
        notif_id = None
    n = tandai_notifikasi_dibaca(uid, notif_id)
    return jsonify({"ok": True, "updated": n})


def _current_karyawan_id():
    """Resolve karyawan_id dari session nip (NIP string atau id integer)."""
    nip = session.get("nip")
    if not nip:
        return None
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute("SELECT id FROM karyawan WHERE nip = %s LIMIT 1", (nip,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if row:
            return row[0]
        try:
            return int(nip)
        except (TypeError, ValueError):
            return None
    except Exception:
        return None


@app.route("/riwayat")
@login_required
def riwayat_absensi():
    karyawan_id = _current_karyawan_id()
    riwayat = get_absensi_karyawan(karyawan_id) if karyawan_id else []
    return render_template("riwayat.html", riwayat=riwayat, karyawan_id=karyawan_id)


@app.route("/koreksi-absensi/ajukan", methods=["POST"])
@login_required
def ajukan_koreksi_absensi_route():
    karyawan_id = _current_karyawan_id()
    if not karyawan_id:
        flash("Akun belum terhubung ke data karyawan.", "danger")
        return redirect(url_for("riwayat_absensi"))
    absensi_id = request.form.get("absensi_id", type=int)
    if not absensi_id:
        flash("Data absensi tidak valid.", "danger")
        return redirect(url_for("riwayat_absensi"))
    r = ajukan_koreksi_absensi(
        absensi_id, karyawan_id,
        request.form.get("check_in_baru", ""),
        request.form.get("check_out_baru", ""),
        request.form.get("alasan", ""),
        session.get("user_id"),
    )
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("riwayat_absensi"))


@app.route("/registered_faces/<int:karyawan_id>/<filename>")
@login_required
def serve_face_photo(karyawan_id, filename):
    """Serve foto referensi wajah karyawan: /registered_faces/{id}/{file}"""
    from pathlib import Path
    safe = Path(filename).name  # cegah path traversal
    path = Path("data/registered_faces") / str(karyawan_id) / safe
    if not path.exists() or not path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/karyawan/<int:karyawan_id>/photos")
@login_required
def api_karyawan_photos(karyawan_id):
    """Return list URL foto untuk karyawan tertentu."""
    from pathlib import Path
    folder = Path("data/registered_faces") / str(karyawan_id)
    if not folder.exists():
        return jsonify([])
    urls = [
        url_for("serve_face_photo", karyawan_id=karyawan_id, filename=f.name)
        for f in sorted(folder.iterdir())
        if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    return jsonify(urls)


@app.route("/admin")
@admin_required
def admin_dashboard():
    absensi_hari_ini = get_absensi_hari_ini()
    karyawan         = get_karyawan_list()
    n_masuk  = sum(1 for a in absensi_hari_ini if a["tipe"] == "masuk")
    n_pulang = sum(1 for a in absensi_hari_ini if a["tipe"] == "pulang")
    _tgl_ini = date.today().isoformat()
    _rows_ini = get_absensi_range(_tgl_ini, _tgl_ini)
    n_lambat_hari = sum(1 for r in _rows_ini if r["status"] not in ("-", "Tepat Waktu", "Anomali Jadwal"))
    n_izin_hari = len(get_izin_sakit_list(tgl_awal=_tgl_ini, tgl_akhir=_tgl_ini, status='approved'))

    # Rentang tanggal grafik (default 7 hari terakhir, maksimal 31 hari)
    import json as _json
    def _parse_tgl(v):
        try:
            return datetime.strptime(v or "", "%Y-%m-%d").date()
        except ValueError:
            return None
    hari_ini = date.today()
    sampai_d = _parse_tgl(request.args.get("sampai")) or hari_ini
    dari_d   = _parse_tgl(request.args.get("dari")) or (sampai_d - timedelta(days=6))
    if dari_d > sampai_d:
        dari_d, sampai_d = sampai_d, dari_d
    if (sampai_d - dari_d).days > 30:
        dari_d = sampai_d - timedelta(days=30)
    labels_7 = []
    data_masuk_7 = []
    data_izin_7  = []
    _d = dari_d
    while _d <= sampai_d:
        rows = get_absensi_range(_d.isoformat(), _d.isoformat())
        labels_7.append(_d.strftime('%d/%m'))
        data_masuk_7.append(len(rows))
        izin = get_izin_sakit_list(tgl_awal=_d.isoformat(), tgl_akhir=_d.isoformat(), status='approved')
        data_izin_7.append(len(izin))
        _d += timedelta(days=1)

    # Rekap per divisi hari ini
    divisi_count = {}
    seen_nips = set()
    for a in absensi_hari_ini:
        if a['tipe'] == 'masuk' and a['nip'] not in seen_nips:
            seen_nips.add(a['nip'])
            div = next((k['divisi'] for k in karyawan if k['nip'] == a['nip']), '-')
            divisi_count[div] = divisi_count.get(div, 0) + 1

    # Pending requests
    ot_pending = sum(1 for r in get_overtime_requests() if r['status'] == 'pending')
    he_pending = sum(1 for r in get_home_early_requests() if r['status'] == 'pending')
    iz_pending = sum(1 for r in get_izin_sakit_list() if r['status'] == 'pending')

    return render_template("admin/admin_dashboard.html",
        absensi=absensi_hari_ini, karyawan=karyawan,
        n_masuk=n_masuk, n_pulang=n_pulang, total_karyawan=len(karyawan),
        ot_pending=ot_pending, he_pending=he_pending, iz_pending=iz_pending,
        chart_labels=_json.dumps(labels_7),
        chart_masuk=_json.dumps(data_masuk_7),
        chart_izin=_json.dumps(data_izin_7),
        chart_divisi_labels=_json.dumps(list(divisi_count.keys())),
        chart_divisi_data=_json.dumps(list(divisi_count.values())),
        chart_dari=dari_d.isoformat(), chart_sampai=sampai_d.isoformat(),
        chart_total_masuk=sum(data_masuk_7), chart_total_izin=sum(data_izin_7),
        n_lambat_hari=n_lambat_hari, n_izin_hari=n_izin_hari,
        diperbarui=datetime.now().strftime("%H:%M:%S"),
    )


@app.route("/api/admin/dashboard-summary")
@admin_required
def api_admin_dashboard_summary():
    absensi = get_absensi_hari_ini()
    tgl = date.today().isoformat()
    rows = get_absensi_range(tgl, tgl)
    return jsonify({
        "hadir": sum(1 for a in absensi if a["tipe"] == "masuk"),
        "terlambat": sum(1 for r in rows if r["status"] not in ("-", "Tepat Waktu", "Anomali Jadwal")),
        "pulang": sum(1 for a in absensi if a["tipe"] == "pulang"),
        "izin": len(get_izin_sakit_list(tgl_awal=tgl, tgl_akhir=tgl, status='approved')),
        "total": len(get_karyawan_list()),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })


@app.route("/admin/karyawan")
@admin_required
def admin_karyawan():
    q = request.args.get("q", "").strip()
    per_page = 10
    page = max(request.args.get("page", 1, type=int) or 1, 1)
    semua = get_karyawan_list()
    if q:
        ql = q.lower()
        hasil = [k for k in semua
                 if ql in (k["nama"] or "").lower()
                 or ql in (k["nip"] or "").lower()
                 or ql in (k["divisi"] or "").lower()]
    else:
        hasil = semua
    total = len(hasil)
    total_pages = max((total + per_page - 1) // per_page, 1)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    return render_template("admin/admin_karyawan.html",
        karyawan=hasil[start:start + per_page], divisi=get_divisi_list(),
        q=q, page=page, total_pages=total_pages, total=total,
        total_semua=len(semua), offset=start)

@app.route("/admin/karyawan/daftar", methods=["GET", "POST"])
@admin_required
def admin_daftar_karyawan():
    if request.method == "POST":
        nama     = request.form.get("nama", "").strip()
        nip      = request.form.get("nip", "").strip()
        divisi_id = request.form.get("divisi_id", type=int)
        photos   = request.files.getlist("photos")
        if not nama or not photos:
            flash("Nama dan foto wajib diisi.", "danger")
            return redirect(request.url)
        try:
            images = [np.array(Image.open(f).convert("RGB")) for f in photos[:5]]
        except Exception as e:
            flash(f"Gagal membaca foto: {e}", "danger")
            return redirect(request.url)
        result = engine.register(nip, nama, divisi_id, images,
                                   base_url=request.host_url.rstrip("/"))
        _append_audit_log("admin_add_karyawan", {
            "nip": nip, "nama": nama, "divisi_id": divisi_id,
            "success": result["success"], "message": result["msg"]
        })
        flash(result["msg"], "success" if result["success"] else "danger")
        return redirect(url_for("admin_karyawan"))
    return render_template("admin/admin_daftar.html", divisi=get_divisi_list())


@app.route("/admin/karyawan/<int:karyawan_id>/daftar-ulang", methods=["GET", "POST"])
@admin_required
def admin_daftar_ulang_karyawan(karyawan_id):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, nama, nip, divisi_id FROM karyawan WHERE id = %s", (karyawan_id,))
    row = cur.fetchone()
    cur.close(); conn.close()
    if not row:
        flash("Karyawan tidak ditemukan.", "danger")
        return redirect(url_for("admin_karyawan"))
    karyawan = {"id": row[0], "nama": row[1], "nip": row[2] or "", "divisi_id": row[3]}

    if request.method == "POST":
        nama = request.form.get("nama", "").strip() or karyawan["nama"]
        nip = request.form.get("nip", "").strip()
        divisi_id = request.form.get("divisi_id", type=int)
        photos = request.files.getlist("photos")
        if not nama or not photos:
            flash("Nama dan foto wajib diisi.", "danger")
            return redirect(request.url)
        try:
            images = [np.array(Image.open(f).convert("RGB")) for f in photos[:5]]
        except Exception as e:
            flash(f"Gagal membaca foto: {e}", "danger")
            return redirect(request.url)
        result = engine.register(nip, nama, divisi_id, images,
                                   base_url=request.host_url.rstrip("/"),
                                   karyawan_id=karyawan_id)
        _append_audit_log("admin_reenroll_wajah", {
            "karyawan_id": karyawan_id, "nip": nip, "nama": nama,
            "success": result["success"], "message": result["msg"],
            "by": session.get("user_id")
        })
        flash(result["msg"], "success" if result["success"] else "danger")
        return redirect(url_for("admin_karyawan"))
    return render_template("admin/admin_daftar.html", divisi=get_divisi_list(), reenroll=karyawan)


def _parse_karyawan_csv(text):
    """Validasi CSV karyawan tanpa menulis DB. Return (rows, error)."""
    reader = csv.DictReader(io.StringIO(text))
    headers = {(h or "").strip().lower(): h for h in (reader.fieldnames or [])}
    if not {"nama", "nip", "divisi"} <= set(headers):
        return None, "Header CSV harus: nama, nip, divisi."
    divisi_map = {(d["nama"] or "").strip().lower(): d["id"] for d in get_divisi_list()}
    conn = get_db_connection()
    cur = conn.cursor()
    rows = []
    try:
        for line_no, row in enumerate(reader, start=2):
            nama = (row.get(headers["nama"]) or "").strip()
            nip = (row.get(headers["nip"]) or "").strip()
            div = (row.get(headers["divisi"]) or "").strip()
            if not nama and not nip and not div:
                continue
            status, msg, div_id = "ok", "Siap ditambah", None
            if not nama:
                status, msg = "error", "nama kosong"
            elif nip:
                cur.execute("SELECT id FROM karyawan WHERE nip = %s LIMIT 1", (nip,))
                if cur.fetchone():
                    status, msg = "skip", "NIP sudah ada"
            if status == "ok" and div:
                div_id = divisi_map.get(div.lower())
                if not div_id:
                    status, msg = "error", f"divisi '{div}' tidak ditemukan"
            rows.append({"line_no": line_no, "nama": nama, "nip": nip, "divisi": div,
                         "divisi_id": div_id, "status": status, "msg": msg})
    finally:
        cur.close(); conn.close()
    return rows, None


@app.route("/admin/karyawan/import", methods=["POST"])
@admin_required
def admin_import_karyawan():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Pilih file CSV terlebih dahulu.", "danger")
        return redirect(url_for("admin_karyawan"))
    try:
        text = f.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        flash("File harus berformat CSV UTF-8.", "danger")
        return redirect(url_for("admin_karyawan"))
    rows, err = _parse_karyawan_csv(text)
    if err:
        flash(err, "danger")
        return redirect(url_for("admin_karyawan"))
    return render_template("admin/admin_import_preview.html", rows=rows, csv_text=text)


@app.route("/admin/karyawan/import/confirm", methods=["POST"])
@admin_required
def admin_import_karyawan_confirm():
    text = request.form.get("csv_text", "")
    rows, err = _parse_karyawan_csv(text)
    if err:
        flash(err, "danger")
        return redirect(url_for("admin_karyawan"))
    conn = get_db_connection()
    cur = conn.cursor()
    inserted = skipped = 0
    errors = []
    for r in rows:
        if r["status"] == "skip":
            skipped += 1
            continue
        if r["status"] == "error":
            errors.append(f"Baris {r['line_no']}: {r['msg']}")
            continue
        if r["nip"]:
            cur.execute("SELECT id FROM karyawan WHERE nip = %s LIMIT 1", (r["nip"],))
            if cur.fetchone():
                skipped += 1
                continue
        cur.execute(
            "INSERT INTO karyawan (nama, nip, divisi_id, foto_urls) VALUES (%s, %s, %s, %s)",
            (r["nama"], r["nip"] or None, r["divisi_id"], "[]")
        )
        inserted += 1
    conn.commit()
    cur.close(); conn.close()
    _append_audit_log("admin_import_karyawan", {
        "inserted": inserted, "skipped": skipped, "errors": len(errors),
        "by": session.get("user_id")
    })
    msg = f"Import selesai: {inserted} ditambah, {skipped} dilewati (NIP sudah ada), {len(errors)} error."
    if errors:
        msg += " " + "; ".join(errors[:5])
    flash(msg, "success" if not errors else "warning")
    return redirect(url_for("admin_karyawan"))


@app.route("/admin/karyawan/edit/<int:karyawan_id>", methods=["POST"])
@admin_required
def admin_edit_karyawan(karyawan_id):
    nama      = request.form.get("nama", "").strip()
    nip       = request.form.get("nip", "").strip()
    divisi_id = request.form.get("divisi_id", type=int)
    if not nama:
        flash("Nama wajib diisi.", "danger")
        return redirect(url_for("admin_karyawan"))
    r = edit_karyawan(karyawan_id, nama, nip, divisi_id)
    _append_audit_log("admin_edit_karyawan", {
        "karyawan_id": karyawan_id, "nama": nama, "nip": nip, "divisi_id": divisi_id,
        "success": r["success"], "message": r["msg"]
    })
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("admin_karyawan"))


@app.route("/admin/karyawan/hapus/<int:karyawan_id>", methods=["POST"])
@admin_required
def admin_hapus_karyawan(karyawan_id):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT k.id, k.nip, k.nama, d.nama FROM karyawan k LEFT JOIN divisi d ON k.divisi_id = d.id WHERE k.id = %s", (karyawan_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()

    if not row:
        flash("Karyawan tidak ditemukan.", "danger")
        return redirect(url_for("admin_karyawan"))

    _, nip, nama, divisi = row
    ok = engine.delete_karyawan(str(karyawan_id))
    _append_audit_log("admin_delete_karyawan", {
        "karyawan_id": karyawan_id,
        "nip": nip,
        "nama": nama,
        "divisi": divisi,
        "deleted_by": session.get("user_id"),
        "success": ok,
    })
    flash("Karyawan berhasil dihapus." if ok else "Gagal menghapus.", "success" if ok else "danger")
    return redirect(url_for("admin_karyawan"))

@app.route("/admin/laporan")
@admin_required
def admin_laporan():
    tgl_awal  = request.args.get("dari",   (date.today() - timedelta(days=7)).isoformat())
    tgl_akhir = request.args.get("sampai", date.today().isoformat())
    nama_filter  = request.args.get("nama", "").strip().lower()
    status_filter = request.args.get("status", "").strip()
    data = get_absensi_range(tgl_awal, tgl_akhir)
    if nama_filter:
        data = [d for d in data if nama_filter in d["nama"].lower()]

    # Filter status (chip) — tiap chip independen, bukan kategorisasi tunggal
    if status_filter == "tepat":
        data = [d for d in data if d["status"] == "Tepat Waktu"]
    elif status_filter == "terlambat":
        data = [d for d in data if d["status"] not in ("-", "Tepat Waktu", "Anomali Jadwal")]
    elif status_filter == "anomali":
        data = [d for d in data if d["status"] == "Anomali Jadwal"]
    elif status_filter == "pulang_awal":
        data = [d for d in data if d.get("pulang_awal")]
    elif status_filter == "lupa":
        data = [d for d in data if d.get("lupa_absen")]

    # Ringkasan status (dihitung server-side supaya konsisten dgn filter)
    n_tepat   = sum(1 for d in data if d["status"] == "Tepat Waktu")
    n_lambat  = sum(1 for d in data if d["status"] not in ("-", "Tepat Waktu", "Anomali Jadwal"))
    n_anomali = sum(1 for d in data if d["status"] == "Anomali Jadwal")
    n_pulang  = sum(1 for d in data if d.get("pulang_awal"))
    n_lupa    = sum(1 for d in data if d.get("lupa_absen"))

    # Rekap keterlambatan per karyawan (dari data terfilter)
    rekap_lambat_map = {}
    for d in data:
        if d["status"] not in ("-", "Tepat Waktu", "Anomali Jadwal"):
            key = (d["nip"], d["nama"], d["divisi"])
            item = rekap_lambat_map.setdefault(key, {"jumlah": 0, "menit": 0})
            item["jumlah"] += 1
            m = re.search(r"(\d+)\s*mnt", d["status"] or "")
            if m:
                item["menit"] += int(m.group(1))
    rekap_lambat = [
        {"nip": k[0], "nama": k[1], "divisi": k[2], "jumlah": v["jumlah"], "menit": v["menit"]}
        for k, v in sorted(rekap_lambat_map.items(), key=lambda x: (-x[1]["menit"], x[0][1]))
    ]

    per_page = 50
    page = max(request.args.get("page", 1, type=int) or 1, 1)
    total = len(data)
    total_pages = max((total + per_page - 1) // per_page, 1)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    data_page = data[start:start + per_page]

    return render_template("admin/admin_laporan.html",
        data=data_page, tgl_awal=tgl_awal, tgl_akhir=tgl_akhir,
        nama_filter=request.args.get("nama", ""),
        status_filter=status_filter,
        karyawan=get_karyawan_list(),
        shifts=get_shift_list(),
        n_tepat=n_tepat, n_lambat=n_lambat, n_anomali=n_anomali,
        n_pulang=n_pulang, n_lupa=n_lupa, total=total, rekap_lambat=rekap_lambat,
        page=page, total_pages=total_pages, offset=start)

@app.route('/admin/laporan-gaji/pdf/<int:karyawan_id>')
@admin_required
def admin_slip_gaji_pdf(karyawan_id):
    tgl_awal  = request.args.get('dari',   _default_rentang_gaji())
    tgl_akhir = request.args.get('sampai', date.today().isoformat())
    data = get_laporan_gaji(tgl_awal, tgl_akhir)
    row  = next((d for d in data if d['karyawan_id'] == karyawan_id), None)
    if not row:
        flash('Data gaji karyawan tidak ditemukan pada rentang tanggal ini.', 'danger')
        return redirect(url_for('admin_laporan_gaji', dari=tgl_awal, sampai=tgl_akhir))
 
    try:
        pdf_buf = build_slip_gaji_pdf(row, tgl_awal, tgl_akhir, no=row['no'])
    except Exception as e:
        flash(f'Gagal membuat PDF: {e}', 'danger')
        return redirect(url_for('admin_laporan_gaji', dari=tgl_awal, sampai=tgl_akhir))
 
    filename = f"slip_gaji_{row['nama'].replace(' ', '_')}_{tgl_awal}_{tgl_akhir}.pdf"
    _append_audit_log("admin_download_slip_gaji", {
        "karyawan_id": karyawan_id, "nama": row['nama'],
        "periode": f"{tgl_awal} - {tgl_akhir}",
        "requested_by": session.get("user_id"), "success": True
    })
    return send_file(pdf_buf, as_attachment=True,
                     download_name=filename, mimetype='application/pdf')
 

@app.route("/admin/logs")
@admin_required
def admin_logs():
    from pathlib import Path
    log_path = Path("data/logs") / "system.log"
    entries = []
    if log_path.exists():
        try:
            with open(log_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        entries.append(data)
                    except Exception:
                        continue
        except Exception:
            entries = []
    entries = list(reversed(entries[-100:]))
    return render_template("admin/admin_logs.html", entries=entries)

@app.route("/admin/laporan/export")
@admin_required
def admin_export():
    tgl_awal  = request.args.get("dari",   (date.today() - timedelta(days=7)).isoformat())
    tgl_akhir = request.args.get("sampai", date.today().isoformat())

    def _hitung_durasi(ci, co):
        """Hitung durasi kerja dari string HH:MM. Return '7j 30m' atau '-'."""
        if not ci or not co or ci == "-" or co == "-":
            return "-"
        try:
            from datetime import datetime as dt
            fmt = "%H:%M"
            t_in  = dt.strptime(ci, fmt)
            t_out = dt.strptime(co, fmt)
            if t_out < t_in:
                t_out += timedelta(days=1)
            total_menit = int((t_out - t_in).total_seconds() / 60)
            jam, menit  = divmod(total_menit, 60)
            return f"{jam}j {menit}m"
        except Exception:
            return "-"

    rows = get_absensi_range(tgl_awal, tgl_akhir)

    df = pd.DataFrame([
        {
            "No":               i + 1,
            "Tanggal":          r["tanggal"],
            "NIP":              r["nip"],
            "Nama":             r["nama"],
            "Divisi":           r["divisi"],
            "Shift":            r["nama_shift"],
            "Jam Shift": f'{r.get("jam_shift_masuk", "-")} - {r.get("jam_shift_pulang", "-")}',
            "Check In":         r["check_in"],
            "Check Out":        r["check_out"],
            "Time":             r.get("durasi_fmt", "-"),
            "Total Kerja":      _hitung_durasi(r["check_in"], r["check_out"]),
            "Status":           r["status"],
            "Pulang Awal":      r.get("pulang_awal_fmt", "-"),
            "Lokasi":           r["location"],
        }
        for i, r in enumerate(rows)
    ])

    rekap = {}
    for r in rows:
        key = (r["nip"], r["nama"], r["divisi"])
        if key not in rekap:
            rekap[key] = {"total_hadir": 0, "total_checkin": 0,
                          "total_checkout": 0, "terlambat": 0,
                          "tepat_waktu": 0, "total_menit": 0}
        rekap[key]["total_hadir"]    += 1
        rekap[key]["total_checkin"]  += 1 if r["check_in"]  != "-" else 0
        rekap[key]["total_checkout"] += 1 if r["check_out"] != "-" else 0
        if r["status"] == "Tepat Waktu":
            rekap[key]["tepat_waktu"] += 1
        elif r["status"] != "-":
            rekap[key]["terlambat"] += 1
        # Akumulasi total menit kerja
        if r["check_in"] != "-" and r["check_out"] != "-":
            try:
                from datetime import datetime as dt
                t_in  = dt.strptime(r["check_in"],  "%H:%M")
                t_out = dt.strptime(r["check_out"], "%H:%M")
                if t_out < t_in:
                    t_out += timedelta(days=1)
                rekap[key]["total_menit"] += int((t_out - t_in).total_seconds() / 60)
            except Exception:
                pass

    def _menit_ke_jam(total_menit):
        if total_menit == 0:
            return "-"
        jam, menit = divmod(total_menit, 60)
        return f"{jam}j {menit}m"

    df_rekap = pd.DataFrame([
        {
            "No":              i + 1,
            "NIP":             k[0],
            "Nama":            k[1],
            "Divisi":          k[2],
            "Total Hadir":     v["total_hadir"],
            "Total Check In":  v["total_checkin"],
            "Total Check Out": v["total_checkout"],
            "Tepat Waktu":     v["tepat_waktu"],
            "Terlambat":       v["terlambat"],
        }
        for i, (k, v) in enumerate(sorted(rekap.items(), key=lambda x: x[0][1]))
    ])

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Detail Absensi")
        df_rekap.to_excel(writer, index=False, sheet_name="Rekap Karyawan")
        # Auto-width kedua sheet
        for sheet_name in ["Detail Absensi", "Rekap Karyawan"]:
            ws = writer.sheets[sheet_name]
            for col in ws.columns:
                max_len = max(len(str(cell.value or "")) for cell in col)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)
    buf.seek(0)
    _append_audit_log("admin_export_report", {
        "export_from": tgl_awal,
        "export_to": tgl_akhir,
        "requested_by": session.get("user_id"),
        "success": True
    })
    return send_file(buf, as_attachment=True,
                     download_name=f"absensi_{tgl_awal}_{tgl_akhir}.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

@app.route("/admin/logs/download")
@admin_required
def admin_download_logs():
    from pathlib import Path
    log_path = Path("data/logs") / "system.log"
    if not log_path.exists():
        flash("File log belum tersedia.", "danger")
        return redirect(url_for("admin_laporan"))
    _append_audit_log("admin_download_logs", {
        "requested_by": session.get("user_id"),
        "success": True
    })
    return send_file(str(log_path), as_attachment=True,
                     download_name="system.log",
                     mimetype="text/plain")

@app.route("/admin/users")
@admin_required
def admin_users():
    return render_template("admin/admin_users.html", users=get_users(), karyawan=get_karyawan_list())

@app.route("/admin/users/tambah", methods=["POST"])
@admin_required
def admin_tambah_user():
    email    = request.form.get("email", "").strip().lower()
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    role     = request.form.get("role", "karyawan")
    nip      = request.form.get("nip", "").strip() or None
    if not email or not password:
        flash("Email dan password wajib diisi.", "danger")
        return redirect(url_for("admin_users"))
    result = tambah_user(email, username, password, role, nip)
    _append_audit_log("admin_add_user", {
        "email": email,
        "username": username,
        "role": role,
        "nip": nip,
        "success": result["success"],
        "message": result["msg"]
    })
    flash(result["msg"], "success" if result["success"] else "danger")
    return redirect(url_for("admin_users"))

@app.route("/admin/users/edit/<int:user_id>", methods=["POST"])
@admin_required
def admin_edit_user(user_id):
    email    = request.form.get("email", "").strip().lower()
    username = request.form.get("username", "").strip()
    role     = request.form.get("role", "karyawan")
    nip      = request.form.get("nip", "").strip() or None
    password = request.form.get("password", "").strip() or None
    if not email:
        flash("Email wajib diisi.", "danger")
        return redirect(url_for("admin_users"))
    r = edit_user(user_id, email, username, role, nip, password)
    _append_audit_log("admin_edit_user", {
        "user_id": user_id, "email": email, "role": role,
        "success": r["success"], "message": r["msg"]
    })
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("admin_users"))


@app.route("/admin/users/hapus/<int:user_id>", methods=["POST"])
@admin_required
def admin_hapus_user(user_id):
    if user_id == session.get("user_id"):
        flash("Tidak bisa hapus akun sendiri.", "danger")
        return redirect(url_for("admin_users"))
    ok = hapus_user(user_id)
    _append_audit_log("admin_delete_user", {
        "user_id": user_id,
        "deleted_by": session.get("user_id"),
        "success": ok,
    })
    flash("User berhasil dihapus." if ok else "Gagal menghapus user.", "success" if ok else "danger")
    return redirect(url_for("admin_users"))

@app.route("/admin/shift")
@admin_required
def admin_shift():
    return render_template("admin/admin_shift.html", shifts=get_shift_list())

@app.route("/admin/shift/tambah", methods=["POST"])
@admin_required
def admin_tambah_shift():
    r = tambah_shift(
        nama_shift           = request.form.get("nama_shift", "").strip(),
        jam_masuk            = request.form.get("jam_masuk"),
        jam_pulang           = request.form.get("jam_pulang"),
        toleransi_menit      = request.form.get("toleransi_menit", 15),
        melewati_tengah_malam= request.form.get("melewati_tengah_malam") == "1",
        keterangan           = request.form.get("keterangan", "").strip(),
    )
    _append_audit_log("admin_add_shift", {
        "nama_shift": request.form.get("nama_shift", "").strip(),
        "jam_masuk": request.form.get("jam_masuk"),
        "jam_pulang": request.form.get("jam_pulang"),
        "success": r["success"],
        "message": r["msg"]
    })
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("admin_shift"))

@app.route("/admin/shift/edit/<int:shift_id>", methods=["POST"])
@admin_required
def admin_edit_shift(shift_id):
    r = edit_shift(
        shift_id             = shift_id,
        nama_shift           = request.form.get("nama_shift", "").strip(),
        jam_masuk            = request.form.get("jam_masuk"),
        jam_pulang           = request.form.get("jam_pulang"),
        toleransi_menit      = request.form.get("toleransi_menit", 15),
        melewati_tengah_malam= request.form.get("melewati_tengah_malam") == "1",
        keterangan           = request.form.get("keterangan", "").strip(),
    )
    _append_audit_log("admin_edit_shift", {
        "shift_id": shift_id,
        "nama_shift": request.form.get("nama_shift", "").strip(),
        "success": r["success"],
        "message": r["msg"]
    })
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("admin_shift"))

@app.route("/admin/shift/hapus/<int:shift_id>", methods=["POST"])
@admin_required
def admin_hapus_shift(shift_id):
    r = hapus_shift(shift_id)
    _append_audit_log("admin_delete_shift", {
        "shift_id": shift_id,
        "success": r["success"],
        "message": r["msg"]
    })
    flash(r["msg"], "success" if r["success"] else "danger")
    return redirect(url_for("admin_shift"))

# ── helper: resolve karyawan_id dari session ──────────────────────────────
def _get_karyawan_id_from_session():
    nip = session.get('nip')
    if not nip:
        return None, None, None
    from face_engine import get_db_connection
    try:
        conn = get_db_connection()
        cur  = conn.cursor()
        cur.execute('SELECT id, nip, nama FROM karyawan WHERE nip = %s LIMIT 1', (nip,))
        row = cur.fetchone()
        cur.close(); conn.close()
        if row:
            return row[0], row[1], row[2]
        try:
            kid = int(nip)
            conn = get_db_connection()
            cur  = conn.cursor()
            cur.execute('SELECT id, nip, nama FROM karyawan WHERE id = %s LIMIT 1', (kid,))
            row = cur.fetchone()
            cur.close(); conn.close()
            return (row[0], row[1], row[2]) if row else (None, None, None)
        except Exception:
            return None, None, None
    except Exception:
        return None, None, None


# ── Overtime Request (User) ───────────────────────────────────────────────
@app.route('/overtime', methods=['GET', 'POST'])
@login_required
def overtime():
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    shift = get_shift_aktif_karyawan(karyawan_id) if karyawan_id else None
    if request.method == 'POST':
        if not karyawan_id:
            flash('NIP belum diisi di akun. Hubungi admin.', 'danger')
            return redirect(request.url)
        tanggal     = request.form.get('tanggal', '')
        jam_mulai   = request.form.get('jam_mulai', '')
        jam_selesai = request.form.get('jam_selesai', '')
        alasan      = request.form.get('alasan', '').strip()
        if not (tanggal and jam_mulai and jam_selesai and alasan):
            flash('Semua field wajib diisi.', 'danger')
            return redirect(request.url)
        r = buat_overtime_request(karyawan_id, nip, nama, tanggal, jam_mulai, jam_selesai, alasan)
        flash(r['msg'], 'success' if r['success'] else 'danger')
        return redirect(url_for('overtime'))
    riwayat = get_overtime_requests(karyawan_id) if karyawan_id else []
    return render_template('overtime.html', riwayat=riwayat, shift=shift,
                           today=date.today().isoformat())


# ── Home Early Request (User) ─────────────────────────────────────────────
@app.route('/home-early', methods=['GET', 'POST'])
@login_required
def home_early():
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    shift = get_shift_aktif_karyawan(karyawan_id) if karyawan_id else None
    if request.method == 'POST':
        if not karyawan_id:
            flash('NIP belum diisi di akun. Hubungi admin.', 'danger')
            return redirect(request.url)
        tanggal            = request.form.get('tanggal', '')
        jam_pulang_normal  = request.form.get('jam_pulang_normal', '').strip() or None
        jam_pulang_awal    = request.form.get('jam_pulang_awal', '')
        alasan              = request.form.get('alasan', '').strip()
        if not (tanggal and jam_pulang_awal and alasan):
            flash('Semua field wajib diisi.', 'danger')
            return redirect(request.url)
        r = buat_home_early_request(karyawan_id, nip, nama, tanggal,
                                     jam_pulang_normal, jam_pulang_awal, alasan)
        flash(r['msg'], 'success' if r['success'] else 'danger')
        return redirect(url_for('home_early'))
    riwayat = get_home_early_requests(karyawan_id) if karyawan_id else []
    return render_template('home_early.html', riwayat=riwayat, shift=shift,
                           today=date.today().isoformat())


# ── Admin Overtime Dashboard ──────────────────────────────────────────────
@app.route('/admin/overtime')
@admin_required
def admin_overtime():
    status = request.args.get('status', '')
    data   = get_overtime_requests()
    if status:
        data = [d for d in data if d['status'] == status]
    return render_template('admin/admin_overtime.html', data=data, status=status)


@app.route('/admin/overtime/<int:req_id>/update', methods=['POST'])
@admin_required
def admin_update_overtime(req_id):
    status = request.form.get('status', 'pending')
    catatan = request.form.get('catatan', '')
    r = update_overtime_status(
        req_id,
        status,
        catatan
    )
    _append_audit_log("admin_update_overtime", {
        "request_id": req_id,
        "status": status,
        "catatan": catatan,
        "updated_by": session.get("user_id"),
        "success": r['success']
    })
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_overtime'))


# ── Admin Home Early Dashboard ────────────────────────────────────────────
@app.route('/admin/home-early')
@admin_required
def admin_home_early():
    status = request.args.get('status', '')
    data   = get_home_early_requests()
    if status:
        data = [d for d in data if d['status'] == status]
    return render_template('admin/admin_home_early.html', data=data, status=status)


@app.route('/admin/home-early/<int:req_id>/update', methods=['POST'])
@admin_required
def admin_update_home_early(req_id):
    status = request.form.get('status', 'pending')
    catatan = request.form.get('catatan', '')
    r = update_home_early_status(
        req_id,
        status,
        catatan
    )
    _append_audit_log("admin_update_home_early", {
        "request_id": req_id,
        "status": status,
        "catatan": catatan,
        "updated_by": session.get("user_id"),
        "success": r['success']
    })
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_home_early'))


# ── Admin Gaji Pokok ─────────────────────────────────────────────────────────
@app.route('/admin/gaji')
@admin_required
def admin_gaji():
    return render_template('admin/admin_gaji.html',
        gaji_list=get_gaji_list(), karyawan=get_karyawan_list())


@app.route('/admin/gaji/simpan', methods=['POST'])
@admin_required
def admin_simpan_gaji():
    karyawan_id = request.form.get('karyawan_id', type=int)
    gaji_harian = request.form.get('gaji_harian', type=float)
    if not karyawan_id or gaji_harian is None:
        flash('Data tidak lengkap.', 'danger')
        return redirect(url_for('admin_gaji'))
    r = upsert_gaji(karyawan_id, gaji_harian)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_gaji'))


@app.route('/admin/gaji/hapus/<int:gaji_id>', methods=['POST'])
@admin_required
def admin_hapus_gaji(gaji_id):
    r = hapus_gaji(gaji_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_gaji'))


# ── Admin Potongan Config ─────────────────────────────────────────────────────
@app.route('/admin/potongan')
@admin_required
def admin_potongan():
    return render_template('admin/admin_potongan.html', potongan=get_potongan_list())


@app.route('/admin/potongan/simpan', methods=['POST'])
@admin_required
def admin_simpan_potongan():
    jenis      = request.form.get('jenis', '').strip()
    nominal    = request.form.get('nominal', type=float)
    keterangan = request.form.get('keterangan', '').strip()
    if not jenis or nominal is None:
        flash('Jenis dan nominal wajib diisi.', 'danger')
        return redirect(url_for('admin_potongan'))
    r = upsert_potongan(jenis, nominal, keterangan)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_potongan'))


@app.route('/admin/potongan/hapus/<int:potongan_id>', methods=['POST'])
@admin_required
def admin_hapus_potongan(potongan_id):
    r = hapus_potongan(potongan_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_potongan'))


# ── LEMBUR RATE ─────────────────────────────────────────────────────────────
@app.route('/admin/lembur-rate')
@admin_required
def admin_lembur_rate():
    return render_template('admin/admin_lembur_rate.html',
        rates=get_lembur_rate_list(), divisi=get_divisi_list())


@app.route('/admin/lembur-rate/simpan', methods=['POST'])
@admin_required
def admin_simpan_lembur_rate():
    divisi_id    = request.form.get('divisi_id', type=int)
    rate_per_jam = request.form.get('rate_per_jam', type=float)
    keterangan   = request.form.get('keterangan', '').strip()
    if not divisi_id or rate_per_jam is None:
        flash('Divisi dan rate wajib diisi.', 'danger')
        return redirect(url_for('admin_lembur_rate'))
    r = upsert_lembur_rate(divisi_id, rate_per_jam, keterangan)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_lembur_rate'))


@app.route('/admin/lembur-rate/hapus/<int:rate_id>', methods=['POST'])
@admin_required
def admin_hapus_lembur_rate(rate_id):
    r = hapus_lembur_rate(rate_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_lembur_rate'))


# ── Admin Laporan Gaji ────────────────────────────────────────────────────────

def _default_rentang_gaji():
    """Default rentang Laporan Gaji: dari data paling awal (kalau ada),
    supaya lembur/absensi yang sudah approval tidak hilang gara-gara filter."""
    terawal = get_tanggal_data_terawal()
    if terawal:
        return terawal.isoformat()
    return (date.today().replace(day=1)).isoformat()


@app.route('/admin/laporan-gaji')
@admin_required
def admin_laporan_gaji():
    tgl_awal  = request.args.get('dari',   _default_rentang_gaji())
    tgl_akhir = request.args.get('sampai', date.today().isoformat())
    data = get_laporan_gaji(tgl_awal, tgl_akhir)
    return render_template('admin/admin_laporan_gaji.html',
        data=data, tgl_awal=tgl_awal, tgl_akhir=tgl_akhir)


@app.route('/admin/laporan-gaji/export')
@admin_required
def admin_export_gaji():
    tgl_awal  = request.args.get('dari',   _default_rentang_gaji())
    tgl_akhir = request.args.get('sampai', date.today().isoformat())
    data = get_laporan_gaji(tgl_awal, tgl_akhir)
    df = pd.DataFrame([{
        'No':                   d['no'],
        'Nama Karyawan':        d['nama'],
        'Divisi/Jabatan':       d['divisi'],
        'Gaji Pokok/Hari':      d['gaji_harian'],
        'Masuk':                d['masuk'],
        'Izin/Sakit':           d['izin_sakit'],
        'Lupa Absen':           d['lupa_absen'],
        'Telat/Pulang Cepat':   d['terlambat'],
        'Lembur (Jam)':         d['lembur_jam'],
        'Gaji Kotor':           d['gaji_kotor'],
        'Potongan Lupa Absen':  d['potongan_lupa'],
        'Potongan Terlambat':   d['potongan_terlambat'],
        'Lembur':               d['bonus_lembur'],
        'Bonus Bulanan':        d['bonus_bulanan'],
        'Total Terima':         d['total_terima'],
    } for d in data])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Laporan Gaji')
        ws = writer.sheets['Laporan Gaji']
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(
                max(len(str(c.value or '')) for c in col) + 4, 40)
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name=f'gaji_{tgl_awal}_{tgl_akhir}.xlsx',
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


@app.route('/admin/laporan-gaji/export-csv')
@admin_required
def admin_export_gaji_csv():
    tgl_awal  = request.args.get('dari',   _default_rentang_gaji())
    tgl_akhir = request.args.get('sampai', date.today().isoformat())
    data = get_laporan_gaji(tgl_awal, tgl_akhir)
    kolom = [
        ('No', 'no'), ('Nama Karyawan', 'nama'), ('Divisi/Jabatan', 'divisi'),
        ('Gaji Pokok/Hari', 'gaji_harian'), ('Masuk', 'masuk'),
        ('Izin/Sakit', 'izin_sakit'), ('Lupa Absen', 'lupa_absen'),
        ('Telat/Pulang Cepat', 'terlambat'), ('Lembur (Jam)', 'lembur_jam'),
        ('Gaji Kotor', 'gaji_kotor'), ('Potongan Lupa Absen', 'potongan_lupa'),
        ('Potongan Terlambat', 'potongan_terlambat'), ('Lembur', 'bonus_lembur'),
        ('Bonus Bulanan', 'bonus_bulanan'), ('Total Terima', 'total_terima'),
    ]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([h for h, _ in kolom])
    for d in data:
        w.writerow([d.get(k, '') for _, k in kolom])
    return send_file(io.BytesIO(buf.getvalue().encode('utf-8-sig')),
                     as_attachment=True, mimetype='text/csv',
                     download_name=f'gaji_{tgl_awal}_{tgl_akhir}.csv')


# ── Admin Tren Kehadiran & Disiplin ──────────────────────────────────────────

def _tren_params():
    today = date.today()
    def _p(v):
        try:
            return datetime.strptime(v or '', '%Y-%m-%d').date()
        except ValueError:
            return None
    sampai = _p(request.args.get('sampai')) or today
    y, m = today.year, today.month - 5
    while m <= 0:
        m += 12; y -= 1
    dari = _p(request.args.get('dari')) or date(y, m, 1)
    if dari > sampai:
        dari, sampai = sampai, dari
    divisi = (request.args.get('divisi') or '').strip() or None
    return dari.isoformat(), sampai.isoformat(), divisi


def _tren_data(dari, sampai, divisi):
    tren = get_tren_kehadiran(dari, sampai)
    semua_divisi = sorted({d['divisi'] for d in tren['peringkat']
                           if d['divisi'] and d['divisi'] != '-'})
    if divisi:
        tren['peringkat'] = [d for d in tren['peringkat'] if d['divisi'] == divisi]
        tren['anomali'] = [d for d in tren['anomali'] if d['divisi'] == divisi]
        for i, d in enumerate(tren['peringkat'], 1):
            d['no'] = i
    return tren, semua_divisi


@app.route('/admin/tren')
@admin_required
def admin_tren():
    dari, sampai, divisi = _tren_params()
    tren, semua_divisi = _tren_data(dari, sampai, divisi)
    return render_template('admin/admin_tren.html', tren=tren,
        tgl_awal=dari, tgl_akhir=sampai, divisi=divisi or '',
        semua_divisi=semua_divisi)


@app.route('/admin/tren/pdf')
@admin_required
def admin_tren_pdf():
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer

    dari, sampai, divisi = _tren_params()
    tren, _ = _tren_data(dari, sampai, divisi)
    styles = getSampleStyleSheet()
    small = styles['Normal'].clone('small')
    small.fontSize = 7.5
    small.leading = 9

    def _tbl(head, rows, widths):
        t = Table([head] + rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4f46e5')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#d8dde8')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f7fb')]),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        return t

    bulan_rows = [[b['label'], b['hadir'], b['tepat'], b['terlambat'],
                   b['lupa'], b['pulang_awal'], b['anomali'], b['izin']]
                  for b in tren['bulan']]
    rank_rows = [[d['no'], d['nama'], d['divisi'], d['hadir'], d['terlambat'],
                  d['lupa'], d['skor'], d['predikat']] for d in tren['peringkat']]
    anom_rows = [[d['nama'], d['divisi'], d['skor'],
                  Paragraph('; '.join(d['catatan']), small)]
                 for d in tren['anomali']]

    story = [
        Paragraph('Laporan Tren Kehadiran & Disiplin Karyawan', styles['Title']),
        Paragraph(f"Periode {dari} s/d {sampai}" + (f" · Divisi: {divisi}" if divisi else ''),
                  styles['Normal']),
        Spacer(1, 10),
        Paragraph('Tren Bulanan', styles['Heading3']),
        _tbl(['Bulan', 'Hadir', 'Tepat', 'Terlambat', 'Lupa Absen', 'Pulang Awal', 'Anomali', 'Izin/Sakit'],
             bulan_rows, [110, 60, 60, 75, 75, 75, 65, 75]),
        Spacer(1, 12),
        Paragraph('Peringkat Disiplin', styles['Heading3']),
        _tbl(['No', 'Nama', 'Divisi', 'Hadir', 'Terlambat', 'Lupa', 'Skor', 'Predikat'],
             rank_rows, [35, 190, 130, 55, 70, 55, 55, 110]),
        Spacer(1, 12),
        Paragraph('Deteksi Anomali', styles['Heading3']),
        _tbl(['Nama', 'Divisi', 'Skor', 'Catatan'],
             anom_rows or [['-', '-', '-', 'Tidak ada anomali terdeteksi']],
             [170, 120, 50, 400]),
    ]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4),
                            leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
    doc.build(story)
    buf.seek(0)
    return send_file(buf, as_attachment=True, mimetype='application/pdf',
                     download_name=f'tren_kehadiran_{dari}_{sampai}.pdf')


# ── Admin Koreksi Absensi ──────────────────────────────────────────────────────────
@app.route('/admin/koreksi-absensi')
@admin_required
def admin_koreksi_absensi():
    status = (request.args.get('status') or '').strip()
    if status not in ('pending', 'disetujui', 'ditolak'):
        status = ''
    data = get_koreksi_absensi(status=status or None)
    return render_template('admin/admin_koreksi_absensi.html', data=data, status=status)


@app.route('/admin/koreksi-absensi/<int:koreksi_id>/proses', methods=['POST'])
@admin_required
def admin_proses_koreksi_absensi(koreksi_id):
    keputusan = (request.form.get('keputusan') or '').strip()
    r = proses_koreksi_absensi(
        koreksi_id, keputusan, request.form.get('catatan_admin', ''), session.get('user_id')
    )
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_koreksi_absensi'))


# ── Admin Saldo Cuti ───────────────────────────────────────────────────────────────
@app.route('/admin/saldo-cuti', methods=['GET', 'POST'])
@admin_required
def admin_saldo_cuti():
    if request.method == 'POST':
        try:
            karyawan_id = int(request.form.get('karyawan_id'))
            jatah = int(request.form.get('jatah_cuti'))
            terpakai = int(request.form.get('terpakai'))
            if jatah < 0 or terpakai < 0:
                raise ValueError
        except (TypeError, ValueError):
            flash('Jatah dan terpakai harus berupa angka ≥ 0.', 'danger')
        else:
            r = set_saldo_cuti(karyawan_id, jatah, terpakai)
            flash(r['msg'], 'success' if r['success'] else 'danger')
        return redirect(url_for('admin_saldo_cuti'))
    return render_template('admin/admin_saldo_cuti.html', rows=get_saldo_cuti_list())


# ── Admin Izin Sakit ───────────────────────────────────────────────────────────────
@app.route('/admin/izin-sakit')
@admin_required
def admin_izin_sakit():
    tgl_awal  = request.args.get('dari',   (date.today() - timedelta(days=30)).isoformat())
    tgl_akhir = request.args.get('sampai', date.today().isoformat())
    status    = request.args.get('status', '').strip()
    rows      = get_izin_sakit_list(tgl_awal=tgl_awal, tgl_akhir=tgl_akhir)
    n_pending  = sum(1 for r in rows if r['status'] == 'pending')
    n_approved = sum(1 for r in rows if r['status'] == 'approved')
    n_rejected = sum(1 for r in rows if r['status'] == 'rejected')
    data = [r for r in rows if r['status'] == status] if status else rows
    return render_template('admin/admin_izin_sakit.html',
        data=data, karyawan=get_karyawan_list(),
        tgl_awal=tgl_awal, tgl_akhir=tgl_akhir,
        status=status, n_pending=n_pending, n_approved=n_approved, n_rejected=n_rejected)


@app.route('/admin/izin-sakit/tambah', methods=['POST'])
@admin_required
def admin_tambah_izin_sakit():
    karyawan_id = request.form.get('karyawan_id', type=int)
    tanggal     = request.form.get('tanggal', '').strip()
    jenis       = request.form.get('jenis', 'izin').strip()
    keterangan  = request.form.get('keterangan', '').strip()
    if not karyawan_id or not tanggal:
        flash('Karyawan dan tanggal wajib diisi.', 'danger')
        return redirect(url_for('admin_izin_sakit'))
    r = tambah_izin_sakit(karyawan_id, tanggal, jenis, keterangan)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_izin_sakit'))


@app.route('/admin/izin-sakit/edit/<int:izin_id>', methods=['POST'])
@admin_required
def admin_edit_izin_sakit(izin_id):
    tanggal    = request.form.get('tanggal', '').strip()
    jenis      = request.form.get('jenis', 'izin').strip()
    keterangan = request.form.get('keterangan', '').strip()
    if not tanggal:
        flash('Tanggal wajib diisi.', 'danger')
        return redirect(url_for('admin_izin_sakit'))
    r = edit_izin_sakit(izin_id, tanggal, jenis, keterangan)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_izin_sakit'))


@app.route('/admin/izin-sakit/hapus/<int:izin_id>', methods=['POST'])
@admin_required
def admin_hapus_izin_sakit(izin_id):
    r = hapus_izin_sakit(izin_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_izin_sakit'))


@app.route('/admin/izin-sakit/<int:izin_id>/putuskan', methods=['POST'])
@admin_required
def admin_putuskan_izin_sakit(izin_id):
    status  = request.form.get('status', '').strip()
    catatan = request.form.get('catatan', '').strip()
    r = update_izin_sakit_status(izin_id, status, catatan, session.get('user_id'))
    _append_audit_log("admin_update_izin_sakit", {
        "izin_id": izin_id,
        "status": status,
        "catatan": catatan,
        "updated_by": session.get("user_id"),
        "success": r['success'],
    })
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_izin_sakit'))


@app.route('/admin/izin-sakit/bukti/<int:izin_id>')
@admin_required
def admin_izin_sakit_bukti(izin_id):
    """Download file bukti izin/sakit (admin)."""
    conn = get_db_connection()
    cur  = conn.cursor()
    cur.execute('SELECT bukti_file FROM izin_sakit WHERE id = %s', (izin_id,))
    row = cur.fetchone()
    cur.close(); conn.close()
    if not row or not row[0]:
        abort(404)
    path = IZIN_UPLOAD_FOLDER / str(izin_id) / row[0]
    if not path.exists() or not path.is_file():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=row[0])


@app.route('/surat-izin')
@login_required
def surat_izin():
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    if not karyawan_id:
        flash('NIP belum terdaftar. Hubungi admin.', 'danger')
        return redirect(url_for('login'))
    riwayat = get_izin_sakit_list(karyawan_id=karyawan_id)
    return render_template('surat_izin.html',
        riwayat=riwayat, today=date.today().isoformat())


@app.route('/surat-izin/ajukan', methods=['POST'])
@login_required
def surat_izin_ajukan():
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    if not karyawan_id:
        flash('NIP belum terdaftar. Hubungi admin.', 'danger')
        return redirect(url_for('login'))
    tanggal     = request.form.get('tanggal', '').strip()
    jenis       = request.form.get('jenis', 'Izin').strip()
    keterangan  = request.form.get('keterangan', '').strip()
    if not tanggal:
        flash('Tanggal wajib diisi.', 'danger')
        return redirect(url_for('surat_izin'))
    # simpan izin dulu untuk dapat ID, lalu upload buktinya
    r = tambah_izin_sakit(karyawan_id, tanggal, jenis, keterangan, status='pending')
    if not r['success']:
        flash(r['msg'], 'danger')
        return redirect(url_for('surat_izin'))
    new_id = r.get('id')
    if not new_id:
        flash('Gagal mendapatkan ID pengajuan.', 'danger')
        return redirect(url_for('surat_izin'))

    bukti = request.files.get('bukti')
    if bukti and bukti.filename:
        try:
            filename = _save_bukti_file(new_id, bukti)
            # update record dengan nama file
            conn2 = get_db_connection()
            cur2  = conn2.cursor()
            cur2.execute('UPDATE izin_sakit SET bukti_file=%s WHERE id=%s', (filename, new_id))
            conn2.commit(); cur2.close(); conn2.close()
        except ValueError as e:
            flash(str(e), 'danger')
            return redirect(url_for('surat_izin'))

    flash('Pengajuan izin/sakit berhasil dikirim dan menunggu persetujuan admin.', 'success')
    return redirect(url_for('surat_izin'))


@app.route('/surat-izin/edit/<int:izin_id>', methods=['POST'])
@login_required
def surat_izin_edit(izin_id):
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    if not karyawan_id:
        flash('NIP belum terdaftar. Hubungi admin.', 'danger')
        return redirect(url_for('login'))
    # hanya pemilik yang bisa edit
    riwayat = get_izin_sakit_list(karyawan_id=karyawan_id)
    row = next((r for r in riwayat if r['id'] == izin_id), None)
    if not row:
        flash('Data tidak ditemukan atau tidak memiliki akses.', 'danger')
        return redirect(url_for('surat_izin'))
    if row.get('status') != 'pending':
        flash('Pengajuan yang sudah diproses admin tidak dapat diubah.', 'danger')
        return redirect(url_for('surat_izin'))
    tanggal     = request.form.get('tanggal', '').strip()
    jenis       = request.form.get('jenis', 'Izin').strip()
    keterangan  = request.form.get('keterangan', '').strip()
    if not tanggal:
        flash('Tanggal wajib diisi.', 'danger')
        return redirect(url_for('surat_izin'))
    bukti = request.files.get('bukti')
    bukti_file = None
    if bukti and bukti.filename:
        try:
            bukti_file = _save_bukti_file(izin_id, bukti)
        except ValueError as e:
            flash(str(e), 'danger')
            return redirect(url_for('surat_izin'))

    r = edit_izin_sakit(izin_id, tanggal, jenis, keterangan, bukti_file)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('surat_izin'))


@app.route('/surat-izin/hapus/<int:izin_id>', methods=['POST'])
@login_required
def surat_izin_hapus(izin_id):
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    if not karyawan_id:
        flash('NIP belum terdaftar. Hubungi admin.', 'danger')
        return redirect(url_for('login'))
    # hanya pemilik yang bisa hapus
    riwayat = get_izin_sakit_list(karyawan_id=karyawan_id)
    row = next((r for r in riwayat if r['id'] == izin_id), None)
    if not row:
        flash('Data tidak ditemukan atau tidak memiliki akses.', 'danger')
        return redirect(url_for('surat_izin'))
    if row.get('status') != 'pending':
        flash('Pengajuan yang sudah diproses admin tidak dapat dihapus.', 'danger')
        return redirect(url_for('surat_izin'))
    # hapus file fisik jika ada
    folder = IZIN_UPLOAD_FOLDER / str(izin_id)
    if folder.exists():
        for f in folder.iterdir():
            try: f.unlink()
            except Exception: pass
        try: folder.rmdir()
        except Exception: pass
    r = hapus_izin_sakit(izin_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('surat_izin'))


@app.route('/surat-izin/bukti/<int:izin_id>')
@login_required
def serve_izin_bukti(izin_id):
    """Serve file bukti izin/sakit untuk download."""
    karyawan_id, nip, nama = _get_karyawan_id_from_session()
    if not karyawan_id:
        abort(403)
    riwayat = get_izin_sakit_list(karyawan_id=karyawan_id)
    row = next((r for r in riwayat if r['id'] == izin_id), None)
    bukti = row.get('bukti_file') if row else None
    if not bukti:
        abort(404)
    path = IZIN_UPLOAD_FOLDER / str(izin_id) / bukti
    if not path.exists() or not path.is_file():
        abort(404)
    return send_file(str(path), as_attachment=True, download_name=bukti)


# ── Admin Divisi ─────────────────────────────────────────────────────────
@app.route('/admin/divisi')
@admin_required
def admin_divisi():
    return render_template('admin/admin_divisi.html', divisi=get_divisi_list())


@app.route('/admin/divisi/tambah', methods=['POST'])
@admin_required
def admin_tambah_divisi():
    nama       = request.form.get('nama', '').strip()
    keterangan = request.form.get('keterangan', '').strip()
    if not nama:
        flash('Nama divisi wajib diisi.', 'danger')
        return redirect(url_for('admin_divisi'))
    r = tambah_divisi(nama, keterangan)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_divisi'))


@app.route('/admin/divisi/edit/<int:divisi_id>', methods=['POST'])
@admin_required
def admin_edit_divisi(divisi_id):
    nama       = request.form.get('nama', '').strip()
    keterangan = request.form.get('keterangan', '').strip()
    if not nama:
        flash('Nama divisi wajib diisi.', 'danger')
        return redirect(url_for('admin_divisi'))
    r = edit_divisi(divisi_id, nama, keterangan)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_divisi'))


@app.route('/admin/divisi/hapus/<int:divisi_id>', methods=['POST'])
@admin_required
def admin_hapus_divisi(divisi_id):
    r = hapus_divisi(divisi_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_divisi'))


# ── Admin Lokasi Kantor (multi-geofence) ─────────────────────────────────
@app.route('/admin/lokasi')
@admin_required
def admin_lokasi():
    return render_template('admin/admin_lokasi.html', lokasi=get_lokasi_list())


@app.route('/admin/lokasi/tambah', methods=['POST'])
@admin_required
def admin_tambah_lokasi():
    nama = request.form.get('nama', '').strip()
    lat = request.form.get('lat', type=float)
    lon = request.form.get('lon', type=float)
    radius_m = request.form.get('radius_m', type=int) or 100
    aktif = request.form.get('aktif') == '1'
    if not nama or lat is None or lon is None or radius_m < 1:
        flash('Nama, latitude, longitude, dan radius (>0) wajib diisi.', 'danger')
        return redirect(url_for('admin_lokasi'))
    r = tambah_lokasi(nama, lat, lon, radius_m, aktif)
    _append_audit_log("admin_tambah_lokasi", {"nama": nama, "success": r["success"], "message": r["msg"]})
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_lokasi'))


@app.route('/admin/lokasi/edit/<int:lokasi_id>', methods=['POST'])
@admin_required
def admin_edit_lokasi(lokasi_id):
    nama = request.form.get('nama', '').strip()
    lat = request.form.get('lat', type=float)
    lon = request.form.get('lon', type=float)
    radius_m = request.form.get('radius_m', type=int) or 100
    aktif = request.form.get('aktif') == '1'
    if not nama or lat is None or lon is None or radius_m < 1:
        flash('Nama, latitude, longitude, dan radius (>0) wajib diisi.', 'danger')
        return redirect(url_for('admin_lokasi'))
    r = edit_lokasi(lokasi_id, nama, lat, lon, radius_m, aktif)
    _append_audit_log("admin_edit_lokasi", {"lokasi_id": lokasi_id, "success": r["success"], "message": r["msg"]})
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_lokasi'))


@app.route('/admin/lokasi/hapus/<int:lokasi_id>', methods=['POST'])
@admin_required
def admin_hapus_lokasi(lokasi_id):
    r = hapus_lokasi(lokasi_id)
    _append_audit_log("admin_hapus_lokasi", {"lokasi_id": lokasi_id, "success": r["success"], "message": r["msg"]})
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_lokasi'))

# Gaji Bulanan Route
# ── Admin Bonus Bulanan ───────────────────────────────────────────────────
@app.route('/admin/bonus')
@admin_required
def admin_bonus():
    periode = request.args.get('periode', date.today().strftime('%Y-%m-01'))
    return render_template('admin/admin_bonus.html',
        bonus_list=get_bonus_list(periode), karyawan=get_karyawan_list(), periode=periode)


@app.route('/admin/bonus/simpan', methods=['POST'])
@admin_required
def admin_simpan_bonus():
    karyawan_id = request.form.get('karyawan_id', type=int)
    periode     = request.form.get('periode', '').strip()
    nominal     = request.form.get('nominal', type=float)
    keterangan  = request.form.get('keterangan', '').strip()
    if not karyawan_id or not periode or nominal is None:
        flash('Karyawan, periode, dan nominal wajib diisi.', 'danger')
        return redirect(url_for('admin_bonus', periode=periode))
    r = upsert_bonus(karyawan_id, periode, nominal, keterangan)
    _append_audit_log("admin_simpan_bonus", {
        "karyawan_id": karyawan_id, "periode": periode, "nominal": nominal,
        "success": r["success"], "message": r["msg"]
    })
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_bonus', periode=periode[:7] + '-01'))


@app.route('/admin/bonus/hapus/<int:bonus_id>', methods=['POST'])
@admin_required
def admin_hapus_bonus(bonus_id):
    periode = request.form.get('periode', date.today().strftime('%Y-%m-01'))
    r = hapus_bonus(bonus_id)
    _append_audit_log("admin_hapus_bonus", {
        "bonus_id": bonus_id, "success": r["success"], "message": r["msg"]
    })
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_bonus', periode=periode))

# ── Admin Edit / Hapus Absensi ─────────────────────────────────────────────────
@app.route('/admin/absensi/<int:absensi_id>/edit', methods=['POST'])
@admin_required
def admin_edit_absensi(absensi_id):
    tanggal   = request.form.get('tanggal', '').strip()
    check_in  = request.form.get('check_in', '').strip()
    check_out = request.form.get('check_out', '').strip() or None
    location  = request.form.get('location', '').strip()
    shift_id  = request.form.get('shift_id', type=int)
    back      = request.form.get('back', url_for('admin_dashboard'))
    if not tanggal or not check_in:
        flash('Tanggal dan jam masuk wajib diisi.', 'danger')
        return redirect(back)
    r = edit_absensi(absensi_id, tanggal, check_in, check_out, location, session.get('user_id'), shift_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(back)


@app.route('/admin/absensi/<int:absensi_id>/hapus', methods=['POST'])
@admin_required
def admin_hapus_absensi(absensi_id):
    back = request.form.get('back', url_for('admin_dashboard'))
    r = hapus_absensi(absensi_id, session.get('user_id'))
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(back)


# ── User Dashboard ───────────────────────────────────────────────────────
@app.route('/dashboard')
def user_dashboard():
    from datetime import date, timedelta, datetime

    def fmt_tgl(iso):
        d = datetime.strptime(iso, '%Y-%m-%d')
        return d.strftime('%d %b')

    grups = get_grup_shift_list()
    semua_jadwal = []
    today = date.today()
    senin_ini = today - timedelta(days=today.weekday())

    for g in grups:
        detail = get_grup_shift_detail(g['id'])
        try:
            tgl_mulai = datetime.strptime(g['tanggal_mulai'], '%Y-%m-%d').date()
        except Exception:
            continue
        selisih = (senin_ini - tgl_mulai).days
        minggu_offset = selisih // 7
        pola = {p['minggu_ke']: p for p in detail.get('pola', [])}
        minggu_list = []
        for i in range(4):
            senin = senin_ini + timedelta(weeks=i)
            mk = (minggu_offset + i) % 4 + 1
            shift = pola.get(mk, {})
            minggu_list.append({
                'minggu'    : i + 1,
                'minggu_ke' : mk,
                'tgl_mulai' : fmt_tgl(senin.isoformat()),
                'tgl_akhir' : fmt_tgl((senin + timedelta(days=6)).isoformat()),
                'nama_shift': shift.get('nama_shift', '-'),
                'jam_masuk' : str(shift.get('jam_masuk', '') or '')[:5],
                'jam_pulang': str(shift.get('jam_pulang', '') or '')[:5],
            })
        semua_jadwal.append({
            'grup_id'    : g['id'],
            'nama_grup'  : g['nama_grup'],
            'anggota'    : detail.get('anggota', []),
            'minggu_list': minggu_list,
        })

    periode = today.strftime('%B %Y')

    self_rekap = None
    self_cuti = None
    if session.get('user_id') and session.get('nip'):
        kid = _current_karyawan_id()
        if kid:
            awal_bulan = today.replace(day=1).isoformat()
            rows_self = [r for r in get_absensi_range(awal_bulan, today.isoformat())
                         if r['nip'] == session.get('nip')]
            self_rekap = {
                'hadir': len(rows_self),
                'terlambat': sum(1 for r in rows_self
                                 if (r.get('status') or '').startswith('Terlambat')),
                'lupa': sum(1 for r in rows_self if r.get('lupa_absen')),
            }
            self_cuti = next((s for s in get_saldo_cuti_list()
                              if str(s.get('karyawan_id')) == str(kid)
                              or s.get('nip') == session.get('nip')), None)

    return render_template('dashboard.html',
        semua_jadwal=semua_jadwal,
        periode=periode,
        all_shifts=get_shift_list(),
        self_rekap=self_rekap,
        self_cuti=self_cuti,
    )


@app.route('/slip-gaji-saya')
@login_required
def slip_gaji_saya():
    kid = _current_karyawan_id()
    today = date.today()
    tgl_awal = request.args.get('dari') or today.replace(day=1).isoformat()
    tgl_akhir = request.args.get('sampai') or today.isoformat()
    if not kid:
        flash('Akun Anda belum terhubung ke data karyawan.', 'danger')
        return redirect(url_for('user_dashboard'))
    data = get_laporan_gaji(tgl_awal, tgl_akhir)
    row = next((d for d in data if str(d['karyawan_id']) == str(kid)), None)
    if not row:
        flash('Belum ada data gaji untuk periode ini.', 'danger')
        return redirect(url_for('user_dashboard'))
    try:
        pdf_buf = build_slip_gaji_pdf(row, tgl_awal, tgl_akhir, no=row['no'])
    except Exception as e:
        flash(f'Gagal membuat PDF: {e}', 'danger')
        return redirect(url_for('user_dashboard'))
    filename = f"slip_gaji_{row['nama'].replace(' ', '_')}_{tgl_awal}_{tgl_akhir}.pdf"
    return send_file(pdf_buf, as_attachment=True,
                     download_name=filename, mimetype='application/pdf')


# ── Admin Grup Shift ──────────────────────────────────────────────────────
@app.route('/admin/grup-shift')
@admin_required
def admin_grup_shift():
    grups = get_grup_shift_list()
    for g in grups:
        detail = get_grup_shift_detail(g['id'])
        g['pola']    = detail.get('pola', [])
        g['anggota'] = detail.get('anggota', [])
    return render_template('admin/admin_grup_shift.html',
        grups=grups, shifts=get_shift_list(), karyawan=get_karyawan_list())


@app.route('/admin/grup-shift/tambah', methods=['POST'])
@admin_required
def admin_tambah_grup_shift():
    r = tambah_grup_shift(
        request.form.get('nama_grup', '').strip(),
        request.form.get('tanggal_mulai', ''),
        request.form.get('keterangan', '').strip()
    )
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_grup_shift'))


@app.route('/admin/grup-shift/hapus/<int:grup_id>', methods=['POST'])
@admin_required
def admin_hapus_grup_shift(grup_id):
    r = hapus_grup_shift(grup_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_grup_shift'))


@app.route('/admin/grup-shift/<int:grup_id>/pola', methods=['POST'])
@admin_required
def admin_set_pola_grup_shift(grup_id):
    pola = {}
    for minggu in range(1, 5):
        sid = request.form.get(f'shift_{minggu}', type=int)
        if sid:
            pola[minggu] = sid
    if len(pola) < 4:
        flash('Semua 4 minggu harus diisi.', 'danger')
        return redirect(url_for('admin_grup_shift'))
    r = set_pola_grup_shift(grup_id, pola)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_grup_shift'))


@app.route('/admin/grup-shift/<int:grup_id>/anggota', methods=['POST'])
@admin_required
def admin_set_anggota_grup_shift(grup_id):
    kids = request.form.getlist('karyawan_id')
    if not kids:
        flash('Pilih minimal 1 karyawan.', 'danger')
        return redirect(url_for('admin_grup_shift'))
    kids = [int(k) for k in kids if k]
    detail = get_grup_shift_detail(grup_id)
    existing = [a['karyawan_id'] for a in detail.get('anggota', [])]
    for kid in kids:
        if kid not in existing:
            existing.append(kid)
    r = set_anggota_grup_shift(grup_id, existing)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_grup_shift'))


@app.route('/admin/grup-shift/anggota/hapus/<int:anggota_id>', methods=['POST'])
@admin_required
def admin_hapus_anggota_grup_shift(anggota_id):
    r = hapus_anggota_grup_shift(anggota_id)
    flash(r['msg'], 'success' if r['success'] else 'danger')
    return redirect(url_for('admin_grup_shift'))


# ── Jinja filter: format lokasi koordinat mentah jadi teks terbaca ──────────
_LOC_COORD_RE = re.compile(r'^-?\d+\.?\d*\s*,\s*-?\d+\.?\d*$')

def _format_location(loc: str) -> str:
    """Jika location berupa koordinat mentah ATAU hasil format parsial\n    (mis. \"-7.23136, 112.76195\" atau \"(Lintang -7.31268, Bujur 112.70607)\"),\n    ubah jadi label terbaca. Dipanggil saat render, jadi data lama di DB tetap\n    tampil rapi tanpa perlu migrasi."""
    if not loc:
        return ""
    s = loc.strip()

    # Kasus 1: sudah berupa (Lintang ..., Bujur ...) — ekstrak angka saja
    m = re.match(r'^\\(Lintang\s+(-?\d+\.?\d*)\s*,\s*Bujur\s+(-?\d+\.?\d*)\\)$', s)
    if m:
        lat = float(m.group(1)); lon = float(m.group(2))
        def _fmt(v):
            v = abs(v)
            if v == int(v):
                return str(int(v))
            return f"{v:.5f}".rstrip("0").rstrip(".")
        return f"({_fmt(lat)} LS, {_fmt(lon)} BT)"

    # Kasus 2: koordinat mentah "-7.23136, 112.76195"
    if not _LOC_COORD_RE.match(s):
        return loc
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        return loc
    try:
        lat = float(parts[0]); lon = float(parts[1])
    except (ValueError, TypeError):
        return loc
    def _fmt(v):
        v = abs(v)
        if v == int(v):
            return str(int(v))
        return f"{v:.5f}".rstrip("0").rstrip(".")
    lat_d = "Lintang " + _fmt(lat)
    lon_d = "Bujur " + _fmt(lon)
    return f"({lat_d}, {lon_d})"

app.jinja_env.filters["format_location"] = _format_location


# ── Error Pages ───────────────────────────────────────────────────────────────────
@app.errorhandler(403)
def error_403(e):
    return render_template("errors/403.html"), 403


@app.errorhandler(404)
def error_404(e):
    return render_template("errors/404.html"), 404


@app.errorhandler(500)
def error_500(e):
    return render_template("errors/500.html"), 500


if __name__ == "__main__":
    init_db()
    seed_admin()
    print("=" * 55)
    print("  Sistem Absensi Face Recognition")
    print("  http://localhost:5000")
    print("  Health: http://localhost:5000/health")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5000,
            debug=os.getenv("FLASK_ENV") == "development",
            use_reloader=False)