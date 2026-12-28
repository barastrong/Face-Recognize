import os, base64, io, json, re, time, csv
from collections import defaultdict, deque
from datetime import date, timedelta, datetime
from functools import wraps
import socket
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from flask import (Flask, render_template, request, redirect,
                   url_for, session, jsonify, flash, send_file, abort)
from werkzeug.security import check_password_hash
from dotenv import load_dotenv
import pandas as pd
from slip_gaji import build_slip_gaji_pdf

from face_engine import (
    FaceEngine, init_db, test_connection, seed_admin,
    catat_absensi, get_absensi_hari_ini, get_absensi_range,
    get_karyawan_list, get_user_by_email, get_user_by_id,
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
    get_tanggal_data_terawal,
    get_divisi_list, tambah_divisi, edit_divisi, hapus_divisi,
    get_bonus_list, upsert_bonus, hapus_bonus,
    get_absensi_by_id, edit_absensi, hapus_absensi,
    get_shift_karyawan_tanggal, assign_shift, hapus_shift_karyawan,
    get_grup_shift_list, get_grup_shift_detail, tambah_grup_shift, hapus_grup_shift,
    set_pola_grup_shift, set_anggota_grup_shift, hapus_anggota_grup_shift,
    get_jadwal_grup_4minggu,
    haversine_m, get_geofence_config,
)

load_dotenv()

# ponytail: limiter in-memory per-proses; ganti Redis/flask-limiter kalau multi-worker
_RATE_HITS = defaultdict(deque)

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
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-ganti-ini")

engine = FaceEngine()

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
        user = get_user_by_email(email)
        if user and check_password_hash(user["password"], password):
            fails.clear()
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

@app.route("/profile")
def profile():
    return {
        "username": session.get("username"),
        "email": session.get("email"),
        "role": session.get("role"),
        "is_login": session.get("is_login"),
        "ipv4_address": session.get("address")
    }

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

    result       = engine.recognize(img_bgr)
    out_bgr      = engine.draw_result(img_bgr, result)
    face_b64     = bgr_to_b64(out_bgr)
    absen_result = {"success": False, "msg": "Wajah tidak dikenali"}

    geo_msg = None
    if result["recognized"] and tipe != "__preview__":
        geo = get_geofence_config()
        if geo:
            coords = data.get("coords") or {}
            try:
                lat, lon = float(coords["lat"]), float(coords["lon"])
            except (KeyError, TypeError, ValueError):
                lat = lon = None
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
        if geo_msg:
            absen_result = {"success": False, "msg": geo_msg}
        else:
            absen_result = catat_absensi(
                result["nip"], result["nama"], tipe,
                result["confidence"], location, shift_id
            )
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
    })

@app.route("/api/absensi-hari-ini")
def api_absensi_hari_ini():
    return jsonify(get_absensi_hari_ini())


@app.route("/riwayat")
@login_required
def riwayat_absensi():
    nip = session.get("nip")
    karyawan_id = None
    if nip:
        # nip di session bisa berupa karyawan_id (integer string) atau NIP string
        # cari karyawan_id dari DB berdasarkan NIP
        from face_engine import get_db_connection
        try:
            conn = get_db_connection()
            cur  = conn.cursor()
            cur.execute("SELECT id FROM karyawan WHERE nip = %s LIMIT 1", (nip,))
            row = cur.fetchone()
            if not row:
                # fallback: nip mungkin langsung karyawan_id integer
                try: karyawan_id = int(nip)
                except: pass
            else:
                karyawan_id = row[0]
            cur.close(); conn.close()
        except Exception:
            pass
    riwayat = get_absensi_karyawan(karyawan_id) if karyawan_id else []
    return render_template("riwayat.html", riwayat=riwayat, karyawan_id=karyawan_id)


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

    # Data 7 hari terakhir untuk grafik
    import json as _json
    labels_7 = []
    data_masuk_7 = []
    data_izin_7  = []
    for i in range(6, -1, -1):
        d = date.today() - timedelta(days=i)
        rows = get_absensi_range(d.isoformat(), d.isoformat())
        labels_7.append(d.strftime('%d/%m'))
        data_masuk_7.append(len(rows))
        izin = get_izin_sakit_list(tgl_awal=d.isoformat(), tgl_akhir=d.isoformat())
        data_izin_7.append(len(izin))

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

    return render_template("admin/admin_dashboard.html",
        absensi=absensi_hari_ini, karyawan=karyawan,
        n_masuk=n_masuk, n_pulang=n_pulang, total_karyawan=len(karyawan),
        ot_pending=ot_pending, he_pending=he_pending,
        chart_labels=_json.dumps(labels_7),
        chart_masuk=_json.dumps(data_masuk_7),
        chart_izin=_json.dumps(data_izin_7),
        chart_divisi_labels=_json.dumps(list(divisi_count.keys())),
        chart_divisi_data=_json.dumps(list(divisi_count.values())),
    )

@app.route("/admin/karyawan")
@admin_required
def admin_karyawan():
    return render_template("admin/admin_karyawan.html",
        karyawan=get_karyawan_list(), divisi=get_divisi_list())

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
    reader = csv.DictReader(io.StringIO(text))
    headers = {(h or "").strip().lower(): h for h in (reader.fieldnames or [])}
    if not {"nama", "nip", "divisi"} <= set(headers):
        flash("Header CSV harus: nama, nip, divisi.", "danger")
        return redirect(url_for("admin_karyawan"))
    divisi_map = {(d["nama"] or "").strip().lower(): d["id"] for d in get_divisi_list()}
    conn = get_db_connection()
    cur = conn.cursor()
    inserted = skipped = 0
    errors = []
    for line_no, row in enumerate(reader, start=2):
        nama = (row.get(headers["nama"]) or "").strip()
        nip = (row.get(headers["nip"]) or "").strip()
        div = (row.get(headers["divisi"]) or "").strip()
        if not nama and not nip and not div:
            continue
        if not nama:
            errors.append(f"Baris {line_no}: nama kosong")
            continue
        if nip:
            cur.execute("SELECT id FROM karyawan WHERE nip = %s LIMIT 1", (nip,))
            if cur.fetchone():
                skipped += 1
                continue
        div_id = None
        if div:
            div_id = divisi_map.get(div.lower())
            if not div_id:
                errors.append(f"Baris {line_no}: divisi '{div}' tidak ditemukan")
                continue
        cur.execute(
            "INSERT INTO karyawan (nama, nip, divisi_id, foto_urls) VALUES (%s, %s, %s, %s)",
            (nama, nip or None, div_id, "[]")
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
        msg += " " + "; ".join(errors[:10])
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

    return render_template("admin/admin_laporan.html",
        data=data, tgl_awal=tgl_awal, tgl_akhir=tgl_akhir,
        nama_filter=request.args.get("nama", ""),
        status_filter=status_filter,
        karyawan=get_karyawan_list(),
        shifts=get_shift_list(),
        n_tepat=n_tepat, n_lambat=n_lambat, n_anomali=n_anomali,
        n_pulang=n_pulang, n_lupa=n_lupa)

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


# ── Admin Izin Sakit ───────────────────────────────────────────────────────────────
@app.route('/admin/izin-sakit')
@admin_required
def admin_izin_sakit():
    tgl_awal  = request.args.get('dari',   (date.today() - timedelta(days=30)).isoformat())
    tgl_akhir = request.args.get('sampai', date.today().isoformat())
    data = get_izin_sakit_list(tgl_awal=tgl_awal, tgl_akhir=tgl_akhir)
    return render_template('admin/admin_izin_sakit.html',
        data=data, karyawan=get_karyawan_list(),
        tgl_awal=tgl_awal, tgl_akhir=tgl_akhir)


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
    r = tambah_izin_sakit(karyawan_id, tanggal, jenis, keterangan)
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

    flash('Pengajuan izin/sakit berhasil diteruskan.', 'success')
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
    return render_template('dashboard.html',
        semua_jadwal=semua_jadwal,
        periode=periode,
        all_shifts=get_shift_list()
    )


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


if __name__ == "__main__":
    init_db()
    seed_admin()
    print("=" * 55)
    print("  Sistem Absensi Face Recognition")
    print("  http://localhost:5000")
    print("  Health: http://localhost:5000/health")
    print("  Login: admin@local / admin123")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5000,
            debug=os.getenv("FLASK_ENV") == "development",
            use_reloader=False)