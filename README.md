# Sistem Absensi Face Recognition

Aplikasi absensi karyawan berbasis wajah menggunakan **Flask + InsightFace (ArcFace) + MySQL**.

## Struktur Folder

```
FaceRecognize/
├── app.py                     # Entry point Flask (routing, auth, halaman)
├── face_engine.py             # Core ML: deteksi, embedding, registrasi, absensi
├── slip_gaji.py               # Generator slip gaji (LibreOffice headless)
├── slip_gaji_template.docx    # Template slip gaji
├── requirements.txt
├── .env                       # Konfigurasi lokal (tidak di-commit)
├── migrations/                # File SQL migrasi manual
├── static/
│   ├── assets/                # Logo & gambar
│   ├── css/                   # Stylesheet per halaman
│   ├── js/                    # Script per halaman
│   └── sound/                 # Efek suara absensi
├── templates/                 # Template Jinja2
│   └── admin/                 # Halaman admin
├── scripts/                   # Script utilitas lokal (tidak di-commit)
│   ├── table.py               # Inisialisasi tabel MySQL
│   ├── backup_db.py           # Backup MySQL (.sql.gz) ke data/backups/
│   ├── get.py / update.py / delete.py
│   └── debug_db.py, debug_login.py, dll.
└── data/                      # Data runtime (tidak di-commit)
    ├── logs/                  # system.log, absensi.log
    ├── uploads/izin/          # Bukti surat izin/sakit
    ├── backups/               # Hasil backup DB (14 terakhir)
    └── registered_faces/      # Foto referensi + embeddings.pkl
```

## Cara Menjalankan

1. Buat virtual environment & install dependency:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```
2. Salin `.env` berisi konfigurasi MySQL & Flask (lihat tabel di bawah).
3. Inisialisasi database (sekali saja):
   ```bash
   python scripts/table.py
   ```
4. Jalankan aplikasi:
   ```bash
   python app.py
   ```
   Buka `http://localhost:5000` — login default admin: `admin@local` / `admin123`.

> InsightFace otomatis mengunduh model `buffalo_l` (~300 MB) saat pertama kali dipakai.

## Fitur

| Halaman | Fungsi |
|---|---|
| Absensi | Absen masuk/pulang via kamera (HP/laptop) atau upload foto, auto-scan + beep, cek kualitas foto & liveness, validasi geofence multi-lokasi |
| Lokasi Kantor (Admin) | Kelola multi-lokasi geofence absensi (radius & status aktif per lokasi; fallback ke `OFFICE_*` bila kosong) |
| Dashboard | Ringkasan kehadiran, grafik, log aktivitas |
| Data Karyawan | Daftar, registrasi wajah (multi-foto), registrasi ulang wajah, import CSV, hapus karyawan |
| Shift & Grup Shift | Atur shift, shift harian, lembur, home early |
| Laporan | Laporan kehadiran, laporan gaji, export, potongan, bonus |
| Izin / Sakit | Pengajuan & persetujuan dengan bukti upload |
| Users | Manajemen akun admin/karyawan |
| Profil | Ganti password, logout semua perangkat |
| Lupa Password | Reset password via token sekali pakai (email SMTP atau log audit bila SMTP belum diset) |

## Konfigurasi `.env`

| Variabel | Keterangan |
|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | Koneksi MySQL |
| `SECRET_KEY` | Secret key Flask |
| `FLASK_ENV` | `development` untuk mode debug |
| `SIMILARITY_THRESH` | Ambang cosine similarity (default `0.40`) |
| `OFFICE_LAT`, `OFFICE_LON` | Koordinat kantor untuk geofence (kosong = nonaktif) |
| `OFFICE_RADIUS_M` | Radius maksimal absensi dalam meter (`0` = nonaktif) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM`, `SMTP_TLS` | Email lupa password (`SMTP_PORT` default `587`, port `465` = SSL, `SMTP_TLS=0` = tanpa STARTTLS). Bila `SMTP_HOST` kosong, tautan reset ditulis ke `data/logs/system.log` |
| `ABSEN_COOLDOWN_S` | Jeda minimal antar absensi sukses per karyawan (default `180` detik) |
| `LIVENESS_MIN_DIFF` | Ambang beda rata-rata frame 64x64 grayscale (0–255) agar wajah tidak dianggap foto statis (default `1.2`) |
| `REMINDER_MASUK`, `REMINDER_PULANG` | Jam notifikasi pengingat absen masuk/pulang (default `07:45` / `17:00`) |

## Backup Database

```bash
.venv\Scripts\python.exe scripts\backup_db.py
```

Menghasilkan `data/backups/absensi_YYYYMMDD_HHMMSS.sql.gz` dan menyimpan 14 backup terakhir.
Jadwalkan harian dengan Windows Task Scheduler, contoh perintah:

```bat
schtasks /Create /SC DAILY /ST 23:00 /TN "Backup Absensi" /TR "\"C:\path\ke\FaceRecognize\.venv\Scripts\python.exe\" \"C:\path\ke\FaceRecognize\scripts\backup_db.py\""
```

## Cara Kerja ML

1. Foto karyawan → InsightFace (RetinaFace) deteksi wajah → ArcFace ekstrak embedding 512-d → disimpan di `data/registered_faces/embeddings.pkl` beserta folder foto per karyawan.
2. Saat absensi: frame kamera → embedding baru → cosine similarity vs semua embedding terdaftar → skor ≥ `SIMILARITY_THRESH` = dikenali → catat absensi.
