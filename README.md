# Sistem Absensi Face Recognition

Aplikasi absensi karyawan berbasis pengenalan wajah menggunakan **Flask + InsightFace (ArcFace) + MySQL**.

## Struktur Folder

```
FaceRecognize/
├── app.py                     # Entry point Flask (routing, auth, API, halaman)
├── face_engine.py             # Core ML: deteksi, embedding, registrasi, absensi, liveness
├── slip_gaji.py               # Generator slip gaji (LibreOffice headless)
├── slip_gaji_template.docx    # Template slip gaji
├── requirements.txt
├── .env                       # Konfigurasi lokal
├── migrations/                # Migrasi SQL berurutan (001–007) + run.py
├── static/
│   ├── assets/                # Logo & gambar
│   ├── css/                   # Stylesheet per halaman
│   ├── js/                    # Script per halaman
│   └── sound/                 # Efek suara absensi
├── templates/                 # Template Jinja2
│   └── admin/                 # Halaman admin
├── scripts/                   # Utilitas lokal
│   ├── table.py               # Inisialisasi tabel MySQL
│   ├── backup_db.py           # Backup MySQL (.sql.gz) ke data/backups/
│   ├── restore_db.py          # Restore backup (.sql.gz) ke MySQL
│   ├── check_blink.py         # Uji liveness kedip mata
│   └── get.py / update.py / delete.py / debug_db.py / debug_login.py
└── data/                      # Data runtime lokal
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
2. Siapkan `.env` berisi konfigurasi MySQL & Flask (lihat tabel di bawah).
3. Inisialisasi database dan jalankan migrasi:
   ```bash
   python scripts/table.py
   python migrations/run.py
   ```
4. Jalankan aplikasi:
   ```bash
   python app.py
   ```
   Buka `http://localhost:5000`, lalu login memakai akun admin. Ganti password admin setelah login pertama.

> InsightFace otomatis mengunduh model `buffalo_l` (~300 MB) saat pertama kali dipakai.

## Fitur

| Halaman | Fungsi |
|---|---|
| Absensi | Absen masuk/pulang via kamera langsung dengan deteksi kedip mata (liveness), auto-scan + beep, cek kualitas foto, validasi shift & geofence multi-lokasi |
| Lokasi Kantor (Admin) | Kelola multi-lokasi geofence absensi (radius & status aktif per lokasi; fallback ke `OFFICE_*` bila kosong) |
| Dashboard | Ringkasan kehadiran realtime, tren, izin menunggu persetujuan, log aktivitas |
| Data Karyawan | Daftar, registrasi wajah (multi-foto), registrasi ulang wajah, import CSV, hapus karyawan |
| Shift & Grup Shift | Atur shift, shift harian, pola grup shift, lembur, home early |
| Tren & Disiplin | Analisis tren kehadiran, peringkat disiplin, dan anomali |
| Laporan | Laporan kehadiran, laporan gaji, slip PDF, export CSV, potongan, bonus |
| Izin / Sakit | Pengajuan dengan bukti upload, persetujuan/tolak admin, saldo cuti otomatis untuk izin, notifikasi |
| Koreksi Absensi | Pengajuan koreksi absensi dan proses persetujuan |
| Notifikasi | Notifikasi dalam aplikasi dan pengingat absen terjadwal |
| Users | Manajemen akun admin/karyawan |
| Profil | Ganti password, logout semua perangkat |
| Lupa Password | Reset password via token sekali pakai dengan email SMTP (opsional) |
| PWA | Dapat dipasang di perangkat |

## Konfigurasi `.env`

| Variabel | Keterangan |
|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | Koneksi MySQL |
| `SECRET_KEY` | Secret key Flask (wajib diisi; string acak panjang) |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | Akun admin awal saat seeding (opsional; bila `ADMIN_PASSWORD` kosong, password acak dicetak sekali di konsol) |
| `FLASK_ENV` | `development` untuk mode debug |
| `SIMILARITY_THRESH` | Ambang cosine similarity (default `0.40`) |
| `OFFICE_LAT`, `OFFICE_LON` | Koordinat kantor untuk geofence (kosong = nonaktif) |
| `OFFICE_RADIUS_M` | Radius maksimal absensi dalam meter (`0` = nonaktif) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM`, `SMTP_TLS` | Email lupa password (`SMTP_PORT` default `587`, port `465` = SSL, `SMTP_TLS=0` = tanpa STARTTLS) |
| `ABSEN_COOLDOWN_S` | Jeda minimal antar absensi sukses per karyawan (default `180` detik) |
| `LIVENESS_EAR_OPEN` | Ambang minimal Eye Aspect Ratio mata terbuka (default `0.20`) |
| `LIVENESS_EAR_DROP` | Rasio penurunan EAR minimal saat berkedip (default `0.70`) |
| `LIVENESS_EAR_CLOSED_MAX` | Ambang maksimal EAR mata tertutup (default `0.18`) |
| `LIVENESS_MAX_FRAMES` | Jumlah frame burst maksimal yang dianalisis (default `10`) |
| `LIVENESS_ALLOW_UPLOAD` | `0` (default) menolak absensi upload foto; `1` mengizinkan mode upload dengan verifikasi tambahan |
| `LIVENESS_MIN_DIFF` | Ambang beda rata-rata frame 64x64 grayscale untuk preview/upload (0–255, default `1.2`) |
| `REMINDER_MASUK`, `REMINDER_PULANG` | Jam notifikasi pengingat absen masuk/pulang (default `07:45` / `17:00`) |

## Backup & Restore Database

```bash
.venv\Scripts\python.exe scripts\backup_db.py
```

Menghasilkan `data/backups/absensi_YYYYMMDD_HHMMSS.sql.gz` dan menyimpan 14 backup terakhir.
Restore (uji dulu tanpa `--apply`, lalu jalankan dengan `--apply`):

```bash
.venv\Scripts\python.exe scripts\restore_db.py data\backups\absensi_YYYYMMDD_HHMMSS.sql.gz
.venv\Scripts\python.exe scripts\restore_db.py data\backups\absensi_YYYYMMDD_HHMMSS.sql.gz --apply
```

Jadwalkan backup harian dengan Windows Task Scheduler, contoh perintah:

```bat
schtasks /Create /SC DAILY /ST 23:00 /TN "Backup Absensi" /TR "\"C:\path\ke\FaceRecognize\.venv\Scripts\python.exe\" \"C:\path\ke\FaceRecognize\scripts\backup_db.py\""
```

## Cara Kerja ML

1. Foto karyawan → InsightFace (RetinaFace) deteksi wajah → ArcFace ekstrak embedding 512-d → disimpan di `data/registered_faces/embeddings.pkl` beserta folder foto per karyawan.
2. Saat absensi via kamera: beberapa frame diambil berurutan → Eye Aspect Ratio tiap frame dianalisis untuk memastikan mata terbuka lalu berkedip (liveness) → bila lolos, embedding dibandingkan dengan cosine similarity terhadap semua embedding terdaftar → skor ≥ `SIMILARITY_THRESH` = dikenali → catat absensi.
3. Mode upload foto dinonaktifkan secara default; absensi wajah menggunakan kamera langsung.
