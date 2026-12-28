-- Migration: multi-lokasi kantor untuk geofence (MySQL)
-- Bila ada lokasi aktif, /api/absen memakai lokasi terdekat; bila kosong, fallback ke OFFICE_* di .env.

CREATE TABLE IF NOT EXISTS lokasi_kantor (
    id       INT AUTO_INCREMENT PRIMARY KEY,
    nama     VARCHAR(150) NOT NULL,
    lat      DOUBLE NOT NULL,
    lon      DOUBLE NOT NULL,
    radius_m INT NOT NULL DEFAULT 100,
    aktif    TINYINT(1) NOT NULL DEFAULT 1,
    dibuat   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
