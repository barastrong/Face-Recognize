-- Migration: pengajuan koreksi absensi oleh karyawan + approval admin (MySQL)

CREATE TABLE IF NOT EXISTS koreksi_absensi (
    id             INT AUTO_INCREMENT PRIMARY KEY,
    absensi_id     INT NOT NULL,
    karyawan_id    INT NOT NULL,
    tanggal        DATE NOT NULL,
    check_in_baru  TIME NULL,
    check_out_baru TIME NULL,
    alasan         TEXT NOT NULL,
    status         VARCHAR(20) NOT NULL DEFAULT 'pending',
    diajukan_oleh  INT NULL,
    diproses_oleh  INT NULL,
    catatan_admin  TEXT NULL,
    dibuat         TIMESTAMP NOT NULL DEFAULT NOW(),
    diproses       TIMESTAMP NULL,
    INDEX idx_koreksi_status (status),
    INDEX idx_koreksi_karyawan (karyawan_id),
    CONSTRAINT fk_koreksi_absensi FOREIGN KEY (absensi_id) REFERENCES absensi(id) ON DELETE CASCADE,
    CONSTRAINT fk_koreksi_karyawan FOREIGN KEY (karyawan_id) REFERENCES karyawan(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
