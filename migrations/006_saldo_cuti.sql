-- Migration: saldo cuti per karyawan (MySQL)

CREATE TABLE IF NOT EXISTS saldo_cuti (
    karyawan_id INT NOT NULL PRIMARY KEY,
    jatah_cuti  INT NOT NULL DEFAULT 12,
    terpakai    INT NOT NULL DEFAULT 0,
    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_saldo_cuti_karyawan FOREIGN KEY (karyawan_id) REFERENCES karyawan(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
