ALTER TABLE izin_sakit
  ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'approved',
  ADD COLUMN catatan_admin TEXT NULL,
  ADD COLUMN diproses_oleh INT NULL,
  ADD COLUMN diproses TIMESTAMP NULL,
  ADD INDEX idx_izin_sakit_status (status);
