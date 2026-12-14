-- Migration: tambah kolom bukti_file ke tabel izin_sakit (MySQL)
-- Jalankan di environment yang memiliki akses ke database:
--   mysql -h <host> -u <user> -p <dbname> < migrations/001_add_bukti_file_to_izin_sakit.sql
-- atau via Python:
--   python -c "import pymysql; conn=pymysql.connect(...); cur=conn.cursor(); cur.execute('ALTER TABLE izin_sakit ADD COLUMN bukti_file VARCHAR(255)'); conn.commit(); cur.close(); conn.close()"

ALTER TABLE izin_sakit ADD COLUMN bukti_file VARCHAR(255);
