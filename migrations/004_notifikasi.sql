-- Migration: notifikasi in-app per user (MySQL)

CREATE TABLE IF NOT EXISTS notifikasi (
    id      INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    judul   VARCHAR(150) NOT NULL,
    pesan   TEXT,
    link    VARCHAR(255),
    dibaca  TINYINT(1) NOT NULL DEFAULT 0,
    dibuat  TIMESTAMP NOT NULL DEFAULT NOW(),
    INDEX idx_notif_user (user_id, dibaca),
    CONSTRAINT fk_notif_user FOREIGN KEY (user_id) REFERENCES `user`(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
