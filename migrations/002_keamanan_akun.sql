-- Migration: keamanan akun (MySQL)
-- session_version: invalidasi sesi (logout semua perangkat / reset password)
-- password_reset: token lupa password sekali pakai

ALTER TABLE `user` ADD COLUMN session_version INT NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS password_reset (
    id         INT AUTO_INCREMENT PRIMARY KEY,
    user_id    INT NOT NULL,
    token_hash CHAR(64) NOT NULL,
    expires_at DATETIME NOT NULL,
    used_at    DATETIME NULL,
    dibuat     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_pr_token (token_hash),
    INDEX idx_pr_user (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
