CREATE DATABASE IF NOT EXISTS plant_disease_db
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE plant_disease_db;

CREATE TABLE IF NOT EXISTS prediction_history (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    crop VARCHAR(40) NOT NULL,
    predicted_class VARCHAR(120) NOT NULL,
    confidence DECIMAL(6,5) NOT NULL,
    is_healthy BOOLEAN NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_prediction_created_at (created_at),
    INDEX idx_prediction_crop (crop)
);
