-- =============================================
-- llm-ros2-mysql-robot · 数据库建表脚本
-- 使用方式：mysql -u root -p < sql/init_db.sql
-- =============================================

CREATE DATABASE IF NOT EXISTS llm_robot
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE llm_robot;

CREATE TABLE IF NOT EXISTS command_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    session_id VARCHAR(36) DEFAULT '' NOT NULL,
    user_command TEXT NOT NULL,
    raw_linear_vel DECIMAL(10,6) DEFAULT NULL,
    raw_angular_vel DECIMAL(10,6) DEFAULT NULL,
    safe_linear_vel DECIMAL(10,6) DEFAULT NULL,
    safe_angular_vel DECIMAL(10,6) DEFAULT NULL,
    context_input TEXT,
    action_sequence_id VARCHAR(36) DEFAULT '' NOT NULL,
    action_index INT DEFAULT 0,
    total_actions INT DEFAULT 1,
    INDEX idx_created_at (created_at),
    INDEX idx_session_id (session_id),
    INDEX idx_action_seq (action_sequence_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS anomaly_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(36) DEFAULT '' NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    robot_name VARCHAR(64) DEFAULT '',
    anomaly_type VARCHAR(64) NOT NULL,
    anomaly_value DECIMAL(10,6) DEFAULT NULL,
    current_x DECIMAL(10,6) DEFAULT NULL,
    current_y DECIMAL(10,6) DEFAULT NULL,
    current_vx DECIMAL(10,6) DEFAULT NULL,
    current_vz DECIMAL(10,6) DEFAULT NULL,
    INDEX idx_anomaly_time (created_at),
    INDEX idx_anomaly_type (anomaly_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
