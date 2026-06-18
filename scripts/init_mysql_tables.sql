CREATE DATABASE IF NOT EXISTS `ai_chatkit_db`
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

USE `ai_chatkit_db`;

CREATE TABLE IF NOT EXISTS `department` (
    `id` INT NOT NULL AUTO_INCREMENT,
    `name` VARCHAR(255) NOT NULL,
    `parent_id` INT NOT NULL DEFAULT 0,
    `manager_id` INT NOT NULL DEFAULT 0,
    `create_time` DATETIME NULL DEFAULT CURRENT_TIMESTAMP,
    `edit_time` DATETIME NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    KEY `ix_department_id` (`id`),
    KEY `ix_department_name` (`name`),
    KEY `ix_department_parent_id` (`parent_id`),
    KEY `ix_department_manager_id` (`manager_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `employee` (
    `id` INT NOT NULL AUTO_INCREMENT,
    `name` VARCHAR(50) NOT NULL,
    `employee_no` VARCHAR(50) NOT NULL,
    `gender` VARCHAR(10) NOT NULL,
    `department_id` INT NOT NULL DEFAULT 0,
    `position` VARCHAR(50) NOT NULL,
    `phone` VARCHAR(11) NOT NULL,
    `email` VARCHAR(50) NOT NULL,
    `status` INT NOT NULL DEFAULT 0,
    `entry_date` VARCHAR(50) NOT NULL,
    `create_time` DATETIME NULL DEFAULT CURRENT_TIMESTAMP,
    `edit_time` DATETIME NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (`id`),
    KEY `ix_employee_id` (`id`),
    KEY `ix_employee_name` (`name`),
    KEY `ix_employee_employee_no` (`employee_no`),
    KEY `ix_employee_department_id` (`department_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO `department` (`id`, `name`, `parent_id`, `manager_id`) VALUES
    (1, '总经办', 0, 1),
    (2, '技术部', 1, 2),
    (3, '产品部', 1, 4),
    (4, '客户成功部', 1, 7)
ON DUPLICATE KEY UPDATE
    `name` = VALUES(`name`),
    `parent_id` = VALUES(`parent_id`),
    `manager_id` = VALUES(`manager_id`);

INSERT INTO `employee` (
    `id`,
    `name`,
    `employee_no`,
    `gender`,
    `department_id`,
    `position`,
    `phone`,
    `email`,
    `status`,
    `entry_date`
) VALUES
    (1, '林小满', 'EMP001', '2', 1, '总经理', '13800000001', 'lin.xiaoman@example.com', 2, '2021-03-15'),
    (2, '陈远航', 'EMP002', '1', 2, '技术负责人', '13800000002', 'chen.yuanhang@example.com', 2, '2021-06-01'),
    (3, '周知予', 'EMP003', '2', 2, '后端工程师', '13800000003', 'zhou.zhiyu@example.com', 2, '2022-02-18'),
    (4, '沈鹿鸣', 'EMP004', '1', 3, '产品经理', '13800000004', 'shen.luming@example.com', 2, '2022-08-08'),
    (5, '许安宁', 'EMP005', '2', 3, '交互设计师', '13800000005', 'xu.anning@example.com', 1, '2024-04-12'),
    (6, '赵景行', 'EMP006', '1', 2, '前端工程师', '13800000006', 'zhao.jingxing@example.com', 2, '2023-01-09'),
    (7, '苏晚晴', 'EMP007', '2', 4, '客户成功经理', '13800000007', 'su.wanqing@example.com', 2, '2022-11-21'),
    (8, '韩星野', 'EMP008', '1', 4, '实施顾问', '13800000008', 'han.xingye@example.com', 2, '2023-07-03')
ON DUPLICATE KEY UPDATE
    `name` = VALUES(`name`),
    `gender` = VALUES(`gender`),
    `department_id` = VALUES(`department_id`),
    `position` = VALUES(`position`),
    `phone` = VALUES(`phone`),
    `email` = VALUES(`email`),
    `status` = VALUES(`status`),
    `entry_date` = VALUES(`entry_date`);
