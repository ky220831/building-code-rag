-- 建筑规范 RAG 后端 MySQL 建表脚本（与 src/db.py ORM 模型保持一致）
-- 如使用 SQLAlchemy init_db() 可自动建表；本脚本用于手动初始化库表与面试展示表结构设计。

CREATE DATABASE IF NOT EXISTS `building_code_rag`
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE `building_code_rag`;

-- 1. 规范文档元数据表：记录已入库的建筑规范 PDF/TXT 信息，避免重复建库
CREATE TABLE IF NOT EXISTS `documents` (
  `id` INT NOT NULL AUTO_INCREMENT COMMENT '主键 ID',
  `source_name` VARCHAR(255) NOT NULL COMMENT '规范文件名（如 GB_50016.txt）',
  `total_pages` INT NOT NULL DEFAULT 0 COMMENT '规范总页数',
  `chunk_count` INT NOT NULL DEFAULT 0 COMMENT '有效切片总数',
  `vector_backend` VARCHAR(32) NOT NULL DEFAULT 'numpy' COMMENT '向量存储后端（numpy / chroma）',
  `status` VARCHAR(32) NOT NULL DEFAULT 'indexed' COMMENT '入库状态（indexed / failed）',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '首次入库时间',
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '最近更新时间',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_documents_source_name` (`source_name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='建筑规范文档元数据表';

-- 2. 文档切片表：与向量库通过 source_name + chunk_id 关联，便于追溯与增量更新
CREATE TABLE IF NOT EXISTS `document_chunks` (
  `id` INT NOT NULL AUTO_INCREMENT COMMENT '主键 ID',
  `doc_id` INT NOT NULL COMMENT '关联 documents.id',
  `chunk_id` INT NOT NULL COMMENT '切片序号（与向量库/BM25 一致）',
  `source_name` VARCHAR(255) NOT NULL COMMENT '规范文件名',
  `start_page` INT NOT NULL DEFAULT 0 COMMENT '起始页码',
  `end_page` INT NOT NULL DEFAULT 0 COMMENT '结束页码',
  `text` TEXT NOT NULL COMMENT '切片正文文本',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_source_chunk` (`source_name`, `chunk_id`),
  KEY `idx_document_chunks_doc_id` (`doc_id`),
  CONSTRAINT `fk_document_chunks_doc_id`
    FOREIGN KEY (`doc_id`) REFERENCES `documents` (`id`)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='规范文本切片表';

-- 3. 问答日志与性能监控表：持久化用户提问、引用来源、检索耗时、TTFT 与反馈（用于 Bad Case 回收）
CREATE TABLE IF NOT EXISTS `qa_logs` (
  `id` INT NOT NULL AUTO_INCREMENT COMMENT '主键 ID',
  `query` TEXT NOT NULL COMMENT '用户提问内容',
  `source_filter` VARCHAR(255) DEFAULT NULL COMMENT '可选：限定的规范文件名',
  `answer` TEXT NOT NULL COMMENT '模型生成答案',
  `sources_json` JSON NOT NULL COMMENT '实际引用的出处列表 [{source, page}]',
  `hit_count` INT NOT NULL DEFAULT 0 COMMENT '命中并送入生成的有效切片数',
  `retrieval_ms` DOUBLE NOT NULL DEFAULT 0.0 COMMENT '混合检索+重排耗时（ms）',
  `ttft_ms` DOUBLE NOT NULL DEFAULT 0.0 COMMENT '流式首字延迟 TTFT（ms）',
  `total_ms` DOUBLE NOT NULL DEFAULT 0.0 COMMENT '端到端总耗时（ms）',
  `feedback` TINYINT NOT NULL DEFAULT 0 COMMENT '用户反馈：0=未评价，1=点赞，-1=点踩',
  `created_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '提问时间',
  PRIMARY KEY (`id`),
  KEY `idx_qa_logs_source_filter` (`source_filter`),
  KEY `idx_qa_logs_feedback` (`feedback`),
  KEY `idx_qa_logs_created_at` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='RAG 问答记录与耗时监控表';
