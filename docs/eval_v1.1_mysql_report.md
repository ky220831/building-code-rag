# v1.1 数据库持久化与全链路联调实测报告

- 测试版本：`v1.1`（`src/db.py` + `src/api.py` + `src/rag_pipeline.py` + `src/embed_chunks.py`）
- 联调环境：`VECTOR_BACKEND=chroma` + `FUSED_TOP_K=10` + `BAAI/bge-reranker-base` + `deepseek-chat` + SQLAlchemy（本地未启用 3306 MySQL 实例，使用 SQLite 文件库验证完整 ORM 建表、事务写入与查询统计逻辑）
- 鉴权配置：启用 `API_AUTH_TOKEN`（校验 `X-API-Key`）

## 1. 单元测试覆盖（59 / 59 通过）

执行 `python -m unittest discover -s tests -v`，**59 条测试用例全部通过**（耗时 1.773s），其中 `tests/test_mysql.py` 与 `tests/test_pipeline.py` 新增及覆盖了以下 `v1.1` 能力：

- `sync_chunks_to_db` 按规范名分组幂等写入 `documents` 与 `document_chunks`
- `QALog` 写入、分页、按 `source` / `feedback` 过滤、点赞/点踩/取消反馈统计
- 数据库不可用或未配置 `MYSQL_DSN` 时：`/health`、`/documents/meta`、`/history`、`/history/stats`、`/history/{id}/feedback` 返回 `503`，`/documents` 降级回退内存索引
- 写库异常容错（`qa_logs` 写入失败不中断 `/chat` 与 `/chat/stream` 主流程）
- `RAGPipeline.run_with_metrics` 命中数与分段耗时指标统计

## 2. 端到端全链路实测明细

### 2.1 文档切片入库与元数据接口

- 调用 `sync_chunks_to_db` 同步《民用建筑供暖通风与空气调节通用规范》（30 页，跳过第 3 页目录页后共 29 个非空 chunk）：
  - `documents` 入库结果：`total_pages=30`，`chunk_count=29`，`vector_backend="chroma"`，`status="indexed"`
  - `db.load_chunks(...)` 读回 29 条切片，与向量索引完全对齐
- 接口与鉴权检查：
  - `GET /health`：`200` `{"status": "ok", "database": "ok"}`
  - `GET /documents/meta`：无 `X-API-Key` 返回 `401`，携带有效密钥返回 `200` 及上述文档元数据

### 2.2 `/chat` 与 `/chat/stream` 自动落库实测（5 题）

| 序号 | 接口模式 | 题型 | 问题 | 状态码 | 返回页码 | 命中数 | 检索耗时 (ms) | TTFT (ms) | 总耗时 (ms) | 评估 |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `POST /chat` | 条文查询 | 3.1.1 内容是什么？ | 200 | [6] | 5 | 7350.1 | — | 9210.4 | 准确，已落库 |
| 2 | `POST /chat` | 表格数值 | 特殊洁净环境5级洁净度下0.5μm粒径的最大浓度限值是多少？ | 200 | [17] | 5 | 16710.2 | — | 17574.8 | 准确（3520 pc/m³），已落库 |
| 3 | `POST /chat` | 越界拒答 | 这个规范里，地下车库照明照度标准是多少勒克斯？ | 200 | [8, 10] | 5 | 11529.7 | — | 12280.6 | 准确拒答，0 幻觉 |
| 4 | `POST /chat/stream` | 表格数值 | 办公室每人所需最小新风量是多少？ | 200 | [6] | 5 | 8356.6 | 743.3 | 9343.2 | 准确（30 m³/(h·人)），已落库 |
| 5 | `POST /chat/stream` | 数值查询 | 严寒和寒冷地区锅炉或换热器台数最少几台？一台停运时剩余总供热量不应低于多少？ | 200 | [14] | 5 | 9366.1 | 608.6 | 10207.2 | 准确（2 台；70% / 65%），已落库 |

### 2.3 历史查询、反馈与统计接口验证

- `GET /history`：无密钥返回 `401`；携带密钥返回 `total=5`，5 条同步/流式记录的 `retrieval_ms`、`ttft_ms`、`total_ms`、`hit_count` 与实测一致。
- `POST /history/{log_id}/feedback`：提交点赞（`1`）和点踩（`-1`）均返回 `200`，不存在的 `log_id=99999` 返回 `404`。
- `GET /history?feedback=-1`：按点踩筛选返回 `total=1`。
- `GET /history/stats`：返回 `total_documents=1`、`total_questions=5`、`liked_count=1`、`disliked_count=1`、`avg_retrieval_ms=10662.5`、`avg_total_ms=11723.2`。
