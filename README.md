# building-code-rag

[![Unit Tests](https://github.com/ky220831/building-code-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ky220831/building-code-rag/actions/workflows/ci.yml)

面向建筑与技术标准 PDF 的检索增强问答（RAG）后端服务与智能体底座。把多书 PDF 解析、分块、向量/BM25 混合检索、RRF 融合、CrossEncoder 重排、MySQL 持久化、Function Calling Agent 以及 Dify 外部知识库/工作流串成了可运行的 FastAPI 服务，返回答案的同时附带精确规范来源与页码。

## 在线编排演示（Dify Cloud + 自研混合检索后端）

![Dify Chatflow 实测演示](dify/dify_chatflow_demo.jpg)

> 上图实测：Dify Cloud Chatflow 通过 `HTTP 请求` 节点（`POST /dify/retrieval` + `Bearer` 鉴权 + `knowledge_id` ACL 权限校验）调用本地 4 本国标混合检索服务（`167` 条切片），精确答出 `GB/Z 295.2—2026` 条文要点并标注第 14–15 页来源。

## 流程概览

离线建库：

```text
多本 PDF (data/raw) -> ingest_all.py (全局递增 chunk_id) -> all_codes.chunks.jsonl
                                                               ├─> Chroma / NPZ 向量存储
                                                               ├─> MySQL (documents + document_chunks)
                                                               └─> 启动时构建内存 BM25 索引
```

在线查询：

```text
POST /chat | /chat/stream | /dify/retrieval | /agent/chat
  -> 鉴权 (X-API-Key / Bearer) & 知识库 ACL 权限校验
  -> HybridSearch (Vector + BM25 -> RRF -> CrossEncoder Rerank)
  -> 过滤无效/空结果（未命中时不调用 LLM）
  -> GenerationService / Agent Tool Calling -> 裁剪 [资料N] 引用来源
  -> BackgroundTasks 异步写入 MySQL qa_logs（带降级容错，不阻塞返回）
```

## 目录结构

```text
building-code-rag/
├── .github/workflows/
│   └── ci.yml                # GitHub Actions 离线单元测试 CI
├── data/
│   ├── raw/                  # 放原始 PDF（已加入 .gitignore）
│   └── processed/            # 放解析文本、chunks.jsonl、embeddings.npz、chroma_db
├── docs/
│   ├── eval_retrieval_report.md
│   └── eval_baseline_10cases.md
├── eval/
│   ├── questions.json        # 40 题全规范离线检索评测集
│   └── eval_retrieval.py     # 检索策略离线对比脚本
├── src/
│   ├── config.py             # 环境变量与检索参数配置
│   ├── common.py             # chunks 读取与 chunk_id 回填
│   ├── pdf_parser.py         # PyMuPDF 文本提取（按页）
│   ├── text_splitter.py      # 滑动窗口分块、目录页跳过并保留起止页码
│   ├── embed_chunks.py       # 批量生成向量并写入 npz 或 Chroma
│   ├── vector_retriever.py   # BaseVectorRetriever 接口、NumPy 与 Chroma 实现
│   ├── bm25_retriever.py     # jieba 分词 + BM25 召回
│   ├── rrf_fusion.py         # Reciprocal Rank Fusion 融合
│   ├── reranker.py           # CrossEncoder 重排
│   ├── hybrid_search.py      # 混合检索入口
│   ├── generation.py         # Prompt 构造与 LLM 同步/流式调用
│   ├── rag_pipeline.py       # 检索与生成编排、引用过滤与耗时日志
│   ├── db.py                 # SQLAlchemy 2.0 ORM（documents/document_chunks/qa_logs）与连接池
│   ├── dify_adapter.py       # Dify 外部知识库协议适配、Sigmoid 分数归一化与 ACL 权限管控
│   ├── agent.py              # 多轮问句改写与 OpenAI Function Calling 工具调度
│   ├── ingest_all.py         # 多本 PDF 一键解析、全局分块、向量与数据库同步
│   └── api.py                # FastAPI 路由、SSE 流式接口、Swagger 鉴权与异步日志落库
├── dify/                     # Dify Chatflow DSL (0.7.0)、接入指南与实测截图
├── sql/                      # MySQL 8.0 建表 DDL (schema.sql)
├── tests/                    # 62 条离线单元测试（不依赖外部模型、API 和 MySQL）
├── Dockerfile
├── docker-compose.yml        # FastAPI + MySQL 8.0 容器编排
├── .env.example
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

Windows PowerShell（也可用 `python -m venv .venv` + `pip`）：

```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### 2. 配置环境变量

```powershell
Copy-Item .env.example .env
```

在 `.env` 中填入有效的 `DEEPSEEK_API_KEY`（或其它兼容 OpenAI 协议的 `LLM_BASE_URL` / `LLM_MODEL`），并把 `CHUNKS_PATH` 和 `EMBEDDINGS_PATH` 指向你生成的语料文件。模型下载慢时可先设置镜像：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
```

### 3. 构建本地知识库

支持多本 PDF 一键建库（自动分配全局不重复 `chunk_id` 并同步写入 Chroma 与 MySQL）：

```powershell
python -m src.ingest_all --raw-dir data/raw --processed-dir data/processed --backend chroma --reset
```

也可按单本分步执行：

```powershell
python -m src.pdf_parser "data/raw/your-code.pdf"
python -m src.text_splitter "data/processed/your-code.txt" --chunk-size 800 --overlap 100
python -m src.embed_chunks --chunks "data/processed/your-code.chunks.jsonl" --output "data/processed/your-code.embeddings.npz"
```

完成后更新 `.env` 中的 `CHUNKS_PATH` 和 `EMBEDDINGS_PATH`。

说明：`embeddings.npz` 同时保存 `embeddings` 和 `chunk_ids`，重新分块后需要重新跑一次 `embed_chunks`；空白 chunk 不会进入索引，因此检索回填严格按 `chunk_id` 映射，不依赖数组下标。

### 4. 调试检索与启动服务

命令行单独验证混合检索：

```powershell
python -m src.hybrid_search "防火分区的设置要求"
python -m src.hybrid_search "防火分区的设置要求" --no-reranker
```

启动 FastAPI：

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

访问 `http://127.0.0.1:8000/docs` 可直接调试接口。

## 接口说明

- `GET /health`：检查 Pipeline 与数据库连接状态
- `GET /documents` / `GET /documents/meta`：列出已入库规范文件名及页数、切片数元数据
- `POST /chat`：传入 `{"query": "...", "source": "可选规范名"}`，返回答案与实际被引用的来源页码，并异步写入 `qa_logs`
- `POST /chat/stream`：SSE 流式问答，依次推送 `delta`、`sources`、`done`（含检索耗时与首字延迟 `ttft_ms`）事件
- `POST /dify/retrieval`（别名 `/retrieval`）：Dify 外部知识库接口（支持 `Bearer` 鉴权与 `KNOWLEDGE_ACL_JSON` 权限管控）
- `POST /agent/chat`：多轮对话指代改写 + OpenAI Function Calling 工具调度接口
- `GET /history`、`POST /history/{log_id}/feedback`、`GET /history/stats`：问答历史分页查询、点赞/点踩 Bad Case 回收与指标统计

返回示例：

```json
{
  "answer": "根据检索资料……[资料1]",
  "sources": [
    {
      "source": "GB_50016.txt",
      "page": 12
    }
  ]
}
```

## 运行测试

单元测试使用 mock 数据、内存 SQLite 与临时样本，覆盖 PDF 解析、分块、多书建库、BM25、NumPy/Chroma 向量检索、RRF、Reranker、HybridSearch、Pipeline、Generation、MySQL ORM/CRUD、Dify 外部知识库/ACL、多轮 Agent、Eval 指标与 FastAPI 接口/鉴权（共 **62** 条，无需下载模型、配置 API Key 或启动 MySQL）：

```powershell
python -m unittest discover -s tests -v
```

## 离线检索评测与实测结果

在真实规范《民用建筑供暖通风与空气调节通用规范》**40 题**全章节离线对照评测集（覆盖第 1~5 章、附录 A、多张表格及口语改写难例；Chroma 后端 + `source` 元数据过滤，CPU 环境）上的实测结果（完整报告见 `docs/eval_retrieval_report.md`）：

| 检索策略 | 评测题数 | Hit@1 | Hit@5 | MRR@5 | 平均耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Vector Only (chroma) | 40 | 45.0% | 75.0% | 0.557 | 85.6 |
| BM25 Only | 40 | 92.5% | 100.0% | 0.951 | 1.4 |
| Hybrid (Vector+BM25+RRF, 无重排) | 40 | 57.5% | 95.0% | 0.740 | 114.1 |
| Hybrid + Rerank (FUSED_TOP_K=10) | 40 | 95.0% | 100.0% | 0.971 | 11213.1 |
| Hybrid + Rerank (FUSED_TOP_K=20) | 40 | 95.0% | 97.5% | 0.958 | 24081.0 |

主要结论：
- **`Hybrid + Rerank (FUSED_TOP_K=10)` 综合表现最优**：40 题 Hit@1 **95.0%**、Hit@5 **100.0%**、MRR@5 **0.971**；将重排候选数 `FUSED_TOP_K` 由 20 调优至 10，CPU 平均耗时下降 **53.4%**（24.1s → 11.2s），同时减少低相关候选干扰，Hit@5 由 97.5% 提升至 100.0%。
- **纯向量（45.0%）与未重排 RRF（57.5%）低于纯 BM25（92.5%）的原因**：
  - `paraphrase-multilingual-MiniLM-L12-v2` 属于偏早的轻量多语言通用模型，对中文国标专业术语表征较弱；
  - 当前 40 题评测集多数问题仍包含条文编号或规范原词（如 `3.1.1`、`最小新风量`、`燃气红外辐射`），字面匹配的 BM25 天然接近满分，口语同义改写题占比偏低；
  - RRF 采用 1:1 等权融合，把 92.5% 的强召回与 45.0% 的弱召回直接等权相加，容易把无关片段顶到前面，因此需要 CrossEncoder 重排兜底。
- **20 题端到端问答实测**（含原 10 题优化前后对比 + 10 题全章节与越界拒答测试，明细见 `docs/eval_baseline_10cases.md`）：**0/20 幻觉**、**19/20 准确回答或正确拒答**（另定位 1 例跨页表格表头断行 Bad Case，模型保守拒答未猜测）；目录页跳过与引用裁剪使事实题返回页码收敛至单一精确页码；`POST /chat/stream` 实测 LLM 首字延迟（TTFT）平均 **397.5 ms**（约 0.4s），`X-API-Key` 鉴权（401/200）验证通过。

运行评测命令（不消耗 LLM API Token）：

```powershell
python -m eval.eval_retrieval --questions eval/questions.json --backend chroma
```

## Docker 部署与接口鉴权

```powershell
docker build -t building-code-rag .
docker run --rm -p 8000:8000 --env-file .env -v "${PWD}/data:/app/data" building-code-rag
```

如需保护线上接口，在 `.env` 设置 `API_AUTH_TOKEN=<你的密钥>` 后，调用 `/chat`、`/chat/stream`、`/documents` 需在请求头携带 `X-API-Key: <你的密钥>`（`/health` 保持开放供健康检查使用）。

## 关于向量存储

支持两种向量后端，通过 `.env` 中的 `VECTOR_BACKEND` 切换：

- `numpy`（默认）：读取本地 `.npz` 内存检索，零外部库依赖，中小规模规范文档延迟在毫秒级。
- `chroma`：基于 `ChromaVectorRetriever` 本地持久化存储（`CHROMA_PERSIST_DIR`），支持增量 `upsert` 和按 `source` 规范文件名过滤。

切换为 Chroma 建库与检索示例：

```powershell
python -m src.embed_chunks --chunks "data/processed/your-code.chunks.jsonl" --backend chroma
python -m src.hybrid_search "防火分区的设置要求" --backend chroma --source "your-code.txt"
```

## 当前边界与后续计划

- 已完成：文本型 PDF 解析、分块、向量 + BM25 混合召回、RRF 融合、CrossEncoder 重排、FastAPI 封装、基础单元测试。
- 待补充（后续迭代）：
  - [x] 接入 Chroma 本地持久化向量库作为可选后端，支持 `upsert` 增量更新与按规范文件名（`source`）过滤
  - [x] 新增 `POST /chat/stream` SSE 流式输出、分段耗时日志（`retrieval_ms` / `ttft_ms` / `total_ms`）、按 `[资料N]` 过滤引用来源及目录页自动跳过
  - [x] 新增离线检索评测脚本 `eval/eval_retrieval.py`（自动对比 Vector / BM25 / Hybrid / Rerank Top-10 & Top-20 的 Hit@1、Hit@5、MRR@5 与平均耗时）
  - [x] 补充 `Dockerfile` / `.dockerignore` 与可选 `X-API-Key` 接口鉴权（`API_AUTH_TOKEN`）
  - [x] 接入 MySQL（SQLAlchemy + PyMySQL）实现文档元数据（`documents`）、切片（`document_chunks`）与问答耗时/反馈日志（`qa_logs`）持久化，并新增 `/documents/meta`、`/history`、`/history/{id}/feedback`、`/history/stats` 接口
  - [x] 新增 **Dify 外部知识库 API**（`POST /dify/retrieval`、`POST /retrieval`）、知识库 ACL 权限管控（`KNOWLEDGE_ACL_JSON`）、**多轮对话改写 + Function Calling Agent 接口**（`POST /agent/chat`）以及可直接导入的 Dify Chatflow DSL（`dify/building_code_rag_chatflow.yml`）
  - [ ] 扫描件 PDF 的 OCR 预处理

## MySQL 持久化说明

本版本采用 **向量库（Chroma/NPZ）+ 关系型数据库（MySQL）分工存储**：向量检索与内存 BM25 负责毫秒级召回，MySQL 负责规范文档元数据、切片与问答记录持久化。

### 1. 初始化数据库

建表 DDL 位于 `sql/schema.sql`，可手动执行或由应用启动时自动 `create_all` 创建：

- `documents`：规范文件名（唯一索引）、总页数、切片数量、向量后端、入库状态
- `document_chunks`：与向量库通过 `source_name + chunk_id` 关联的切片正文与页码
- `qa_logs`：用户问题、规范过滤条件、回答、引用出处 JSON、命中切片数、`retrieval_ms` / `ttft_ms` / `total_ms` 耗时、用户反馈（`1` 点赞 / `-1` 点踩）

在 `.env` 中配置 `MYSQL_DSN`（留空则自动退化为无数据库模式）：

```dotenv
MYSQL_DSN=mysql+pymysql://root:123456@127.0.0.1:3306/building_code_rag?charset=utf8mb4
```

也可以直接使用 Docker Compose 一键启动 MySQL 8.0 与 FastAPI：

```powershell
docker compose up -d --build
```

### 2. 新增接口

- `GET /documents/meta`：查询 MySQL 中已入库规范的页数、切片数与更新时间
- `GET /history?page=1&size=20&source=...&feedback=...`：分页查询历史问答与耗时记录
- `POST /history/{log_id}/feedback`：提交点赞（`1`）/ 点踩（`-1`）/ 取消（`0`），用于收集 Bad Case
- `GET /history/stats`：汇总文档数、问答总数、点赞/点踩数与平均检索/总耗时

## Dify 外部知识库与 Agent 编排说明（v1.2）

详见 [dify/README.md](dify/README.md)，支持三种联动模式：

1. **Dify 外部知识库接口**：`POST /dify/retrieval`（或 `POST /retrieval`），兼容 Dify 官方 `Authorization: Bearer <token>` 鉴权、`score_threshold` 归一化过滤（`0~1`），并支持通过 `.env` 中的 `KNOWLEDGE_ACL_JSON` 按 `knowledge_id` 管控可检索的规范权限范围（未授权返回 `403`）。
2. **多轮对话 + Function Calling Agent**：`POST /agent/chat`（[src/agent.py](src/agent.py)），支持结合 `history` 做指代改写，并自动调度 `search_building_code`、`list_documents`、`get_qa_statistics` 工具，结果同步异步落库 `qa_logs`。
3. **开箱即用 Dify Chatflow DSL**：`dify/building_code_rag_chatflow.yml`（Dify Cloud 0.7.0 实测导出）可直接导入 Dify 工作室，串起「用户输入 -> HTTP 调用 `/dify/retrieval` 混合检索 -> LLM 溯源作答」。
