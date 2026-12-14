# Dify 接入指南（自研 RAG + MySQL 底座 + Dify 编排）

本项目采用 **「Dify 负责前端对话、多轮改写与工作流路由 + 自研 FastAPI/MySQL 负责高精度混合检索与日志持久化」** 的解耦架构，同时支持两种接入方式：

---

## 方式一：将本服务接入 Dify「外部知识库」（推荐，最原生）

1. 启动本后端服务：
   ```powershell
   uvicorn src.api:app --host 0.0.0.0 --port 8000
   ```
2. 在 Dify 控制台进入 **知识库 -> 外部知识库 API -> 添加外部知识库 API**：
   - **名称**：`BuildingCode-Hybrid-RAG`
   - **API Endpoint**：`http://host.docker.internal:8000/dify`（若 Dify 与本服务在同一宿主机本地运行而非容器，填 `http://127.0.0.1:8000/dify`；Dify 会自动拼出 `POST /dify/retrieval`）
   - **API Key**：填入 `.env` 中的 `API_AUTH_TOKEN`（若留空未开鉴权，可随便填一个占位值）
3. 点击 **连接外部知识库**：
   - **External Knowledge ID**：填 `public_codes`（配合 `.env` 中的 `KNOWLEDGE_ACL_JSON` 可实现按角色/知识库 ID 隔离访问的规范范围）或直接填规范文件名（如 `民用建筑供暖通风与空气调节通用规范.txt`）
   - **Top K**：`5`
   - **Score Threshold**：`0.2`（后端已将 CrossEncoder logit 通过 Sigmoid 归一化至 `0~1`）

---

## 方式二：直接导入 Dify Chatflow 工作流 DSL（已在 Dify Cloud 0.7.0 实测跑通）

在 Dify 控制台选择 **工作室 -> 导入 DSL 文件**，选中本目录下的 `building_code_rag_chatflow.yml`（导出自 Dify Cloud 0.7.0 的 `app.yaml` 脱敏版）。导入后点开画布上的 **`HTTP 请求`** 节点，修改两处配置即可运行：
- **URL**：替换为你的公网穿透地址或内网地址，例如 `https://xxxx.trycloudflare.com/dify/retrieval`（或 Docker 同机 `http://host.docker.internal:8000/dify/retrieval`）
- **Headers**：将 `Authorization:Bearer your-api-auth-token` 中的密钥改为与 `.env` 中 `API_AUTH_TOKEN` 一致

工作流包含完整闭环：
1. **用户输入** → **HTTP 请求**（携带 `knowledge_id` 权限标识调用自研 `POST /dify/retrieval` 混合检索 + 重排接口）
2. **LLM 溯源生成**（严格依据检索返回的 `body` 上下文作答并标注规范名与页码） → **直接回复**

---

## 方式三：直接使用内置 Agent 接口（不依赖 Dify 也可演示 Function Calling）

启动本服务后，访问 `http://127.0.0.1:8000/docs` 直接调用 `POST /agent/chat`：
```json
{
  "query": "那它的最低设计温度是多少？",
  "history": [
    {"role": "user", "content": "民用建筑供暖通风与空气调节通用规范适用于哪些建筑？"},
    {"role": "assistant", "content": "适用于民用建筑的供暖、通风与空气调节设计。"}
  ]
}
```
后端会自动完成 **多轮问句改写 -> OpenAI Function Calling 工具调度（`search_building_code` / `list_documents` / `get_qa_statistics`）-> 异步写入 MySQL `qa_logs`**。
