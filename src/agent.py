from __future__ import annotations

import json
import logging
from typing import Any

from src.config import settings
from src.db import DatabaseManager
from src.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_building_code",
            "description": "检索建筑规范知识库条文与数值，返回带 [资料N] 编号和页码的规范原文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "明确完整的建筑规范检索问题",
                    },
                    "source_filter": {
                        "type": "string",
                        "description": "可选：限定检索的规范文件名",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出当前知识库中已入库的建筑规范文档名称与页数/切片统计。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_qa_statistics",
            "description": "查询 MySQL 中的历史问答总数、点赞/点踩数与平均检索/总耗时统计。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class BuildingCodeAgent:
    """多轮对话改写 + OpenAI Function Calling 智能体编排。"""

    def __init__(
        self,
        pipeline: RAGPipeline,
        db_manager: DatabaseManager | None = None,
        client: Any | None = None,
        model: str | None = None,
    ):
        self.pipeline = pipeline
        self.db_manager = db_manager
        self._client = client
        self.model = model or settings.llm_model

    def _get_client(self) -> Any:
        if self._client is None:
            if not settings.llm_api_key:
                raise RuntimeError("缺少 DEEPSEEK_API_KEY，无法调用 Agent LLM")
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout,
            )
        return self._client

    def rewrite_query(
        self, query: str, history: list[dict[str, str]] | None = None
    ) -> str:
        """结合多轮对话历史补全指代词或省略主语，使检索问题独立完整。"""
        cleaned = query.strip()
        if not history:
            return cleaned

        recent = history[-6:]
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {str(item.get('content', '')).strip()}"
            for item in recent
            if str(item.get("content", "")).strip()
        )
        if not history_text:
            return cleaned

        prompt = (
            "你是检索问句改写助手。请结合对话历史，把用户最新问题改写成一个指代明确、"
            "不依赖上下文即可独立检索的完整问题；如果原问题已经清晰，原样返回即可。"
            "只输出改写后的问题文本，不要解释。\n\n"
            f"【对话历史】\n{history_text}\n\n【最新问题】\n{cleaned}"
        )
        try:
            resp = self._get_client().chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            rewritten = str(resp.choices[0].message.content or "").strip()
            return rewritten or cleaned
        except Exception:
            logger.exception("多轮问句改写失败，回退使用原问句")
            return cleaned

    def _exec_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        default_source: str | None,
        collected_chunks: list[dict[str, Any]],
    ) -> str:
        if name == "search_building_code":
            sub_query = str(arguments.get("query") or "").strip()
            if not sub_query:
                return json.dumps({"error": "query 不能为空"}, ensure_ascii=False)
            src = arguments.get("source_filter") or default_source
            chunks = self.pipeline._retrieve(sub_query, src)
            if not chunks:
                return json.dumps({"hits": 0, "chunks": []}, ensure_ascii=False)
            start_idx = len(collected_chunks) + 1
            collected_chunks.extend(chunks)
            formatted = [
                {
                    "ref": f"资料{idx}",
                    "source": c["source"],
                    "page": c["start_page"],
                    "text": c["text"],
                }
                for idx, c in enumerate(chunks, start=start_idx)
            ]
            return json.dumps({"hits": len(chunks), "chunks": formatted}, ensure_ascii=False)

        if name == "list_documents":
            if self.db_manager is not None:
                docs = self.db_manager.list_documents()
                if docs:
                    return json.dumps({"documents": docs}, ensure_ascii=False)
            searcher = getattr(self.pipeline, "searcher", None)
            sources = searcher.list_sources() if searcher and hasattr(searcher, "list_sources") else []
            return json.dumps({"documents": sources}, ensure_ascii=False)

        if name == "get_qa_statistics":
            if self.db_manager is None:
                return json.dumps({"error": "未启用 MySQL 数据库，暂无历史统计"}, ensure_ascii=False)
            return json.dumps(self.db_manager.get_stats(), ensure_ascii=False)

        return json.dumps({"error": f"未知工具：{name}"}, ensure_ascii=False)

    def run(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        source_filter: str | None = None,
        max_steps: int = 3,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        rewritten_query = self.rewrite_query(query, history)

        system_prompt = (
            "你是建筑规范智能体助手。你可以使用工具检索规范条文、列出已有规范或查询系统统计。"
            "回答规范问题时必须严格依据工具返回的 [资料N] 事实作答并标注 [资料N]，"
            "若工具未检索到依据请明确说明，禁止编造数值或条文。"
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if history:
            for msg in history[-6:]:
                role = msg.get("role", "user")
                content = str(msg.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": rewritten_query})

        collected_chunks: list[dict[str, Any]] = []
        tools_used: list[str] = []
        client = self._get_client()

        final_answer = ""
        for _ in range(max_steps):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=AGENT_TOOLS,
                tool_choice="auto",
                temperature=settings.llm_temperature,
            )
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                final_answer = str(getattr(msg, "content", "") or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": getattr(msg, "content", None) or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                tool_name = tc.function.name
                tools_used.append(tool_name)
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool_output = self._exec_tool(
                    tool_name, args, source_filter, collected_chunks
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_output,
                    }
                )

        if not final_answer:
            raise RuntimeError("Agent 未能生成有效最终回答")

        sources = (
            self.pipeline._build_sources(collected_chunks, final_answer)
            if collected_chunks
            else []
        )
        return {
            "answer": final_answer,
            "sources": sources,
            "tools_used": tools_used,
            "rewritten_query": rewritten_query,
        }
