from __future__ import annotations

import json
import math
from typing import Any

from pydantic import BaseModel, Field, field_validator


class RetrievalSetting(BaseModel):
    top_k: int = Field(default=5, ge=1, le=100, description="最多返回的切片条数")
    score_threshold: float = Field(
        default=0.0, ge=0.0, le=1.0, description="最低相似度阈值（0~1）"
    )

    @field_validator("top_k", mode="before")
    @classmethod
    def coerce_top_k(cls, value: Any) -> int:
        return 5 if value is None else int(value)

    @field_validator("score_threshold", mode="before")
    @classmethod
    def coerce_score_threshold(cls, value: Any) -> float:
        return 0.0 if value is None else float(value)


class DifyRetrievalRequest(BaseModel):
    """兼容 Dify 外部知识库 API 协议的检索请求体。"""

    knowledge_id: str = Field(min_length=1, description="知识库 ID 或权限分组标识")
    query: str = Field(min_length=1, description="用户检索问题")
    retrieval_setting: RetrievalSetting = Field(default_factory=RetrievalSetting)
    metadata_condition: dict[str, Any] | None = Field(
        default=None, description="可选：Dify 传递的元数据过滤条件"
    )

    @field_validator("retrieval_setting", mode="before")
    @classmethod
    def coerce_retrieval_setting(cls, value: Any) -> Any:
        return {} if value is None else value

    @field_validator("knowledge_id", "query")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("字段不能为空或只包含空格")
        return cleaned


class DifyRecord(BaseModel):
    content: str
    score: float
    title: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DifyRetrievalResponse(BaseModel):
    records: list[DifyRecord]


def parse_knowledge_acl(acl_json: str) -> dict[str, list[str] | str]:
    """解析 KNOWLEDGE_ACL_JSON 权限映射：knowledge_id -> ['doc1.txt'] 或 '*'。"""
    if not acl_json or not acl_json.strip():
        return {}
    try:
        raw = json.loads(acl_json)
    except json.JSONDecodeError as exc:
        raise ValueError("KNOWLEDGE_ACL_JSON 不是合法 JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError("KNOWLEDGE_ACL_JSON 顶层必须是 JSON 对象")

    parsed: dict[str, list[str] | str] = {}
    for key, val in raw.items():
        k = str(key).strip()
        if not k:
            continue
        if val == "*":
            parsed[k] = "*"
        elif isinstance(val, list):
            parsed[k] = [str(item).strip() for item in val if str(item).strip()]
        else:
            raise ValueError(f"ACL 条目 {k!r} 的值必须是列表或 '*'")
    return parsed


def extract_source_from_metadata_condition(
    metadata_condition: dict[str, Any] | None,
) -> str | None:
    """兼容 Dify 标准 conditions 数组与简单 {'source': '...'} 写法。"""
    if not metadata_condition:
        return None
    direct_source = metadata_condition.get("source")
    if isinstance(direct_source, str) and direct_source.strip():
        return direct_source.strip()

    conditions = metadata_condition.get("conditions")
    if isinstance(conditions, list):
        for cond in conditions:
            if not isinstance(cond, dict):
                continue
            if cond.get("name") == "source":
                val = cond.get("value")
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return None


def resolve_knowledge_scope(
    knowledge_id: str,
    requested_source: str | None,
    acl_map: dict[str, list[str] | str],
    available_sources: list[str],
) -> tuple[str | None, set[str] | None]:
    """根据 knowledge_id 与 ACL 规则计算允许访问的规范范围，无权限时抛出 PermissionError。"""
    cleaned_kid = knowledge_id.strip()
    cleaned_source = requested_source.strip() if requested_source and requested_source.strip() else None

    if acl_map:
        if cleaned_kid not in acl_map:
            raise PermissionError(f"knowledge_id={cleaned_kid!r} 未在知识库权限白名单中授权")
        rule = acl_map[cleaned_kid]
        if rule == "*":
            return cleaned_source, None
        allowed_set = set(rule)
        if not allowed_set:
            raise PermissionError(f"knowledge_id={cleaned_kid!r} 可访问规范列表为空")
        if cleaned_source is not None:
            if cleaned_source not in allowed_set:
                raise PermissionError(
                    f"knowledge_id={cleaned_kid!r} 无权访问规范 {cleaned_source!r}"
                )
            return cleaned_source, allowed_set
        if len(allowed_set) == 1:
            only_source = next(iter(allowed_set))
            return only_source, allowed_set
        return None, allowed_set

    # 未配置 ACL 时：若 knowledge_id 恰好是已知规范文件名，则自动按该规范过滤
    if cleaned_source is not None:
        return cleaned_source, None
    if cleaned_kid in available_sources:
        return cleaned_kid, None
    return None, None


def normalize_similarity_score(item: dict[str, Any]) -> float:
    """将 CrossEncoder logit / 余弦相似度 / RRF 分数统一映射到 [0.0, 1.0] 供 Dify 阈值过滤。"""
    if "rerank_score" in item:
        logit = max(-20.0, min(20.0, float(item["rerank_score"])))
        return round(1.0 / (1.0 + math.exp(-logit)), 4)
    if "vector_score" in item:
        score = float(item["vector_score"])
        return round(max(0.0, min(1.0, score)), 4)
    if "rrf_score" in item:
        score = float(item["rrf_score"]) * 30.0
        return round(max(0.0, min(1.0, score)), 4)
    return 0.5


def execute_dify_retrieval(
    request_body: DifyRetrievalRequest,
    searcher: Any,
    acl_map: dict[str, list[str] | str] | None = None,
) -> DifyRetrievalResponse:
    """执行 Dify 外部知识库检索，并按权限与 score_threshold 过滤返回。"""
    available_sources = (
        searcher.list_sources() if hasattr(searcher, "list_sources") else []
    )
    requested_source = extract_source_from_metadata_condition(request_body.metadata_condition)
    source_filter, allowed_set = resolve_knowledge_scope(
        knowledge_id=request_body.knowledge_id,
        requested_source=requested_source,
        acl_map=acl_map or {},
        available_sources=available_sources,
    )

    top_k = request_body.retrieval_setting.top_k
    threshold = request_body.retrieval_setting.score_threshold

    try:
        raw_results = (
            searcher.search(request_body.query, top_k=top_k, source_filter=source_filter)
            if source_filter is not None
            else searcher.search(request_body.query, top_k=top_k)
        )
    except TypeError:
        # 兼容只接收 (query, source_filter=...) 的测试 Mock Searcher
        raw_results = (
            searcher.search(request_body.query, source_filter=source_filter)
            if source_filter is not None
            else searcher.search(request_body.query)
        )

    records: list[DifyRecord] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        source = str(item.get("source", "")).strip()
        if not text or not source:
            continue
        if allowed_set is not None and source not in allowed_set:
            continue

        score = normalize_similarity_score(item)
        if score < threshold:
            continue

        start_page = int(item.get("start_page", item.get("page", 0)) or 0)
        end_page = int(item.get("end_page", start_page) or start_page)
        records.append(
            DifyRecord(
                content=text,
                score=score,
                title=source,
                metadata={
                    "source": source,
                    "chunk_id": int(item.get("chunk_id", 0)),
                    "start_page": start_page,
                    "end_page": end_page,
                },
            )
        )
        if len(records) >= top_k:
            break

    return DifyRetrievalResponse(records=records)
