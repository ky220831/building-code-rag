from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Callable, Iterator

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from src.config import settings
from src.db import DatabaseManager, create_db_manager
from src.rag_pipeline import RAGPipeline, build_pipeline

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, description="用户问题")
    source: str | None = Field(default=None, description="可选：限定检索的规范文件名")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query 不能为空或只包含空格")
        return cleaned


class SourceItem(BaseModel):
    source: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class FeedbackRequest(BaseModel):
    feedback: int = Field(ge=-1, le=1, description="用户反馈：1=点赞，-1=点踩，0=取消")


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _verify_api_key(request: Request, expected_token: str) -> None:
    """当配置了 API_AUTH_TOKEN 时，校验请求头 X-API-Key。"""
    if not expected_token:
        return
    provided = request.headers.get("X-API-Key", "").strip()
    if not provided or not hmac.compare_digest(provided, expected_token):
        raise HTTPException(status_code=401, detail="无效或缺少 X-API-Key")


def _save_qa_log_safe(
    db_manager: DatabaseManager,
    *,
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    source_filter: str | None,
    hit_count: int,
    retrieval_ms: float,
    ttft_ms: float,
    total_ms: float,
) -> None:
    """异步/兜底落库问答日志，数据库抖动时只记日志，不中断用户问答主流程。"""
    try:
        db_manager.create_qa_log(
            query=query,
            answer=answer,
            sources=sources,
            source_filter=source_filter,
            hit_count=hit_count,
            retrieval_ms=retrieval_ms,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
        )
    except Exception:
        logger.exception("写入 qa_logs 失败（已降级忽略，不影响问答返回）")


def _require_db(request: Request) -> DatabaseManager:
    db_manager = getattr(request.app.state, "db_manager", None)
    if db_manager is None:
        raise HTTPException(status_code=503, detail="未配置 MySQL 数据库 (MYSQL_DSN)")
    return db_manager


def create_app(
    pipeline: RAGPipeline | None = None,
    pipeline_factory: Callable[[], RAGPipeline] = build_pipeline,
    api_auth_token: str | None = None,
    db_manager: DatabaseManager | None = None,
    enable_db: bool = True,
) -> FastAPI:
    required_token = (
        settings.api_auth_token if api_auth_token is None else api_auth_token.strip()
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is not None:
            app.state.rag_pipeline = pipeline
        else:
            try:
                app.state.rag_pipeline = pipeline_factory()
            except Exception:
                logger.exception("RAG Pipeline 初始化失败")
                raise

        active_db = db_manager
        if active_db is None and enable_db and settings.mysql_dsn:
            active_db = create_db_manager()
        if active_db is not None:
            try:
                active_db.init_db()
            except Exception:
                logger.exception("数据库初始化失败")
                raise
        app.state.db_manager = active_db
        yield

    app = FastAPI(title="Building Code RAG API", version="1.3.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if getattr(request.app.state, "rag_pipeline", None) is None:
            raise HTTPException(status_code=503, detail="RAG Pipeline 尚未就绪")
        active_db = getattr(request.app.state, "db_manager", None)
        if active_db is not None:
            try:
                active_db.ping()
            except Exception as exc:
                logger.exception("MySQL 健康检查失败")
                raise HTTPException(status_code=503, detail="数据库连接异常") from exc
            return {"status": "ok", "database": "ok"}
        return {"status": "ok"}

    @app.get("/documents")
    def documents(request: Request) -> dict[str, list[str]]:
        _verify_api_key(request, required_token)
        rag_pipeline = getattr(request.app.state, "rag_pipeline", None)
        if rag_pipeline is None:
            raise HTTPException(status_code=503, detail="RAG Pipeline 尚未就绪")

        active_db = getattr(request.app.state, "db_manager", None)
        if active_db is not None:
            try:
                docs = active_db.list_documents()
                if docs:
                    return {"documents": [doc["source_name"] for doc in docs]}
            except Exception:
                logger.exception("从 MySQL 查询 documents 失败，回退至内存索引")

        searcher = getattr(rag_pipeline, "searcher", None)
        if searcher is None or not hasattr(searcher, "list_sources"):
            return {"documents": []}
        return {"documents": searcher.list_sources()}

    @app.get("/documents/meta")
    def documents_meta(request: Request) -> dict[str, list[dict[str, Any]]]:
        _verify_api_key(request, required_token)
        active_db = _require_db(request)
        return {"documents": active_db.list_documents()}

    @app.post("/chat", response_model=ChatResponse)
    def chat(
        body: ChatRequest,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> ChatResponse:
        _verify_api_key(request, required_token)
        rag_pipeline = getattr(request.app.state, "rag_pipeline", None)
        if rag_pipeline is None:
            raise HTTPException(status_code=503, detail="RAG Pipeline 尚未就绪")
        try:
            if hasattr(rag_pipeline, "run_with_metrics"):
                result, metrics = rag_pipeline.run_with_metrics(
                    body.query, source_filter=body.source
                )
            else:
                result = (
                    rag_pipeline.run(body.query, source_filter=body.source)
                    if body.source
                    else rag_pipeline.run(body.query)
                )
                metrics = {
                    "hit_count": len(result.get("sources", [])),
                    "retrieval_ms": 0.0,
                    "ttft_ms": 0.0,
                    "total_ms": 0.0,
                }

            active_db = getattr(request.app.state, "db_manager", None)
            if active_db is not None:
                background_tasks.add_task(
                    _save_qa_log_safe,
                    active_db,
                    query=body.query,
                    answer=result["answer"],
                    sources=result["sources"],
                    source_filter=body.source,
                    hit_count=metrics["hit_count"],
                    retrieval_ms=metrics["retrieval_ms"],
                    ttft_ms=metrics["ttft_ms"],
                    total_ms=metrics["total_ms"],
                )
            return ChatResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.exception("RAG 处理失败")
            raise HTTPException(status_code=502, detail="RAG 检索或生成服务异常") from exc
        except Exception as exc:
            logger.exception("Chat 接口发生未预期异常")
            raise HTTPException(status_code=500, detail="服务器内部错误") from exc

    @app.post("/chat/stream")
    def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        _verify_api_key(request, required_token)
        rag_pipeline = getattr(request.app.state, "rag_pipeline", None)
        if rag_pipeline is None:
            raise HTTPException(status_code=503, detail="RAG Pipeline 尚未就绪")
        active_db = getattr(request.app.state, "db_manager", None)

        def event_generator() -> Iterator[str]:
            answer_parts: list[str] = []
            streamed_sources: list[dict[str, Any]] = []
            done_metrics: dict[str, Any] = {}
            completed = False

            try:
                stream = (
                    rag_pipeline.run_stream(body.query, source_filter=body.source)
                    if body.source
                    else rag_pipeline.run_stream(body.query)
                )
                for item in stream:
                    event_name = item["event"]
                    event_data = item["data"]
                    if event_name == "delta":
                        text_piece = event_data.get("text", "")
                        if isinstance(text_piece, str):
                            answer_parts.append(text_piece)
                    elif event_name == "sources":
                        streamed_sources = list(event_data.get("sources") or [])
                    elif event_name == "done":
                        done_metrics = dict(event_data)
                        completed = True
                    yield _format_sse(event_name, event_data)
            except ValueError as exc:
                yield _format_sse("error", {"detail": str(exc)})
            except RuntimeError:
                logger.exception("RAG 流式处理失败")
                yield _format_sse("error", {"detail": "RAG 检索或生成服务异常"})
            except Exception:
                logger.exception("Chat stream 接口发生未预期异常")
                yield _format_sse("error", {"detail": "服务器内部错误"})

            if completed and active_db is not None:
                full_answer = "".join(answer_parts).strip()
                if full_answer:
                    _save_qa_log_safe(
                        active_db,
                        query=body.query,
                        answer=full_answer,
                        sources=streamed_sources,
                        source_filter=body.source,
                        hit_count=int(done_metrics.get("hit_count", len(streamed_sources))),
                        retrieval_ms=float(done_metrics.get("retrieval_ms", 0.0)),
                        ttft_ms=float(done_metrics.get("ttft_ms", 0.0)),
                        total_ms=float(done_metrics.get("total_ms", 0.0)),
                    )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/history")
    def history(
        request: Request,
        page: int = Query(default=1, ge=1, description="页码（从 1 开始）"),
        size: int = Query(default=20, ge=1, le=100, description="每页条数"),
        source: str | None = Query(default=None, description="可选：按规范文件名过滤"),
        feedback: int | None = Query(default=None, ge=-1, le=1, description="可选：按反馈状态过滤"),
    ) -> dict[str, Any]:
        _verify_api_key(request, required_token)
        active_db = _require_db(request)
        return active_db.list_qa_logs(
            page=page,
            size=size,
            source_filter=source,
            feedback=feedback,
        )

    @app.post("/history/{log_id}/feedback")
    def submit_feedback(
        log_id: int,
        body: FeedbackRequest,
        request: Request,
    ) -> dict[str, Any]:
        _verify_api_key(request, required_token)
        active_db = _require_db(request)
        updated = active_db.update_feedback(log_id=log_id, feedback=body.feedback)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"问答记录 id={log_id} 不存在")
        return updated

    @app.get("/history/stats")
    def history_stats(request: Request) -> dict[str, Any]:
        _verify_api_key(request, required_token)
        active_db = _require_db(request)
        return active_db.get_stats()

    return app


app = create_app()
