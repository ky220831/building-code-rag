from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """SQLAlchemy ORM 基类。"""


class Document(Base):
    """已入库建筑规范文档元数据表。"""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_name: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    vector_backend: Mapped[str] = mapped_column(String(32), nullable=False, default="numpy")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="indexed")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_name": self.source_name,
            "total_pages": self.total_pages,
            "chunk_count": self.chunk_count,
            "vector_backend": self.vector_backend,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class DocumentChunk(Base):
    """规范文档切片表，与向量库通过 source_name + chunk_id 对应。"""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("source_name", "chunk_id", name="uq_source_chunk"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    chunk_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    start_page: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    end_page: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)


class QALog(Base):
    """RAG 问答记录、性能耗时与用户反馈表。"""

    __tablename__ = "qa_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    source_filter: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    retrieval_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ttft_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    feedback: Mapped[int] = mapped_column(Integer, nullable=False, default=0, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, index=True
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "source_filter": self.source_filter,
            "answer": self.answer,
            "sources": self.sources_json or [],
            "hit_count": self.hit_count,
            "retrieval_ms": self.retrieval_ms,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
            "feedback": self.feedback,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def _build_engine(dsn: str, echo: bool = False) -> Engine:
    normalized = dsn.strip()
    if not normalized:
        raise ValueError("数据库 DSN 不能为空")

    if normalized.startswith("sqlite"):
        kwargs: dict[str, Any] = {
            "echo": echo,
            "connect_args": {"check_same_thread": False},
        }
        if ":memory:" in normalized:
            kwargs["poolclass"] = StaticPool
        return create_engine(normalized, **kwargs)

    return create_engine(
        normalized,
        echo=echo,
        pool_pre_ping=True,
        pool_recycle=3600,
        pool_size=5,
        max_overflow=10,
    )


class DatabaseManager:
    """封装 MySQL/SQLAlchemy 连接池、建表与核心 CRUD 操作。"""

    def __init__(self, dsn: str, echo: bool = False):
        self.dsn = dsn.strip()
        self.engine = _build_engine(self.dsn, echo=echo)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def init_db(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def upsert_document(
        self,
        source_name: str,
        total_pages: int,
        chunk_count: int,
        vector_backend: str = "numpy",
        status: str = "indexed",
        chunks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """写入或更新规范文档元数据，并在同一事务内同步更新切片表。"""
        cleaned_source = source_name.strip()
        if not cleaned_source:
            raise ValueError("source_name 不能为空")

        with self.session_scope() as session:
            doc = session.scalar(
                select(Document).where(Document.source_name == cleaned_source)
            )
            if doc is None:
                doc = Document(
                    source_name=cleaned_source,
                    total_pages=int(total_pages),
                    chunk_count=int(chunk_count),
                    vector_backend=vector_backend.strip().lower(),
                    status=status.strip(),
                )
                session.add(doc)
                session.flush()
            else:
                doc.total_pages = int(total_pages)
                doc.chunk_count = int(chunk_count)
                doc.vector_backend = vector_backend.strip().lower()
                doc.status = status.strip()
                doc.updated_at = _utcnow()
                session.flush()

            if chunks is not None:
                session.execute(
                    delete(DocumentChunk).where(DocumentChunk.source_name == cleaned_source)
                )
                chunk_rows = [
                    DocumentChunk(
                        doc_id=doc.id,
                        chunk_id=int(item["chunk_id"]),
                        source_name=cleaned_source,
                        start_page=int(item.get("start_page", 0)),
                        end_page=int(item.get("end_page", item.get("start_page", 0))),
                        text=str(item.get("text", "")),
                    )
                    for item in chunks
                ]
                if chunk_rows:
                    session.add_all(chunk_rows)

            return doc.to_dict()

    def list_documents(self) -> list[dict[str, Any]]:
        with self.session_scope() as session:
            stmt = select(Document).order_by(Document.updated_at.desc(), Document.id.desc())
            docs = session.scalars(stmt).all()
            return [doc.to_dict() for doc in docs]

    def load_chunks(self, source_name: str | None = None) -> list[dict[str, Any]]:
        """从数据库读取切片，字段结构与 chunks.jsonl 保持一致。"""
        with self.session_scope() as session:
            stmt = select(DocumentChunk).order_by(
                DocumentChunk.source_name.asc(), DocumentChunk.chunk_id.asc()
            )
            if source_name and source_name.strip():
                stmt = stmt.where(DocumentChunk.source_name == source_name.strip())
            rows = session.scalars(stmt).all()
            return [
                {
                    "source": row.source_name,
                    "chunk_id": row.chunk_id,
                    "start_page": row.start_page,
                    "end_page": row.end_page,
                    "text": row.text,
                }
                for row in rows
            ]

    def create_qa_log(
        self,
        query: str,
        answer: str,
        sources: list[dict[str, Any]],
        source_filter: str | None = None,
        hit_count: int = 0,
        retrieval_ms: float = 0.0,
        ttft_ms: float = 0.0,
        total_ms: float = 0.0,
    ) -> int:
        normalized_source = (
            source_filter.strip()
            if isinstance(source_filter, str) and source_filter.strip()
            else None
        )
        with self.session_scope() as session:
            record = QALog(
                query=query,
                source_filter=normalized_source,
                answer=answer,
                sources_json=list(sources),
                hit_count=int(hit_count),
                retrieval_ms=round(float(retrieval_ms), 1),
                ttft_ms=round(float(ttft_ms), 1),
                total_ms=round(float(total_ms), 1),
            )
            session.add(record)
            session.flush()
            return int(record.id)

    def list_qa_logs(
        self,
        page: int = 1,
        size: int = 20,
        source_filter: str | None = None,
        feedback: int | None = None,
    ) -> dict[str, Any]:
        if page < 1:
            raise ValueError("page 必须 >= 1")
        if size < 1 or size > 100:
            raise ValueError("size 必须在 1~100 之间")

        with self.session_scope() as session:
            filters = []
            if source_filter and source_filter.strip():
                filters.append(QALog.source_filter == source_filter.strip())
            if feedback is not None:
                filters.append(QALog.feedback == int(feedback))

            count_stmt = select(func.count(QALog.id))
            list_stmt = select(QALog)
            if filters:
                count_stmt = count_stmt.where(*filters)
                list_stmt = list_stmt.where(*filters)

            total = int(session.scalar(count_stmt) or 0)
            offset = (page - 1) * size
            rows = session.scalars(
                list_stmt.order_by(QALog.created_at.desc(), QALog.id.desc())
                .offset(offset)
                .limit(size)
            ).all()

            return {
                "total": total,
                "page": page,
                "size": size,
                "items": [row.to_dict() for row in rows],
            }

    def update_feedback(self, log_id: int, feedback: int) -> dict[str, Any] | None:
        if feedback not in (-1, 0, 1):
            raise ValueError("feedback 只能为 -1（点踩）、0（取消）或 1（点赞）")

        with self.session_scope() as session:
            record = session.get(QALog, int(log_id))
            if record is None:
                return None
            record.feedback = int(feedback)
            session.flush()
            return record.to_dict()

    def get_stats(self) -> dict[str, Any]:
        with self.session_scope() as session:
            total_documents = int(session.scalar(select(func.count(Document.id))) or 0)
            total_questions = int(session.scalar(select(func.count(QALog.id))) or 0)
            liked_count = int(
                session.scalar(select(func.count(QALog.id)).where(QALog.feedback == 1)) or 0
            )
            disliked_count = int(
                session.scalar(select(func.count(QALog.id)).where(QALog.feedback == -1)) or 0
            )
            avg_retrieval = session.scalar(select(func.avg(QALog.retrieval_ms)))
            avg_total = session.scalar(select(func.avg(QALog.total_ms)))

            return {
                "total_documents": total_documents,
                "total_questions": total_questions,
                "liked_count": liked_count,
                "disliked_count": disliked_count,
                "avg_retrieval_ms": round(float(avg_retrieval or 0.0), 1),
                "avg_total_ms": round(float(avg_total or 0.0), 1),
            }


def create_db_manager(
    dsn: str | None = None,
    echo: bool | None = None,
) -> DatabaseManager | None:
    """根据配置创建数据库管理器；未配置 DSN 时返回 None（退化为纯内存模式）。"""
    from src.config import settings

    target_dsn = settings.mysql_dsn if dsn is None else dsn.strip()
    if not target_dsn:
        return None
    target_echo = settings.mysql_echo if echo is None else echo
    return DatabaseManager(target_dsn, echo=target_echo)
