from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from sentence_transformers import SentenceTransformer

from src.common import load_chunks
from src.config import settings
from src.db import DatabaseManager, create_db_manager
from src.vector_retriever import ChromaVectorRetriever


def create_embeddings(
    chunks: list[dict], model: SentenceTransformer
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    valid_chunks = [chunk for chunk in chunks if str(chunk.get("text", "")).strip()]
    if not valid_chunks:
        raise ValueError("没有可向量化的非空 chunk")

    texts = [chunk["text"] for chunk in valid_chunks]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    chunk_ids = np.asarray([int(chunk["chunk_id"]) for chunk in valid_chunks], dtype=np.int64)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or len(embeddings) != len(chunk_ids):
        raise RuntimeError("Embedding 矩阵行数与 chunk_ids 数量不一致")
    return valid_chunks, embeddings, chunk_ids


def sync_chunks_to_db(
    all_chunks: list[dict[str, Any]],
    valid_chunks: list[dict[str, Any]],
    backend: str,
    db_manager: DatabaseManager,
) -> list[dict[str, Any]]:
    """按 source_name 分组，将文档元数据与非空切片同步写入关系数据库。"""
    db_manager.init_db()
    pages_by_source: dict[str, int] = defaultdict(int)
    for chunk in all_chunks:
        source_name = str(chunk.get("source", "")).strip() or "unknown"
        page = int(chunk.get("end_page", chunk.get("start_page", 0)) or 0)
        if page > pages_by_source[source_name]:
            pages_by_source[source_name] = page

    chunks_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in valid_chunks:
        source_name = str(chunk.get("source", "")).strip() or "unknown"
        chunks_by_source[source_name].append(chunk)

    saved_docs: list[dict[str, Any]] = []
    for source_name, source_chunks in chunks_by_source.items():
        doc = db_manager.upsert_document(
            source_name=source_name,
            total_pages=pages_by_source.get(source_name, 0),
            chunk_count=len(source_chunks),
            vector_backend=backend,
            status="indexed",
            chunks=source_chunks,
        )
        saved_docs.append(doc)
    return saved_docs


def main() -> None:
    parser = argparse.ArgumentParser(description="将 JSONL chunks 批量向量化并写入 NPZ 或 Chroma")
    parser.add_argument("--chunks", default=str(settings.chunks_path))
    parser.add_argument("--output", default=str(settings.embeddings_path))
    parser.add_argument("--model", default=settings.embedding_model)
    parser.add_argument("--backend", choices=["numpy", "chroma"], default=settings.vector_backend)
    parser.add_argument("--chroma-dir", default=str(settings.chroma_persist_dir))
    parser.add_argument("--collection", default=settings.chroma_collection)
    parser.add_argument("--mysql-dsn", default=settings.mysql_dsn)
    parser.add_argument("--no-mysql", action="store_true", help="跳过写入 MySQL 元数据")
    args = parser.parse_args()

    chunks = load_chunks(Path(args.chunks))
    model = SentenceTransformer(args.model)
    valid_chunks, embeddings, chunk_ids = create_embeddings(chunks, model)

    if args.backend == "chroma":
        store = ChromaVectorRetriever(
            embedding_model=model,
            persist_dir=Path(args.chroma_dir),
            collection_name=args.collection,
        )
        count = store.upsert_chunks(valid_chunks, embeddings)
        print(f"已写入 Chroma collection '{args.collection}'：{count} 条向量")
        print(f"持久化目录：{Path(args.chroma_dir).resolve()}")
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, embeddings=embeddings, chunk_ids=chunk_ids)
        print(f"Embedding shape：{embeddings.shape}")
        print(f"chunk_ids shape：{chunk_ids.shape}")
        print(f"保存路径：{output_path.resolve()}")

    if not args.no_mysql and str(args.mysql_dsn).strip():
        db_manager = create_db_manager(dsn=args.mysql_dsn)
        if db_manager is not None:
            saved_docs = sync_chunks_to_db(chunks, valid_chunks, args.backend, db_manager)
            print(f"已同步写入 MySQL：{len(saved_docs)} 份文档元数据与 {len(valid_chunks)} 条切片")


if __name__ == "__main__":
    main()
