from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.db import DatabaseManager, create_db_manager
from src.embed_chunks import create_embeddings, sync_chunks_to_db
from src.pdf_parser import parse_pdf, save_text
from src.text_splitter import parse_pages, save_jsonl, split_by_paragraphs
from src.vector_retriever import ChromaVectorRetriever


def build_merged_chunks(
    pdf_paths: list[Path],
    processed_dir: Path,
    chunk_size: int = 800,
    overlap: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """批量解析并切分多个 PDF，分配全局唯一递增 chunk_id，返回全量切片与各书统计。"""
    if not pdf_paths:
        raise ValueError("未找到任何 PDF 文件")

    processed_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    next_chunk_id = 0

    for pdf_path in sorted(pdf_paths, key=lambda p: p.name):
        page_texts, stats = parse_pdf(pdf_path)
        if stats["success_pages"] == 0:
            raise ValueError(
                f"PDF 无可提取文本层（可能是扫描件图片）：{pdf_path.name}"
            )

        txt_path = processed_dir / pdf_path.with_suffix(".txt").name
        save_text(page_texts, txt_path)

        pages = parse_pages(txt_path.read_text(encoding="utf-8"))
        chunks = split_by_paragraphs(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            skip_toc=True,
            start_chunk_id=next_chunk_id,
        )
        next_chunk_id += len(chunks)

        per_book_jsonl = txt_path.with_suffix(".chunks.jsonl")
        save_jsonl(chunks, per_book_jsonl, source_name=txt_path.name)

        non_empty = 0
        for chunk in chunks:
            if str(chunk.get("text", "")).strip():
                non_empty += 1
            all_records.append(
                {
                    "source": txt_path.name,
                    "chunk_id": chunk["chunk_id"],
                    "start_page": chunk["start_page"],
                    "end_page": chunk["end_page"],
                    "text": chunk["text"],
                }
            )

        summaries.append(
            {
                "pdf": pdf_path.name,
                "source": txt_path.name,
                "total_pages": stats["total_pages"],
                "success_pages": stats["success_pages"],
                "total_chunks": len(chunks),
                "non_empty_chunks": non_empty,
            }
        )

    merged_jsonl = processed_dir / "all_codes.chunks.jsonl"
    with merged_jsonl.open("w", encoding="utf-8") as file:
        for record in all_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return all_records, summaries


def ingest_directory(
    raw_dir: Path,
    processed_dir: Path,
    backend: str = "chroma",
    chunk_size: int = 800,
    overlap: int = 100,
    embedding_model_name: str | None = None,
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
    embeddings_output: Path | None = None,
    db_manager: DatabaseManager | None = None,
    reset_chroma: bool = False,
) -> dict[str, Any]:
    """一键完成多本 PDF 解析、全局分块、向量入库与数据库元数据/切片同步。"""
    pdf_paths = sorted(raw_dir.glob("*.pdf"))
    all_records, summaries = build_merged_chunks(
        pdf_paths,
        processed_dir=processed_dir,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    model = SentenceTransformer(embedding_model_name or settings.embedding_model)
    valid_chunks, embeddings, chunk_ids = create_embeddings(all_records, model)

    normalized_backend = backend.strip().lower()
    if normalized_backend == "chroma":
        target_chroma_dir = chroma_dir or settings.chroma_persist_dir
        target_collection = collection_name or settings.chroma_collection
        if reset_chroma:
            import chromadb

            target_chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(target_chroma_dir))
            try:
                client.delete_collection(name=target_collection)
            except Exception:
                pass
        store = ChromaVectorRetriever(
            embedding_model=model,
            persist_dir=target_chroma_dir,
            collection_name=target_collection,
        )
        vector_count = store.upsert_chunks(valid_chunks, embeddings)
    else:
        target_npz = embeddings_output or (processed_dir / "all_codes.embeds.npz")
        target_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target_npz, embeddings=embeddings, chunk_ids=chunk_ids)
        vector_count = len(chunk_ids)

    saved_docs: list[dict[str, Any]] = []
    if db_manager is not None:
        saved_docs = sync_chunks_to_db(
            all_records, valid_chunks, normalized_backend, db_manager
        )

    return {
        "books": summaries,
        "total_records": len(all_records),
        "valid_chunks": len(valid_chunks),
        "vector_count": vector_count,
        "db_docs": len(saved_docs),
        "merged_chunks_path": str((processed_dir / "all_codes.chunks.jsonl").resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="多本建筑规范 PDF 一键离线建库工具")
    parser.add_argument("--raw-dir", default="data/raw", help="存放原始 PDF 的目录")
    parser.add_argument("--processed-dir", default="data/processed", help="输出文本与切片目录")
    parser.add_argument("--backend", choices=["numpy", "chroma"], default=settings.vector_backend)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--reset", action="store_true", help="重建 Chroma collection（清理旧残留向量）")
    parser.add_argument("--no-mysql", action="store_true", help="跳过写入数据库")
    args = parser.parse_args()

    db_manager = None if args.no_mysql else create_db_manager()
    summary = ingest_directory(
        raw_dir=Path(args.raw_dir),
        processed_dir=Path(args.processed_dir),
        backend=args.backend,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        db_manager=db_manager,
        reset_chroma=args.reset,
    )

    print("\n=== 多本规范建库完成 ===")
    for book in summary["books"]:
        print(
            f"- {book['pdf']} -> {book['source']} | "
            f"页数={book['total_pages']} (有效={book['success_pages']}) | "
            f"非空切片={book['non_empty_chunks']}"
        )
    print(f"合并切片文件：{summary['merged_chunks_path']}")
    print(f"写入向量条数：{summary['vector_count']} | 同步数据库文档数：{summary['db_docs']}")


if __name__ == "__main__":
    main()
