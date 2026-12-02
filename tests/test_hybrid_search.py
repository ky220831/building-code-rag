import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.hybrid_search import HybridSearch


class _FakeEmbeddingModel:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, query, convert_to_numpy=True):
        if "新风" in query:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


class _FakeReranker:
    def predict(self, pairs):
        return [1.0 if "新风" in text else 0.1 for _, text in pairs]


class HybridSearchTests(unittest.TestCase):
    def _write_fixture(self, tmp_dir: Path, chunk_ids_in_npz=(10, 20, 30)):
        chunks = [
            {
                "source": "code_b.txt",
                "chunk_id": 10,
                "start_page": 4,
                "end_page": 4,
                "text": "供暖设计计算温度不低于18℃。",
            },
            {
                "source": "code_a.txt",
                "chunk_id": 20,
                "start_page": 6,
                "end_page": 6,
                "text": "办公室每人所需最小新风量为30。",
            },
            {
                "source": "code_a.txt",
                "chunk_id": 30,
                "start_page": 7,
                "end_page": 7,
                "text": "",
            },
        ]
        chunks_path = tmp_dir / "chunks.jsonl"
        chunks_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in chunks),
            encoding="utf-8",
        )
        embeddings_path = tmp_dir / "embeds.npz"
        embeddings = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)[: len(chunk_ids_in_npz)]
        np.savez_compressed(
            embeddings_path,
            embeddings=embeddings,
            chunk_ids=np.asarray(chunk_ids_in_npz, dtype=np.int64),
        )
        return chunks_path, embeddings_path

    def test_search_with_and_without_reranker_and_source_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            chunks_path, embeddings_path = self._write_fixture(Path(tmp), chunk_ids_in_npz=(10, 20))
            with (
                patch("src.hybrid_search.SentenceTransformer", _FakeEmbeddingModel),
                patch("src.hybrid_search.load_reranker", return_value=_FakeReranker()),
            ):
                searcher = HybridSearch(
                    chunks_path=chunks_path,
                    embeddings_path=embeddings_path,
                    use_reranker=True,
                    vector_backend="numpy",
                )
                self.assertEqual(searcher.list_sources(), ["code_a.txt", "code_b.txt"])
                self.assertEqual(searcher.search("   "), [])

                hits = searcher.search("办公室新风量", top_k=2)
                self.assertEqual(hits[0]["chunk_id"], 20)
                self.assertIn("rerank_score", hits[0])

                filtered = searcher.search("新风量", top_k=2, source_filter="code_b.txt")
                self.assertEqual([item["chunk_id"] for item in filtered], [10])

            with patch("src.hybrid_search.SentenceTransformer", _FakeEmbeddingModel):
                no_rerank = HybridSearch(
                    chunks_path=chunks_path,
                    embeddings_path=embeddings_path,
                    use_reranker=False,
                    vector_backend="numpy",
                )
                hits_no_rerank = no_rerank.search("办公室新风量", top_k=1)
                self.assertEqual(len(hits_no_rerank), 1)
                self.assertNotIn("rerank_score", hits_no_rerank[0])
                self.assertIn("rrf_score", hits_no_rerank[0])

    def test_unknown_embedding_chunk_id_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            chunks_path, embeddings_path = self._write_fixture(Path(tmp), chunk_ids_in_npz=(10, 999))
            with (
                patch("src.hybrid_search.SentenceTransformer", _FakeEmbeddingModel),
                self.assertRaises(ValueError),
            ):
                HybridSearch(
                    chunks_path=chunks_path,
                    embeddings_path=embeddings_path,
                    use_reranker=False,
                    vector_backend="numpy",
                )


if __name__ == "__main__":
    unittest.main()
