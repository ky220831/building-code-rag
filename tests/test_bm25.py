import unittest

from src.bm25_retriever import BM25Retriever


class BM25RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": 1,
                "source": "GB_HVAC.txt",
                "start_page": 6,
                "end_page": 6,
                "text": "主要房间供暖设计计算温度应不低于18℃。",
            },
            {
                "chunk_id": 2,
                "source": "GB_HVAC.txt",
                "start_page": 11,
                "end_page": 11,
                "text": "设置集中供暖的住宅应设置新风系统。",
            },
            {
                "chunk_id": 3,
                "source": "GB_FIRE.txt",
                "start_page": 3,
                "end_page": 3,
                "text": "供暖管道穿过防火墙时应采用不燃材料封堵。",
            },
        ]

    def test_search_ranks_relevant_chunk_first(self):
        retriever = BM25Retriever(self.chunks)
        hits = retriever.search("集中供暖 住宅 新风系统", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["chunk_id"], 2)
        self.assertEqual(hits[0]["bm25_rank"], 1)
        self.assertGreater(hits[0]["bm25_score"], 0)

    def test_source_filter_limits_candidates(self):
        retriever = BM25Retriever(self.chunks)
        hits = retriever.search("供暖", top_k=5, source_filter="GB_FIRE.txt")
        self.assertEqual([h["chunk_id"] for h in hits], [3])

    def test_blank_or_unmatched_query_returns_empty(self):
        retriever = BM25Retriever(self.chunks)
        self.assertEqual(retriever.search("   "), [])
        self.assertEqual(retriever.search("量子力学超导"), [])

    def test_invalid_chunks_and_top_k_raise_value_error(self):
        with self.assertRaises(ValueError):
            BM25Retriever([{"chunk_id": 1, "text": "   "}])

        retriever = BM25Retriever(self.chunks)
        with self.assertRaises(ValueError):
            retriever.search("供暖", top_k=0)


if __name__ == "__main__":
    unittest.main()
