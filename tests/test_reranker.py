import unittest

from src.reranker import rerank


class _FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.last_pairs = None

    def predict(self, pairs):
        self.last_pairs = pairs
        return self.scores


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.chunk_map = {
            1: {"chunk_id": 1, "text": "一般规定内容"},
            2: {"chunk_id": 2, "text": "3.1.1 主要房间供暖设计温度不低于18℃"},
            3: {"chunk_id": 3, "text": "   "},
        }

    def test_rerank_sorts_descending_and_truncates_top_k(self):
        model = _FakeCrossEncoder([0.12, 0.95])
        fused = [
            {"chunk_id": 1, "rrf_score": 0.03},
            {"chunk_id": 2, "rrf_score": 0.02},
            {"chunk_id": 3, "rrf_score": 0.01},
        ]
        results = rerank("18℃", fused, self.chunk_map, model=model, top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], 2)
        self.assertAlmostEqual(results[0]["rerank_score"], 0.95)
        self.assertEqual(len(model.last_pairs), 2)

    def test_rerank_rejects_unknown_chunk_id(self):
        model = _FakeCrossEncoder([0.5])
        with self.assertRaises(KeyError):
            rerank("查询", [{"chunk_id": 99}], self.chunk_map, model=model)

    def test_rerank_validates_top_k_query_and_score_length(self):
        model = _FakeCrossEncoder([0.5])
        with self.assertRaises(ValueError):
            rerank("查询", [{"chunk_id": 1}], self.chunk_map, model=model, top_k=0)

        self.assertEqual(rerank("   ", [{"chunk_id": 1}], self.chunk_map, model=model), [])

        with self.assertRaises(RuntimeError):
            rerank(
                "查询",
                [{"chunk_id": 1}, {"chunk_id": 2}],
                self.chunk_map,
                model=_FakeCrossEncoder([0.5]),
            )


if __name__ == "__main__":
    unittest.main()
