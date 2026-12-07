import unittest

from src.rag_pipeline import RAGPipeline


class FakeSearch:
    def __init__(self, results):
        self.results = results
        self.calls = 0
        self.last_source_filter = None

    def search(self, query, source_filter=None):
        self.calls += 1
        self.last_source_filter = source_filter
        return self.results


class FakeGenerator:
    def __init__(self):
        self.calls = 0
        self.last_chunks = None

    def generate(self, query, chunks):
        self.calls += 1
        self.last_chunks = chunks
        return "根据资料，测试答案。[资料1]"


class PipelineTests(unittest.TestCase):
    def test_valid_results_flow_to_generation_and_sources(self):
        searcher = FakeSearch([{
            "chunk_id": 12,
            "source": "building-code.pdf",
            "start_page": 15,
            "end_page": 16,
            "text": "规范资料正文",
        }])
        generator = FakeGenerator()
        result = RAGPipeline(searcher, generator).run("防火分区如何设置？")
        self.assertEqual(result["answer"], "根据资料，测试答案。[资料1]")
        self.assertEqual(result["sources"], [{"source": "building-code.pdf", "page": 15}])
        self.assertEqual(generator.calls, 1)

    def test_empty_results_skip_llm_call(self):
        searcher = FakeSearch([])
        generator = FakeGenerator()
        result = RAGPipeline(searcher, generator).run("没有命中资料的问题")
        self.assertEqual(result, {"answer": "未找到相关内容。", "sources": []})
        self.assertEqual(generator.calls, 0)

    def test_invalid_and_duplicate_results_are_filtered(self):
        searcher = FakeSearch([
            {"chunk_id": "bad", "source": "a.pdf", "start_page": 1, "text": "错误 ID"},
            {"chunk_id": 1, "source": "a.pdf", "start_page": 1, "text": "有效资料"},
            {"chunk_id": 1, "source": "a.pdf", "start_page": 1, "text": "重复资料"},
            {"chunk_id": 2, "source": "a.pdf", "start_page": 0, "text": "非法页码"},
            {"chunk_id": 3, "source": "a.pdf", "start_page": 2, "text": "   "},
        ])
        generator = FakeGenerator()
        RAGPipeline(searcher, generator).run("测试问题")
        self.assertEqual(len(generator.last_chunks), 1)
        self.assertEqual(generator.last_chunks[0]["chunk_id"], 1)

    def test_blank_query_is_rejected_before_retrieval(self):
        searcher = FakeSearch([])
        generator = FakeGenerator()
        with self.assertRaises(ValueError):
            RAGPipeline(searcher, generator).run("   ")
        self.assertEqual(searcher.calls, 0)


    def test_sources_only_keep_cited_chunks(self):
        searcher = FakeSearch([
            {"chunk_id": 1, "source": "norm.txt", "start_page": 1, "text": "封面内容"},
            {"chunk_id": 2, "source": "norm.txt", "start_page": 2, "text": "前言内容"},
            {"chunk_id": 3, "source": "norm.txt", "start_page": 6, "text": "3.1.1 规定不低于18℃"},
        ])

        class _CiteThirdGenerator:
            def generate(self, query, chunks):
                return "室内设计温度不低于18℃。[资料3]"

        result = RAGPipeline(searcher, _CiteThirdGenerator()).run("3.1.1 内容是什么？")
        self.assertEqual(result["sources"], [{"source": "norm.txt", "page": 6}])

    def test_run_stream_yields_delta_sources_and_done(self):
        searcher = FakeSearch([
            {"chunk_id": 1, "source": "norm.txt", "start_page": 6, "text": "办公室新风量30"},
            {"chunk_id": 2, "source": "norm.txt", "start_page": 13, "text": "其他无关条文"},
        ])

        class _StreamGenerator:
            def generate_stream(self, query, chunks):
                yield "办公室最小新风量为 30 m³/(h·人)"
                yield "。[资料1]"

        events = list(RAGPipeline(searcher, _StreamGenerator()).run_stream("办公室新风量"))
        self.assertEqual([e["event"] for e in events], ["delta", "delta", "sources", "done"])
        self.assertEqual(events[2]["data"]["sources"], [{"source": "norm.txt", "page": 6}])
        self.assertIn("retrieval_ms", events[3]["data"])
        self.assertIn("ttft_ms", events[3]["data"])
        self.assertIn("total_ms", events[3]["data"])

    def test_out_of_range_citation_falls_back_to_all_chunks(self):
        searcher = FakeSearch([
            {"chunk_id": 1, "source": "a.txt", "start_page": 4, "text": "条文A"},
            {"chunk_id": 2, "source": "a.txt", "start_page": 5, "text": "条文B"},
        ])

        class _OutOfRangeCiteGenerator:
            def generate(self, query, chunks):
                return "测试回答 [资料99]"

        result = RAGPipeline(searcher, _OutOfRangeCiteGenerator()).run("问题", source_filter=" a.txt ")
        self.assertEqual(searcher.last_source_filter, "a.txt")
        self.assertEqual(
            result["sources"],
            [{"source": "a.txt", "page": 4}, {"source": "a.txt", "page": 5}],
        )

    def test_run_stream_empty_results_and_sync_fallback(self):
        empty_events = list(RAGPipeline(FakeSearch([]), FakeGenerator()).run_stream("无命中问题"))
        self.assertEqual([e["event"] for e in empty_events], ["delta", "sources", "done"])
        self.assertEqual(empty_events[0]["data"]["text"], "未找到相关内容。")
        self.assertEqual(empty_events[1]["data"]["sources"], [])
        self.assertEqual(empty_events[2]["data"]["ttft_ms"], 0.0)

        searcher = FakeSearch([{"chunk_id": 1, "source": "a.txt", "start_page": 6, "text": "条文"}])
        events = list(RAGPipeline(searcher, FakeGenerator()).run_stream("有命中问题"))
        self.assertEqual([e["event"] for e in events], ["delta", "sources", "done"])
        self.assertEqual(events[1]["data"]["sources"], [{"source": "a.txt", "page": 6}])

    def test_run_with_metrics_returns_hit_count_and_timings(self):
        empty_res, empty_metrics = RAGPipeline(FakeSearch([]), FakeGenerator()).run_with_metrics("空查询")
        self.assertEqual(empty_res["sources"], [])
        self.assertEqual(empty_metrics["hit_count"], 0)
        self.assertEqual(empty_metrics["ttft_ms"], 0.0)
        self.assertGreaterEqual(empty_metrics["retrieval_ms"], 0.0)

        searcher = FakeSearch([
            {"chunk_id": 1, "source": "a.txt", "start_page": 6, "text": "条文1"},
            {"chunk_id": 2, "source": "a.txt", "start_page": 7, "text": "条文2"},
        ])
        res, metrics = RAGPipeline(searcher, FakeGenerator()).run_with_metrics("有结果")
        self.assertEqual(res["sources"], [{"source": "a.txt", "page": 6}])
        self.assertEqual(metrics["hit_count"], 2)
        self.assertGreaterEqual(metrics["total_ms"], metrics["retrieval_ms"])


if __name__ == "__main__":
    unittest.main()
