import unittest
from fastapi.testclient import TestClient

from src.api import create_app
from src.rag_pipeline import RAGPipeline


class FakeSearch:
    def __init__(self):
        self.last_source_filter = None

    def search(self, query, source_filter=None):
        self.last_source_filter = source_filter
        return [{
            "chunk_id": 1,
            "source": "code.pdf",
            "start_page": 7,
            "end_page": 7,
            "text": "测试资料",
        }]

    def list_sources(self):
        return ["code.pdf"]


class FakeGenerator:
    def generate(self, query, chunks):
        return "测试回答 [资料1]"

    def generate_stream(self, query, chunks):
        yield "测试"
        yield "回答 [资料1]"


class ApiTests(unittest.TestCase):
    def setUp(self):
        pipeline = RAGPipeline(FakeSearch(), FakeGenerator())
        self.client = TestClient(create_app(pipeline=pipeline, api_auth_token="", enable_db=False))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_chat_returns_answer_and_sources(self):
        response = self.client.post("/chat", json={"query": "問題？"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "测试回答 [资料1]")
        self.assertEqual(response.json()["sources"], [{"source": "code.pdf", "page": 7}])

    def test_blank_query_is_rejected(self):
        response = self.client.post("/chat", json={"query": "   "})
        self.assertEqual(response.status_code, 422)

    def test_documents_endpoint(self):
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"documents": ["code.pdf"]})


    def test_chat_stream_endpoint(self):
        response = self.client.post("/chat/stream", json={"query": "问题？"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        body = response.text
        self.assertIn("event: delta", body)
        self.assertIn("event: sources", body)
        self.assertIn("event: done", body)
        self.assertIn("code.pdf", body)



class ApiAuthTests(unittest.TestCase):
    def setUp(self):
        pipeline = RAGPipeline(FakeSearch(), FakeGenerator())
        self.client = TestClient(
            create_app(pipeline=pipeline, api_auth_token="secret-token", enable_db=False)
        )
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_remains_accessible_without_api_key(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

    def test_chat_requires_valid_api_key_when_enabled(self):
        res_missing = self.client.post("/chat", json={"query": "问题？"})
        self.assertEqual(res_missing.status_code, 401)

        res_wrong = self.client.post(
            "/chat", json={"query": "问题？"}, headers={"X-API-Key": "wrong"}
        )
        self.assertEqual(res_wrong.status_code, 401)

        res_ok = self.client.post(
            "/chat", json={"query": "问题？"}, headers={"X-API-Key": "secret-token"}
        )
        self.assertEqual(res_ok.status_code, 200)

    def test_documents_and_stream_require_api_key_when_enabled(self):
        self.assertEqual(self.client.get("/documents").status_code, 401)
        self.assertEqual(self.client.post("/chat/stream", json={"query": "问题？"}).status_code, 401)

        docs_ok = self.client.get("/documents", headers={"X-API-Key": "secret-token"})
        self.assertEqual(docs_ok.status_code, 200)
        stream_ok = self.client.post(
            "/chat/stream",
            json={"query": "问题？"},
            headers={"X-API-Key": "secret-token"},
        )
        self.assertEqual(stream_ok.status_code, 200)


class ApiErrorAndFilterTests(unittest.TestCase):
    def test_chat_passes_source_filter_and_handles_errors(self):
        searcher = FakeSearch()
        pipeline = RAGPipeline(searcher, FakeGenerator())
        app = create_app(pipeline=pipeline, api_auth_token="", enable_db=False)
        with TestClient(app) as client:
            res = client.post("/chat", json={"query": "问题？", "source": "code.pdf"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(searcher.last_source_filter, "code.pdf")

            app.state.rag_pipeline = None
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.get("/documents").status_code, 503)
            self.assertEqual(client.post("/chat", json={"query": "问题？"}).status_code, 503)
            self.assertEqual(client.post("/chat/stream", json={"query": "问题？"}).status_code, 503)

    def test_chat_and_stream_map_runtime_error(self):
        class _BrokenPipeline:
            def run(self, query, source_filter=None):
                raise RuntimeError("boom")

            def run_stream(self, query, source_filter=None):
                raise RuntimeError("stream boom")
                yield  # pragma: no cover

        app = create_app(pipeline=_BrokenPipeline(), api_auth_token="", enable_db=False)
        with TestClient(app) as client:
            res = client.post("/chat", json={"query": "问题？"})
            self.assertEqual(res.status_code, 502)

            stream_res = client.post("/chat/stream", json={"query": "问题？"})
            self.assertEqual(stream_res.status_code, 200)
            self.assertIn("event: error", stream_res.text)
            self.assertIn("RAG 检索或生成服务异常", stream_res.text)


if __name__ == "__main__":
    unittest.main()
