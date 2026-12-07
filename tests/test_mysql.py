import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import create_app
from src.db import DatabaseManager, create_db_manager
from src.embed_chunks import sync_chunks_to_db
from src.rag_pipeline import RAGPipeline


class FakeSearch:
    def search(self, query, source_filter=None):
        return [
            {
                "chunk_id": 1,
                "source": "GB_50016.txt",
                "start_page": 12,
                "end_page": 12,
                "text": "防火分区最大允许建筑面积应符合规范要求。",
            }
        ]

    def list_sources(self):
        return ["GB_50016.txt"]


class FakeGenerator:
    def generate(self, query, chunks):
        return "防火分区应符合规范要求。[资料1]"

    def generate_stream(self, query, chunks):
        yield "防火分区应符合"
        yield "规范要求。[资料1]"


class DatabaseManagerTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseManager("sqlite:///:memory:")
        self.db.init_db()

    def test_upsert_document_and_chunks_is_idempotent(self):
        chunks_v1 = [
            {"chunk_id": 0, "source": "GB_50016.txt", "start_page": 1, "end_page": 1, "text": "第一版内容"}
        ]
        doc1 = self.db.upsert_document(
            source_name="GB_50016.txt",
            total_pages=10,
            chunk_count=1,
            vector_backend="chroma",
            chunks=chunks_v1,
        )
        self.assertEqual(doc1["chunk_count"], 1)

        chunks_v2 = [
            {"chunk_id": 0, "source": "GB_50016.txt", "start_page": 1, "end_page": 1, "text": "第二版内容A"},
            {"chunk_id": 1, "source": "GB_50016.txt", "start_page": 2, "end_page": 2, "text": "第二版内容B"},
        ]
        doc2 = self.db.upsert_document(
            source_name="GB_50016.txt",
            total_pages=12,
            chunk_count=2,
            vector_backend="chroma",
            chunks=chunks_v2,
        )
        self.assertEqual(doc2["total_pages"], 12)
        self.assertEqual(doc2["chunk_count"], 2)
        self.assertEqual(len(self.db.list_documents()), 1)
        loaded = self.db.load_chunks("GB_50016.txt")
        self.assertEqual([c["text"] for c in loaded], ["第二版内容A", "第二版内容B"])

    def test_sync_chunks_to_db_groups_by_source(self):
        all_chunks = [
            {"chunk_id": 0, "source": "a.txt", "start_page": 1, "end_page": 1, "text": ""},
            {"chunk_id": 1, "source": "a.txt", "start_page": 5, "end_page": 6, "text": "有效内容"},
        ]
        valid_chunks = [all_chunks[1]]
        docs = sync_chunks_to_db(all_chunks, valid_chunks, "numpy", self.db)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["source_name"], "a.txt")
        self.assertEqual(docs[0]["total_pages"], 6)
        self.assertEqual(docs[0]["chunk_count"], 1)

    def test_qa_log_crud_pagination_feedback_and_stats(self):
        id1 = self.db.create_qa_log(
            query="问题1",
            answer="答案1",
            sources=[{"source": "a.txt", "page": 3}],
            source_filter="a.txt",
            hit_count=2,
            retrieval_ms=10.5,
            ttft_ms=0.0,
            total_ms=100.0,
        )
        id2 = self.db.create_qa_log(
            query="问题2",
            answer="答案2",
            sources=[{"source": "b.txt", "page": 4}],
            source_filter="b.txt",
            hit_count=1,
            retrieval_ms=20.5,
            ttft_ms=50.0,
            total_ms=200.0,
        )

        self.db.update_feedback(id1, 1)
        self.db.update_feedback(id2, -1)
        self.assertIsNone(self.db.update_feedback(9999, 1))

        page1 = self.db.list_qa_logs(page=1, size=1)
        self.assertEqual(page1["total"], 2)
        self.assertEqual(len(page1["items"]), 1)
        self.assertEqual(page1["items"][0]["id"], id2)

        filtered = self.db.list_qa_logs(source_filter="a.txt", feedback=1)
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["items"][0]["query"], "问题1")

        stats = self.db.get_stats()
        self.assertEqual(stats["total_questions"], 2)
        self.assertEqual(stats["liked_count"], 1)
        self.assertEqual(stats["disliked_count"], 1)
        self.assertEqual(stats["avg_retrieval_ms"], 15.5)
        self.assertEqual(stats["avg_total_ms"], 150.0)

        # Cancel feedback (0) recalculates stats
        cancelled = self.db.update_feedback(id2, 0)
        self.assertEqual(cancelled["feedback"], 0)
        self.assertEqual(self.db.get_stats()["disliked_count"], 0)

    def test_db_validation_and_create_db_manager(self):
        self.assertIsNone(create_db_manager(dsn=""))
        created = create_db_manager(dsn="sqlite:///:memory:", echo=False)
        self.assertIsInstance(created, DatabaseManager)

        with self.assertRaises(ValueError):
            DatabaseManager("   ")
        with self.assertRaises(ValueError):
            self.db.upsert_document(source_name="   ", total_pages=1, chunk_count=1)
        with self.assertRaises(ValueError):
            self.db.list_qa_logs(page=0)
        with self.assertRaises(ValueError):
            self.db.list_qa_logs(size=101)
        with self.assertRaises(ValueError):
            self.db.update_feedback(1, 2)


class ApiWithDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseManager("sqlite:///:memory:")
        self.db.init_db()
        self.db.upsert_document(
            source_name="GB_50016.txt",
            total_pages=50,
            chunk_count=120,
            vector_backend="chroma",
        )
        pipeline = RAGPipeline(FakeSearch(), FakeGenerator())
        self.app = create_app(pipeline=pipeline, db_manager=self.db)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_and_documents_meta(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok", "database": "ok"})

        docs = self.client.get("/documents")
        self.assertEqual(docs.status_code, 200)
        self.assertEqual(docs.json(), {"documents": ["GB_50016.txt"]})

        meta = self.client.get("/documents/meta")
        self.assertEqual(meta.status_code, 200)
        self.assertEqual(meta.json()["documents"][0]["chunk_count"], 120)

    def test_chat_and_stream_persist_logs_and_support_feedback(self):
        res = self.client.post("/chat", json={"query": "防火分区怎么设置？", "source": "GB_50016.txt"})
        self.assertEqual(res.status_code, 200)

        stream_res = self.client.post("/chat/stream", json={"query": "流式问题"})
        self.assertEqual(stream_res.status_code, 200)

        history = self.client.get("/history?page=1&size=10")
        self.assertEqual(history.status_code, 200)
        data = history.json()
        self.assertEqual(data["total"], 2)
        latest_id = data["items"][0]["id"]
        self.assertEqual(data["items"][0]["query"], "流式问题")
        self.assertEqual(data["items"][1]["query"], "防火分区怎么设置？")

        fb = self.client.post(f"/history/{latest_id}/feedback", json={"feedback": 1})
        self.assertEqual(fb.status_code, 200)
        self.assertEqual(fb.json()["feedback"], 1)

        missing_fb = self.client.post("/history/99999/feedback", json={"feedback": -1})
        self.assertEqual(missing_fb.status_code, 404)

        stats = self.client.get("/history/stats")
        self.assertEqual(stats.status_code, 200)
        self.assertEqual(stats.json()["total_questions"], 2)
        self.assertEqual(stats.json()["liked_count"], 1)

    def test_db_write_failure_does_not_break_chat(self):
        with patch.object(self.db, "create_qa_log", side_effect=RuntimeError("db down")):
            res = self.client.post("/chat", json={"query": "测试容错"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("防火分区", res.json()["answer"])

            stream_res = self.client.post("/chat/stream", json={"query": "测试流式容错"})
            self.assertEqual(stream_res.status_code, 200)
            self.assertIn("event: done", stream_res.text)

    def test_history_endpoints_require_api_key_when_enabled(self):
        app = create_app(
            pipeline=RAGPipeline(FakeSearch(), FakeGenerator()),
            api_auth_token="secret",
            db_manager=self.db,
        )
        with TestClient(app) as client:
            self.assertEqual(client.get("/history").status_code, 401)
            self.assertEqual(client.get("/history/stats").status_code, 401)
            self.assertEqual(client.get("/documents/meta").status_code, 401)
            self.assertEqual(
                client.post("/history/1/feedback", json={"feedback": 1}).status_code, 401
            )
            ok = client.get("/history", headers={"X-API-Key": "secret"})
            self.assertEqual(ok.status_code, 200)

    def test_db_unavailable_and_health_fallback_behaviors(self):
        app_no_db = create_app(pipeline=RAGPipeline(FakeSearch(), FakeGenerator()), enable_db=False)
        with TestClient(app_no_db) as client:
            self.assertEqual(client.get("/documents/meta").status_code, 503)
            self.assertEqual(client.get("/history").status_code, 503)
            self.assertEqual(client.get("/history/stats").status_code, 503)
            self.assertEqual(client.post("/history/1/feedback", json={"feedback": 1}).status_code, 503)

        # Invalid feedback value returns 422
        self.assertEqual(self.client.post("/history/1/feedback", json={"feedback": 5}).status_code, 422)

        # /documents falls back to searcher.list_sources() if DB query fails
        with patch.object(self.db, "list_documents", side_effect=RuntimeError("db read err")):
            docs = self.client.get("/documents")
            self.assertEqual(docs.status_code, 200)
            self.assertEqual(docs.json(), {"documents": ["GB_50016.txt"]})

        # /health returns 503 when DB ping fails
        with patch.object(self.db, "ping", side_effect=RuntimeError("db ping err")):
            self.assertEqual(self.client.get("/health").status_code, 503)


if __name__ == "__main__":
    unittest.main()
