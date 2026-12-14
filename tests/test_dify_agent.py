import json
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient

from src.agent import BuildingCodeAgent
from src.api import create_app
from src.db import DatabaseManager
from src.dify_adapter import (
    normalize_similarity_score,
    parse_knowledge_acl,
)
from src.rag_pipeline import RAGPipeline


class FakeMultiSourceSearch:
    def search(self, query, top_k=20, source_filter=None):
        items = [
            {
                "chunk_id": 1,
                "source": "GB_50016.txt",
                "start_page": 12,
                "end_page": 12,
                "text": "防火分区最大允许建筑面积应符合表 5.3.1 的规定。",
                "rerank_score": 2.0,
            },
            {
                "chunk_id": 2,
                "source": "internal_secret.txt",
                "start_page": 3,
                "end_page": 3,
                "text": "内部涉密规范内容。",
                "rerank_score": 3.5,
            },
        ]
        if source_filter:
            items = [item for item in items if item["source"] == source_filter]
        return items[:top_k]

    def list_sources(self):
        return ["GB_50016.txt", "internal_secret.txt"]


class FakeGenerator:
    def generate(self, query, chunks):
        return "防火分区需满足规范要求。[资料1]"


class _FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.function = SimpleNamespace(name=name, arguments=arguments)


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise RuntimeError("No more fake LLM responses")
        return self._responses.pop(0)


class _FakeOpenAIClient:
    def __init__(self, responses):
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def _msg_resp(content: str = "", tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ]
    )


class DifyAdapterAndApiTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = RAGPipeline(FakeMultiSourceSearch(), FakeGenerator())
        self.acl = parse_knowledge_acl(
            json.dumps(
                {
                    "public_codes": ["GB_50016.txt"],
                    "admin_codes": "*",
                }
            )
        )
        self.app = create_app(
            pipeline=self.pipeline,
            api_auth_token="dify-secret",
            enable_db=False,
            knowledge_acl=self.acl,
        )
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_normalize_similarity_score_ranges(self):
        high = normalize_similarity_score({"rerank_score": 5.0})
        low = normalize_similarity_score({"rerank_score": -5.0})
        self.assertGreater(high, 0.99)
        self.assertLess(low, 0.01)
        self.assertEqual(normalize_similarity_score({"vector_score": 1.2}), 1.0)

    def test_dify_retrieval_accepts_bearer_and_filters_by_acl(self):
        # 未带 Token 返回 401
        unauth = self.client.post(
            "/dify/retrieval",
            json={"knowledge_id": "public_codes", "query": "防火分区"},
        )
        self.assertEqual(unauth.status_code, 401)

        # Bearer Token + public_codes 只返回授权的 GB_50016.txt
        ok = self.client.post(
            "/dify/retrieval",
            headers={"Authorization": "Bearer dify-secret"},
            json={
                "knowledge_id": "public_codes",
                "query": "防火分区",
                "retrieval_setting": {"top_k": 5, "score_threshold": 0.5},
            },
        )
        self.assertEqual(ok.status_code, 200)
        records = ok.json()["records"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["title"], "GB_50016.txt")
        self.assertGreater(records[0]["score"], 0.8)
        self.assertEqual(records[0]["metadata"]["start_page"], 12)

        # /retrieval 根路径别名同样生效，admin_codes 可访问全部
        admin_res = self.client.post(
            "/retrieval",
            headers={"X-API-Key": "dify-secret"},
            json={"knowledge_id": "admin_codes", "query": "规范"},
        )
        self.assertEqual(admin_res.status_code, 200)
        self.assertEqual(len(admin_res.json()["records"]), 2)

    def test_dify_retrieval_blocks_unauthorized_knowledge_or_source(self):
        denied_kid = self.client.post(
            "/dify/retrieval",
            headers={"Authorization": "Bearer dify-secret"},
            json={"knowledge_id": "unknown_group", "query": "防火分区"},
        )
        self.assertEqual(denied_kid.status_code, 403)

        denied_source = self.client.post(
            "/dify/retrieval",
            headers={"Authorization": "Bearer dify-secret"},
            json={
                "knowledge_id": "public_codes",
                "query": "内部规范",
                "metadata_condition": {"source": "internal_secret.txt"},
            },
        )
        self.assertEqual(denied_source.status_code, 403)


class MultiTurnAgentTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseManager("sqlite:///:memory:")
        self.db.init_db()
        self.db.upsert_document(
            source_name="GB_50016.txt",
            total_pages=50,
            chunk_count=10,
            vector_backend="chroma",
        )
        self.pipeline = RAGPipeline(FakeMultiSourceSearch(), FakeGenerator())

    def test_agent_multi_turn_rewrite_and_rag_tool_call(self):
        fake_client = _FakeOpenAIClient(
            [
                # 1. rewrite_query 输出改写后问题
                _msg_resp(content="GB 50016 防火分区最大允许建筑面积怎么规定？"),
                # 2. Agent 第 1 步决定调用 search_building_code 工具
                _msg_resp(
                    tool_calls=[
                        _FakeToolCall(
                            "call_1",
                            "search_building_code",
                            json.dumps(
                                {
                                    "query": "GB 50016 防火分区最大允许建筑面积",
                                    "source_filter": "GB_50016.txt",
                                }
                            ),
                        )
                    ]
                ),
                # 3. Agent 拿到检索结果生成最终回答
                _msg_resp(content="应符合表 5.3.1 的规定。[资料1]"),
            ]
        )
        agent = BuildingCodeAgent(
            pipeline=self.pipeline, db_manager=self.db, client=fake_client
        )
        app = create_app(pipeline=self.pipeline, api_auth_token="", db_manager=self.db, agent=agent)

        with TestClient(app) as client:
            res = client.post(
                "/agent/chat",
                json={
                    "query": "那它的最大面积怎么规定？",
                    "history": [
                        {"role": "user", "content": "介绍一下 GB_50016 的防火分区"},
                        {"role": "assistant", "content": "防火分区需按规范划分。"},
                    ],
                },
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()
            self.assertEqual(
                payload["rewritten_query"],
                "GB 50016 防火分区最大允许建筑面积怎么规定？",
            )
            self.assertEqual(payload["tools_used"], ["search_building_code"])
            self.assertEqual(payload["sources"], [{"source": "GB_50016.txt", "page": 12}])

            # 验证已异步落库到 qa_logs
            history = client.get("/history").json()
            self.assertEqual(history["total"], 1)
            self.assertEqual(history["items"][0]["query"], "那它的最大面积怎么规定？")

    def test_agent_can_query_mysql_stats_tool(self):
        fake_client = _FakeOpenAIClient(
            [
                _msg_resp(tool_calls=[_FakeToolCall("call_stats", "get_qa_statistics", "{}")]),
                _msg_resp(content="当前共有 1 份规范文档。"),
            ]
        )
        agent = BuildingCodeAgent(
            pipeline=self.pipeline, db_manager=self.db, client=fake_client
        )
        result = agent.run("目前知识库有多少文档？")
        self.assertEqual(result["tools_used"], ["get_qa_statistics"])
        self.assertIn("1 份", result["answer"])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
