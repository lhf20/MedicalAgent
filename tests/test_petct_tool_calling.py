"""Offline LangGraph tests for PET-CT Tool Calling."""

import unittest

from app.agents.graph import MedicalImagingAgent
from app.rag.workflow import RAGResponse, RAGRetrieval


class FakeRAGWorkflow:
    def answer(self, query: str) -> RAGResponse:
        return RAGResponse(context="[来源：test.md]", answer=f"RAG 回答：{query}")

    def retrieve(self, query: str) -> RAGRetrieval:
        return RAGRetrieval(context="[来源：suv.md]\nSUV 可用于半定量描述摄取。", chunk_count=1)


class FakeLLMClient:
    def __init__(self, parameters: dict[str, str | None] | None = None) -> None:
        self.parameters = parameters or {}
        self.petct_answer_calls = 0
        self.petct_rag_answer_calls = 0

    def chat(self, message: str) -> str:
        return f"聊天回答：{message}"

    def extract_petct_parameters(self, query: str) -> dict[str, str | None]:
        return self.parameters

    def answer_petct_result(self, query: str, tool_result: dict) -> str:
        self.petct_answer_calls += 1
        return f"基于 Tool 的回答：{tool_result['study_id']}"

    def answer_petct_with_rag(self, query: str, tool_result: dict, rag_context: str) -> str:
        self.petct_rag_answer_calls += 1
        return f"基于 Tool + RAG 的回答：found={tool_result['found']}"


class PETCTToolCallingTests(unittest.TestCase):
    def make_agent(self, parameters: dict[str, str | None]) -> tuple[MedicalImagingAgent, FakeLLMClient]:
        client = FakeLLMClient(parameters)
        return MedicalImagingAgent(FakeRAGWorkflow(), client), client

    def test_natural_language_petct_query_calls_tool(self) -> None:
        agent, client = self.make_agent(
            {"study_id": "PETCT-DEMO-001", "location": "右肺上叶", "lesion_id": "LESION-001"}
        )
        state = agent.invoke("查询 PETCT-DEMO-001 右肺上叶 LESION-001 的 SUV")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn('"found": true', state["retrieved_context"])
        self.assertIn("基于 Tool 的回答", state["final_answer"])
        self.assertEqual(client.petct_answer_calls, 1)

    def test_fact_and_explanation_uses_tool_and_rag(self) -> None:
        agent, client = self.make_agent(
            {"study_id": "PETCT-DEMO-001", "location": "右肺上叶", "lesion_id": None}
        )
        state = agent.invoke("PETCT-DEMO-001 右肺上叶病灶的 SUVmax 是多少？这个数值怎么理解？")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn("Tool Result（当前检查/病灶事实）", state["retrieved_context"])
        self.assertIn("RAG Context（一般医学知识）", state["retrieved_context"])
        self.assertEqual(client.petct_rag_answer_calls, 1)

    def test_study_and_location_query_calls_tool(self) -> None:
        agent, _ = self.make_agent(
            {"study_id": "PETCT-DEMO-002", "location": "肝右叶", "lesion_id": None}
        )
        state = agent.invoke("查询 PETCT-DEMO-002 肝右叶的 PET-CT 结果")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn('"result_count": 2', state["retrieved_context"])

    def test_tool_no_result_does_not_call_llm_answer(self) -> None:
        agent, client = self.make_agent(
            {"study_id": "PETCT-DEMO-001", "location": "左肾", "lesion_id": None}
        )
        state = agent.invoke("PETCT-DEMO-001 左肾病灶 SUVmax 是多少？")
        self.assertIn("location_not_found", state["final_answer"])
        self.assertEqual(client.petct_answer_calls, 0)

    def test_tool_no_result_with_explanation_still_uses_rag(self) -> None:
        agent, client = self.make_agent(
            {"study_id": "PETCT-DEMO-999", "location": "右肺上叶", "lesion_id": None}
        )
        state = agent.invoke("PETCT-DEMO-999 的 SUVmax 是多少？SUVmax 一般用于反映什么？")
        self.assertIn('"found": false', state["retrieved_context"])
        self.assertIn("RAG Context（一般医学知识）", state["retrieved_context"])
        self.assertEqual(client.petct_rag_answer_calls, 1)

    def test_missing_required_information_skips_tool(self) -> None:
        agent, client = self.make_agent({"study_id": None, "location": "右肺上叶", "lesion_id": None})
        state = agent.invoke("查询 PET-CT 结果")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn("study_id 和 location", state["final_answer"])
        self.assertEqual(client.petct_answer_calls, 0)

    def test_general_medical_question_still_uses_rag(self) -> None:
        agent, _ = self.make_agent({})
        state = agent.invoke("SUVmax 是什么？")
        self.assertEqual(state["intent"], "medical_qa")
        self.assertTrue(state["final_answer"].startswith("RAG 回答"))

    def test_general_chat_still_uses_chat_node(self) -> None:
        agent, _ = self.make_agent({})
        state = agent.invoke("你好")
        self.assertEqual(state["intent"], "general_chat")
        self.assertTrue(state["final_answer"].startswith("聊天回答"))
