"""LangGraph routing tests that do not call external APIs."""

import unittest

from app.agents.graph import MedicalImagingAgent
from app.rag.workflow import RAGResponse


class FakeRAGWorkflow:
    def answer(self, query: str) -> RAGResponse:
        return RAGResponse(context="[来源：test.md]\nPET-CT 知识", answer=f"RAG 回答：{query}")


class FakeLLMClient:
    def chat(self, message: str) -> str:
        return f"聊天回答：{message}"


class AgentGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = MedicalImagingAgent(FakeRAGWorkflow(), FakeLLMClient())

    def test_medical_question_uses_rag_node(self) -> None:
        state = self.agent.invoke("CT 检查主要用于什么？")
        self.assertEqual(state["intent"], "medical_qa")
        self.assertIn("PET-CT 知识", state["retrieved_context"])
        self.assertTrue(state["final_answer"].startswith("RAG 回答"))

    def test_general_chat_uses_chat_node(self) -> None:
        state = self.agent.invoke("你好")
        self.assertEqual(state["intent"], "general_chat")
        self.assertEqual(state["retrieved_context"], "")
        self.assertTrue(state["final_answer"].startswith("聊天回答"))

    def test_unsupported_question_uses_safe_fallback(self) -> None:
        state = self.agent.invoke("帮我预测明天的股票走势")
        self.assertEqual(state["intent"], "unsupported")
        self.assertEqual(state["retrieved_context"], "")
        self.assertIn("仅支持医学影像知识问答", state["final_answer"])
