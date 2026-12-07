"""Offline multi-turn context tests for the LangGraph agent."""

import re
import unittest

from app.agents.graph import MedicalImagingAgent
from app.rag.workflow import RAGResponse, RAGRetrieval


class RecordingRAGWorkflow:
    def __init__(self) -> None:
        self.answer_queries: list[str] = []
        self.retrieve_queries: list[str] = []

    def answer(self, query: str) -> RAGResponse:
        self.answer_queries.append(query)
        return RAGResponse(context="[来源：suv.md]", answer=f"RAG 回答：{query}")

    def retrieve(self, query: str) -> RAGRetrieval:
        self.retrieve_queries.append(query)
        return RAGRetrieval(context="[来源：suv.md]\nSUVmax 是半定量指标。", chunk_count=1)


class ContextAwareFakeLLM:
    def __init__(self) -> None:
        self.extracted_queries: list[str] = []
        self.combined_queries: list[str] = []

    def chat(self, message: str) -> str:
        return f"聊天回答：{message}"

    def extract_petct_parameters(self, query: str) -> dict[str, str | None]:
        self.extracted_queries.append(query)
        study_match = re.search(r"PETCT-DEMO-\d+", query, re.IGNORECASE)
        location = (
            "右肺上叶" if "右肺上叶" in query
            else "肝右叶" if "肝右叶" in query
            else "左肾" if "左肾" in query
            else None
        )
        lesion_match = re.search(r"LESION-\d+", query, re.IGNORECASE)
        return {
            "study_id": study_match.group(0).upper() if study_match else None,
            "location": location,
            "lesion_id": lesion_match.group(0).upper() if lesion_match else None,
        }

    def answer_petct_result(self, query: str, tool_result: dict) -> str:
        return f"{tool_result['study_id']} {tool_result['location']} SUVmax={tool_result['suv_max']}"

    def answer_petct_with_rag(self, query: str, tool_result: dict, rag_context: str) -> str:
        self.combined_queries.append(query)
        return f"联合回答：found={tool_result['found']}；{rag_context}"


class MultiTurnContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rag = RecordingRAGWorkflow()
        self.llm = ContextAwareFakeLLM()
        self.agent = MedicalImagingAgent(self.rag, self.llm)

    def establish_first_lesion(self) -> None:
        self.agent.invoke("PETCT-DEMO-001 右肺上叶有一个病灶。")

    def test_second_turn_can_omit_study_and_location(self) -> None:
        self.establish_first_lesion()
        state = self.agent.invoke("SUVmax 是多少？")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn("PETCT-DEMO-001", self.llm.extracted_queries[-1])
        self.assertIn("右肺上叶", self.llm.extracted_queries[-1])

    def test_this_lesion_reference_uses_previous_lesion(self) -> None:
        self.establish_first_lesion()
        state = self.agent.invoke("这个病灶呢？")
        self.assertIn("LESION-001", state["resolved_query"])
        self.assertIn("SUVmax=8.7", state["final_answer"])

    def test_this_metric_reference_becomes_rag_query(self) -> None:
        self.establish_first_lesion()
        self.agent.invoke("这个病灶的 SUVmax 是多少？")
        state = self.agent.invoke("这个指标怎么理解？")
        self.assertEqual(state["intent"], "medical_qa")
        self.assertIn("SUVmax", self.rag.answer_queries[-1])
        self.assertNotIn("这个指标", self.rag.answer_queries[-1])

    def test_metric_reference_without_history_requests_clarification(self) -> None:
        state = self.agent.invoke("这个指标怎么理解？")
        self.assertEqual(state["intent"], "clarify")
        self.assertIn("哪个医学指标", state["final_answer"])
        self.assertEqual(self.rag.answer_queries, [])

    def test_switching_study_replaces_entity_context(self) -> None:
        self.establish_first_lesion()
        self.agent.invoke("PETCT-DEMO-002 肝右叶有一个病灶。")
        state = self.agent.invoke("这个病灶的 SUVmax 是多少？")
        self.assertEqual(state["intent"], "clarify")
        self.assertIn("多个病灶", state["final_answer"])

    def test_tool_and_rag_inherit_previous_context(self) -> None:
        self.establish_first_lesion()
        state = self.agent.invoke("这个病灶的 SUVmax 是多少？这个数值怎么理解？")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn("PETCT-DEMO-001", self.rag.retrieve_queries[-1])
        self.assertEqual(len(self.llm.combined_queries), 1)

    def test_history_is_bounded(self) -> None:
        for _ in range(9):
            state = self.agent.invoke("你好")
        self.assertEqual(len(state["conversation_history"]), 6)

    def test_failed_new_query_preserves_last_successful_result(self) -> None:
        self.establish_first_lesion()
        failed = self.agent.invoke("PETCT-DEMO-999 左肾病灶 SUVmax 是多少？")
        self.assertFalse(failed["tool_result"]["found"])
        self.assertEqual(self.agent._conversation_state["last_study_id"], "PETCT-DEMO-001")
        self.assertEqual(self.agent._conversation_state["last_location"], "右肺上叶")
        self.assertTrue(self.agent._conversation_state["last_petct_query_failed"])

    def test_explicit_follow_up_after_failure_uses_new_entity(self) -> None:
        self.establish_first_lesion()
        self.agent.invoke("PETCT-DEMO-999 左肾病灶 SUVmax 是多少？")
        state = self.agent.invoke("PETCT-DEMO-001 右肺上叶病灶的 SUVmax 是多少？")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn("PETCT-DEMO-001", state["resolved_query"])
        self.assertIn("右肺上叶", state["resolved_query"])
        self.assertFalse(self.agent._conversation_state["last_petct_query_failed"])

    def test_ambiguous_reference_after_failure_requests_clarification(self) -> None:
        self.establish_first_lesion()
        self.agent.invoke("PETCT-DEMO-999 左肾病灶 SUVmax 是多少？")
        state = self.agent.invoke("这个病灶的 SUVmax 是多少？")
        self.assertEqual(state["intent"], "clarify")
        self.assertIn("上一轮 PET-CT 查询未成功", state["final_answer"])

    def test_multiple_lesions_require_lesion_id_for_ambiguous_reference(self) -> None:
        self.agent.invoke("PETCT-DEMO-002 肝右叶有哪些病灶？")
        state = self.agent.invoke("这个病灶的 SUVmax 是多少？")
        self.assertEqual(state["intent"], "clarify")
        self.assertIn("多个病灶", state["final_answer"])

    def test_explicit_lesion_id_resolves_multiple_lesions(self) -> None:
        self.agent.invoke("PETCT-DEMO-002 肝右叶有哪些病灶？")
        state = self.agent.invoke("PETCT-DEMO-002 肝右叶 LESION-003 的 SUVmax 是多少？")
        self.assertEqual(state["intent"], "petct_query")
        self.assertIn("LESION-003", state["resolved_query"])
        self.assertIn("SUVmax=6.4", state["final_answer"])
