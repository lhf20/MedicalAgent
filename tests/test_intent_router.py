"""Unit tests for deterministic intent recognition."""

import unittest

from app.agents.intent_router import classify_intent


class IntentRouterTests(unittest.TestCase):
    def test_petct_result_request_routes_to_tool(self) -> None:
        self.assertEqual(
            classify_intent("查询 PETCT-DEMO-001 右肺上叶 LESION-001 的 SUV"),
            "petct_query",
        )

    def test_medical_question_routes_to_rag(self) -> None:
        self.assertEqual(classify_intent("PET-CT 中 SUV 升高一定表示肿瘤吗？"), "medical_qa")
        self.assertEqual(classify_intent("  SUVMAX 是什么；  "), "medical_qa")

    def test_general_greeting_routes_to_chat(self) -> None:
        self.assertEqual(classify_intent("你好，请介绍一下你自己"), "general_chat")
        self.assertEqual(classify_intent("  HELLO; "), "general_chat")

    def test_out_of_scope_question_is_unsupported(self) -> None:
        self.assertEqual(classify_intent("帮我预测明天的股票走势"), "unsupported")
        self.assertEqual(classify_intent("  如何学习 Python； "), "unsupported")
