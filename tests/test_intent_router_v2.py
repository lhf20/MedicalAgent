"""Tests for rule-first, contextual LLM-fallback intent routing."""

import unittest

from app.agents.intent_router import classify_intent


class IntentRouterV2Tests(unittest.TestCase):
    def test_clear_medical_question_uses_rule_router(self) -> None:
        calls: list[str] = []
        intent = classify_intent("SUVmax 是什么？", llm_classifier=lambda prompt: calls.append(prompt) or "{}")
        self.assertEqual(intent, "medical_qa")
        self.assertEqual(calls, [])

    def test_specific_petct_query_uses_rule_router(self) -> None:
        self.assertEqual(
            classify_intent("PETCT-DEMO-001右肺上叶SUVmax是多少？"),
            "petct_query",
        )

    def test_greeting_uses_rule_router(self) -> None:
        self.assertEqual(classify_intent("你好"), "general_chat")

    def test_obviously_unsupported_request_uses_rule_router(self) -> None:
        self.assertEqual(classify_intent("帮我预测明天股票"), "unsupported")

    def test_ambiguous_request_uses_llm_with_history(self) -> None:
        captured: list[str] = []

        def classify(prompt: str) -> str:
            captured.append(prompt)
            return '{"intent": "medical_qa"}'

        intent = classify_intent(
            "能再解释一下吗？",
            conversation_history=[{"user": "SUVmax 是什么？", "assistant": "它是半定量指标。"}],
            llm_classifier=classify,
        )
        self.assertEqual(intent, "medical_qa")
        self.assertIn("SUVmax", captured[0])

    def test_invalid_llm_json_falls_back_safely(self) -> None:
        intent = classify_intent("能帮我看看吗？", llm_classifier=lambda _: "not-json")
        self.assertEqual(intent, "unsupported")

    def test_llm_failure_falls_back_safely(self) -> None:
        def fail(_: str) -> str:
            raise RuntimeError("temporary failure")

        self.assertEqual(classify_intent("再说说？", llm_classifier=fail), "unsupported")
