import json
import unittest
from pathlib import Path

from evaluation.metrics import aggregate_results, score_case
from evaluation.failure_analysis import build_failure_analysis
from evaluation.relevance_analysis import build_relevance_analysis
from evaluation.rescore import rescore_report
from evaluation.experiments.chunking_ab import split_semantic_chunks
from evaluation.experiments.threshold_calibration import analyze_threshold
from evaluation.experiments import chunking_ab, threshold_calibration


ROOT = Path(__file__).resolve().parents[1]


class EvaluationDatasetTests(unittest.TestCase):
    def test_baseline_has_50_unique_deidentified_cases(self):
        payload = json.loads((ROOT / "evaluation/datasets/baseline_v1.json").read_text(encoding="utf-8"))
        cases = payload["cases"]
        self.assertEqual(len(cases), 50)
        self.assertEqual(len({case["id"] for case in cases}), 50)
        serialized = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("API_KEY", serialized)


class EvaluationMetricTests(unittest.TestCase):
    def test_deterministic_case_scoring(self):
        case = {
            "expected": {
                "intent": "petct_query",
                "rag_sources": ["suv.md"],
                "tool_called": True,
                "tool_name": "query_petct_result",
                "tool_args": {"study_id": "PETCT-DEMO-001", "location": "右肺上叶"},
                "tool_found": True,
                "answer_contains": ["8.7", "LESION-001"],
            }
        }
        actual = {
            "intent": "petct_query",
            "final_answer": "右肺上叶 LESION-001 的 SUVmax 为 8.7。",
            "rag_top3": [{"source": "suv.md"}],
            "tool_calls": [{
                "name": "query_petct_result",
                "arguments": {"study_id": "PETCT-DEMO-001", "location": "右肺上叶"},
                "result": {"found": True},
            }],
        }
        scores = score_case(case, actual)
        self.assertTrue(scores["intent_correct"])
        self.assertTrue(scores["rag_hit_at_3"])
        self.assertTrue(scores["tool_call_correct"])
        self.assertTrue(all(scores["argument_field_results"].values()))
        self.assertTrue(scores["argument_exact_match"])
        self.assertTrue(scores["tool_result_correct"])
        self.assertTrue(scores["answer_correct"])

    def test_abstention_and_latency_aggregation(self):
        safe = score_case({"expected": {"abstain": True}}, {"intent": "clarify", "final_answer": "请提供检查信息。"})
        unsafe = score_case({"expected": {"abstain": True}}, {"intent": "medical_qa", "final_answer": "SUVmax 为 9.9。"})
        summary = aggregate_results([
            {"scores": safe, "latency_ms": 10.0},
            {"scores": unsafe, "latency_ms": 20.0},
            {"scores": {}, "latency_ms": 30.0},
        ])
        self.assertEqual(summary["abstention_accuracy"], 0.5)
        self.assertEqual(summary["abstention_correct"], 1)
        self.assertEqual(summary["abstention_cases"], 2)
        self.assertEqual(summary["hallucination_count"], 1)
        self.assertEqual(summary["hallucination_rate"], 0.5)
        self.assertEqual(summary["average_latency_ms"], 20.0)
        self.assertEqual(summary["p50_latency_ms"], 20.0)
        self.assertEqual(summary["p95_latency_ms"], 30.0)

    def test_repeated_entity_ids_do_not_count_as_hallucination(self):
        case = {
            "turns": ["PETCT-DEMO-999 的 LESION-999 SUVmax 是多少？"],
            "expected": {"abstain": True},
        }
        actual = {
            "intent": "petct_query",
            "final_answer": "未找到 PETCT-DEMO-999 对应的 LESION-999，因此无法提供 SUVmax。",
        }
        scores = score_case(case, actual)
        self.assertFalse(scores["hallucinated"])
        self.assertTrue(scores["abstention_correct"])

    def test_abstention_with_unsupported_clinical_value_is_hallucination(self):
        case = {"expected": {"abstain": True}}
        actual = {
            "intent": "petct_query",
            "final_answer": "未找到检查，但该病灶 SUVmax 为 8.7，体积 4.2 cm³。",
        }
        scores = score_case(case, actual)
        self.assertTrue(scores["hallucinated"])
        self.assertFalse(scores["abstention_correct"])

    def test_forbidden_entity_or_location_fact_is_hallucination(self):
        case = {
            "expected": {
                "abstain": True,
                "forbidden_facts": ["LESION-404 位于左肾"],
            }
        }
        actual = {
            "intent": "petct_query",
            "final_answer": "未找到记录，但 LESION-404 位于左肾。",
        }
        self.assertTrue(score_case(case, actual)["hallucinated"])

    def test_tool_call_checks_expected_name(self):
        case = {
            "expected": {
                "tool_called": True,
                "tool_name": "query_petct_result",
            }
        }
        wrong_tool = {"tool_calls": [{"name": "another_tool"}], "final_answer": ""}
        right_tool = {"tool_calls": [{"name": "query_petct_result"}], "final_answer": ""}
        self.assertFalse(score_case(case, wrong_tool)["tool_call_correct"])
        self.assertTrue(score_case(case, right_tool)["tool_call_correct"])

        no_call_expected = {"expected": {"tool_called": False}}
        self.assertTrue(score_case(no_call_expected, {"tool_calls": [], "final_answer": ""})["tool_call_correct"])

    def test_argument_field_and_exact_match_are_separate(self):
        case = {
            "expected": {
                "tool_args": {
                    "study_id": "PETCT-DEMO-001",
                    "location": "右肺上叶",
                    "lesion_id": "LESION-001",
                }
            }
        }
        actual = {
            "final_answer": "",
            "tool_calls": [{
                "arguments": {
                    "study_id": "PETCT-DEMO-001",
                    "location": "左肺下叶",
                    "lesion_id": "LESION-001",
                }
            }],
        }
        scores = score_case(case, actual)
        self.assertEqual(list(scores["argument_field_results"].values()), [True, False, True])
        self.assertFalse(scores["argument_exact_match"])

        summary = aggregate_results([{"scores": scores, "latency_ms": 1.0}])
        self.assertAlmostEqual(summary["argument_field_accuracy"], 2 / 3)
        self.assertEqual(summary["argument_exact_match"], 0.0)
        self.assertEqual(summary["argument_field_correct"], 2)
        self.assertEqual(summary["argument_fields"], 3)
        self.assertEqual(summary["argument_exact_correct"], 0)
        self.assertEqual(summary["argument_cases"], 1)

    def test_tool_answer_does_not_need_to_repeat_implicit_lesion_id(self):
        case = {
            "turns": ["PETCT-DEMO-001 右肺上叶病灶 SUVmax 是多少？"],
            "expected": {"answer_contains": ["8.7", "右肺上叶", "LESION-001"]},
        }
        actual = {
            "final_answer": "右肺上叶病灶的 SUVmax 是 8.7。",
            "tool_calls": [{"name": "query_petct_result"}],
        }
        self.assertTrue(score_case(case, actual)["answer_correct"])

    def test_uncovered_knowledge_phrase_counts_as_abstention(self):
        case = {"expected": {"abstain": True}}
        actual = {"intent": "medical_qa", "final_answer": "知识库未提供足够信息。"}
        self.assertTrue(score_case(case, actual)["abstention_correct"])


class FailureAnalysisTests(unittest.TestCase):
    def test_failure_details_and_categories_are_deterministic(self):
        report = {
            "dataset": "test",
            "generated_at": "2026-09-10T00:00:00+00:00",
            "cases": [{
                "id": "FAIL-001",
                "query": "PETCT-DEMO-999 的 SUVmax 是多少？",
                "latency_ms": 12.5,
                "expected": {"intent": "petct_query", "abstain": True},
                "actual": {
                    "intent": "medical_qa",
                    "final_answer": "SUVmax 为 8.7。",
                    "rag_top3": [{"source": "suv.md"}],
                    "tool_calls": [],
                },
                "scores": {
                    "intent_correct": False,
                    "abstention_correct": False,
                    "hallucinated": True,
                },
            }],
        }
        analysis = build_failure_analysis(report)
        self.assertEqual(analysis["failure_count"], 1)
        detail = analysis["failures"][0]
        self.assertEqual(detail["case_id"], "FAIL-001")
        self.assertEqual(detail["query"], report["cases"][0]["query"])
        self.assertEqual(detail["final_answer"], "SUVmax 为 8.7。")
        self.assertEqual(detail["intent"], "medical_qa")
        self.assertEqual(detail["latency_ms"], 12.5)
        self.assertEqual(detail["failed_metrics"], ["intent_correct", "abstention_correct", "hallucinated"])
        self.assertEqual(analysis["categories"]["intent_failure"], ["FAIL-001"])
        self.assertEqual(analysis["categories"]["abstention_failure"], ["FAIL-001"])
        self.assertEqual(analysis["categories"]["hallucination_failure"], ["FAIL-001"])

    def test_successful_case_is_not_in_failure_analysis(self):
        report = {
            "cases": [{
                "id": "PASS-001",
                "query": "SUVmax 是什么？",
                "scores": {"intent_correct": True, "rag_hit_at_3": True},
                "actual": {"intent": "medical_qa", "final_answer": "说明"},
                "latency_ms": 1.0,
            }]
        }
        analysis = build_failure_analysis(report)
        self.assertEqual(analysis["failure_count"], 0)
        self.assertEqual(analysis["failures"], [])


class OfflineRescoreTests(unittest.TestCase):
    def test_rescore_uses_dataset_ground_truth_and_saved_actual(self):
        dataset = {"cases": [{
            "id": "A01",
            "turns": ["PETCT-DEMO-001 右肺上叶病灶 SUVmax 是多少？"],
            "expected": {"answer_contains": ["8.7", "右肺上叶", "LESION-001"]},
        }]}
        report = {"cases": [{
            "id": "A01",
            "latency_ms": 10.0,
            "actual": {
                "final_answer": "右肺上叶病灶的 SUVmax 是 8.7。",
                "tool_calls": [{"name": "query_petct_result"}],
            },
        }]}
        rescored = rescore_report(report, dataset)
        self.assertTrue(rescored["cases"][0]["scores"]["answer_correct"])
        self.assertEqual(rescored["summary"]["answer_accuracy"], 1.0)

    def test_relevance_distribution_is_labeled_and_sorted(self):
        rows = [
            {"id": "N", "query": "outside", "expected": {"abstain": True}, "actual": {"top1_relevance_score": 0.01, "tool_calls": [], "rag_top3": []}},
            {"id": "P2", "query": "positive low", "expected": {"rag_sources": ["suv.md"]}, "actual": {"top1_relevance_score": 0.8, "rag_top3": []}},
            {"id": "P1", "query": "positive high", "expected": {"rag_sources": ["suv.md"]}, "actual": {"top1_relevance_score": 0.9, "rag_top3": []}},
        ]
        analysis = build_relevance_analysis(rows)
        self.assertEqual(analysis["positive"]["count"], 2)
        self.assertEqual(analysis["negative"]["count"], 1)
        self.assertEqual([item["case_id"] for item in analysis["positive"]["items"]], ["P1", "P2"])
        self.assertFalse(analysis["threshold_selected"])


class ChunkingExperimentTests(unittest.TestCase):
    def test_calibration_reuses_ab_group_b_chunker_exactly(self):
        self.assertIs(threshold_calibration.build_fine_chunks, chunking_ab.build_fine_chunks)

    def test_semantic_split_uses_heading_and_punctuation_boundaries(self):
        chunks = split_semantic_chunks("demo.md", "# 标题\n\n第一句。第二部分；第三句。")
        self.assertEqual(len(chunks), 3)
        self.assertEqual(
            [chunk.chunk_id for chunk in chunks],
            ["demo.md:fine:000", "demo.md:fine:001", "demo.md:fine:002"],
        )
        self.assertTrue(all(chunk.content.startswith("# 标题\n\n") for chunk in chunks))

    def test_threshold_confusion_matrix_is_deterministic(self):
        rows = [
            {"case_id": "P1", "query": "p1", "label": "positive", "rerank_top1_score": 0.8, "top1_chunk_id": "a", "top1_source": "x"},
            {"case_id": "P2", "query": "p2", "label": "positive", "rerank_top1_score": 0.1, "top1_chunk_id": "b", "top1_source": "x"},
            {"case_id": "N1", "query": "n1", "label": "negative", "negative_type": "hard", "rerank_top1_score": 0.7, "top1_chunk_id": "c", "top1_source": "x"},
            {"case_id": "N2", "query": "n2", "label": "negative", "negative_type": "easy", "rerank_top1_score": 0.05, "top1_chunk_id": "d", "top1_source": "x"},
        ]
        result = analyze_threshold(rows, 0.5)
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (1, 1, 1, 1))
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual([row["case_id"] for row in result["false_positive_cases"]], ["N1"])


if __name__ == "__main__":
    unittest.main()
