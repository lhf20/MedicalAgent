"""Offline tests for the fictional PET-CT query tool."""

import unittest

from app.tools.petct_result import query_petct_result


class PETCTResultToolTests(unittest.TestCase):
    def test_query_specific_lesion(self) -> None:
        result = query_petct_result("PETCT-DEMO-001", "右肺上叶", "LESION-001")
        self.assertTrue(result["found"])
        self.assertEqual(result["study_id"], "PETCT-DEMO-001")
        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["lesion_id"], "LESION-001")
        self.assertEqual(result["location"], "右肺上叶")
        self.assertEqual(result["suv_max"], 8.7)
        self.assertEqual(result["volume_cm3"], 4.2)
        self.assertEqual(result["results"][0]["lesion_id"], "LESION-001")
        self.assertEqual(result["results"][0]["suv_max"], 8.7)
        self.assertEqual(result["results"][0]["volume_cm3"], 4.2)

    def test_query_by_location_returns_multiple_lesions(self) -> None:
        result = query_petct_result("PETCT-DEMO-002", "肝右叶")
        self.assertTrue(result["found"])
        self.assertEqual(result["result_count"], 2)
        self.assertEqual([item["lesion_id"] for item in result["results"]], ["LESION-003", "LESION-004"])

    def test_unknown_study_returns_failure(self) -> None:
        result = query_petct_result("PETCT-DEMO-999", "右肺上叶")
        self.assertFalse(result["found"])
        self.assertEqual(result["error"], "study_not_found")
        self.assertEqual(result["results"], [])

    def test_unknown_location_returns_failure(self) -> None:
        result = query_petct_result("PETCT-DEMO-001", "左肾")
        self.assertFalse(result["found"])
        self.assertEqual(result["error"], "location_not_found")

    def test_unknown_lesion_returns_failure(self) -> None:
        result = query_petct_result("PETCT-DEMO-001", "右肺上叶", "LESION-999")
        self.assertFalse(result["found"])
        self.assertEqual(result["error"], "lesion_not_found")

    def test_invalid_parameters_return_failure(self) -> None:
        result = query_petct_result("", "右肺上叶")
        self.assertFalse(result["found"])
        self.assertTrue(result["error"].startswith("invalid_parameters:"))
