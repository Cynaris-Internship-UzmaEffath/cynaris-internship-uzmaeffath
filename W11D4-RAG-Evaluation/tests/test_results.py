import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class W11D4ResultsTests(unittest.TestCase):
    def test_dataset_contains_ten_questions(self):
        data = json.loads((ROOT / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data), 10)

    def test_baseline_evaluated_all_questions(self):
        path = ROOT / "results" / "retrieval_results.json"
        self.assertTrue(path.exists())
        results = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(results), 10)
        self.assertTrue(all("expected_source_retrieved" in row for row in results))

    def test_comparison_results(self):
        path = ROOT / "results" / "retrieval_comparison.json"
        self.assertTrue(path.exists())
        results = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(results["recall_at_3"], 1.0)
        self.assertEqual(results["recall_at_5"], 1.0)

if __name__ == "__main__":
    unittest.main()
