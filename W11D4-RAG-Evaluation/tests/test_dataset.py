import json
import unittest
from pathlib import Path

class EvaluationDatasetTests(unittest.TestCase):
    def test_dataset_has_ten_questions(self):
        path = Path(__file__).resolve().parents[1] / "data" / "evaluation_dataset.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 10)

    def test_each_question_has_required_fields(self):
        path = Path(__file__).resolve().parents[1] / "data" / "evaluation_dataset.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            for field in ("id", "question", "reference", "source"):
                self.assertIn(field, item)
                self.assertTrue(item[field])

if __name__ == "__main__":
    unittest.main()
