import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import load_dataset, select_reference_context


class RAGPipelineTests(unittest.TestCase):

    def test_dataset_has_ten_questions(self):
        self.assertEqual(len(load_dataset()), 10)

    def test_dataset_fields_are_present(self):
        for item in load_dataset():
            for field in ("id", "question", "reference", "source"):
                self.assertTrue(item.get(field))

    def test_reference_context_comes_from_expected_source(self):
        class FakeChunk:
            def __init__(self, text, source):
                self.page_content = text
                self.metadata = {"source": source}

        item = {
            "source": "01_artificial_intelligence.pdf",
            "reference": "Machine learning improves performance by learning patterns from data."
        }
        chunks = [
            FakeChunk(
                "Machine learning systems learn patterns from data and improve performance.",
                "01_artificial_intelligence.pdf"
            ),
            FakeChunk(
                "Encryption uses cryptographic keys to protect information.",
                "04_cybersecurity.pdf"
            )
        ]

        result = select_reference_context(item, chunks)
        self.assertIn("Machine learning", result)

    def test_missing_source_raises_error(self):
        item = {
            "source": "missing.pdf",
            "reference": "Example reference"
        }
        with self.assertRaises(ValueError):
            select_reference_context(item, [])


if __name__ == "__main__":
    unittest.main()
