import json
import unittest
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8080"

class TestServing(unittest.TestCase):
    def test_health(self):
        with urlopen(BASE + "/ping", timeout=15) as response:
            self.assertEqual(response.status, 200)

    def test_prediction(self):
        payload = {
            "dataframe_split": {
                "columns": [
                    "sepal length (cm)", "sepal width (cm)",
                    "petal length (cm)", "petal width (cm)"
                ],
                "data": [[5.1, 3.5, 1.4, 0.2]]
            }
        }
        request = Request(
            BASE + "/invocations",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urlopen(request, timeout=30) as response:
            result = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertEqual(len(result["predictions"]), 1)
            print("Prediction:", result)

if __name__ == "__main__":
    unittest.main(verbosity=2)
