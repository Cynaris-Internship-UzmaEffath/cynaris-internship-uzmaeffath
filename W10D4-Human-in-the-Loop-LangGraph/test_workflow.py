import unittest

from main import build_graph, classify_node
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command


class TestHumanInTheLoopWorkflow(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.checkpointer_context = SqliteSaver.from_conn_string(":memory:")
        cls.checkpointer = cls.checkpointer_context.__enter__()
        cls.app = build_graph(cls.checkpointer)

    @classmethod
    def tearDownClass(cls):
        cls.checkpointer_context.__exit__(None, None, None)

    def test_five_classification_categories(self):
        cases = [
            ("I forgot my password", "account", True),
            ("There is a phishing attack", "security", True),
            ("Delete my account", "account", True),
            ("Help me debug Python code", "technical", False),
            ("Tell me a fun fact", "general", False),
        ]

        for message, category, approval in cases:
            with self.subTest(message=message):
                result = classify_node({"user_input": message})
                self.assertEqual(result["category"], category)
                self.assertEqual(result["approval_required"], approval)

    def test_technical_request_routes_automatically(self):
        result = self.run_request("Help me debug Python code", "technical")
        self.assertFalse(result["approval_required"])
        self.assertTrue(result["response"])

    def test_general_request_routes_automatically(self):
        result = self.run_request("Tell me a fun fact", "general")
        self.assertFalse(result["approval_required"])
        self.assertTrue(result["response"])

    def test_human_approval_resumes_workflow(self):
        config = {"configurable": {"thread_id": "test-approval"}}
        self.app.invoke(self.initial_state("delete my account"), config)

        snapshot = self.app.get_state(config)
        self.assertTrue(any(task.interrupts for task in snapshot.tasks))

        result = self.app.invoke(Command(resume="approve"), config)
        self.assertEqual(result["human_decision"], "approved")
        self.assertTrue(result["response"])

    def test_human_rejection_stops_workflow(self):
        config = {"configurable": {"thread_id": "test-rejection"}}
        self.app.invoke(self.initial_state("delete my account"), config)

        snapshot = self.app.get_state(config)
        self.assertTrue(any(task.interrupts for task in snapshot.tasks))

        result = self.app.invoke(Command(resume="reject"), config)
        self.assertEqual(result["human_decision"], "rejected")
        self.assertEqual(result["route"], "end")
        self.assertEqual(result["response"], "")

    @staticmethod
    def initial_state(message):
        return {
            "user_input": message,
            "category": "",
            "approval_required": False,
            "human_decision": "",
            "route": "",
            "response": ""
        }

    def run_request(self, message, expected_category):
        config = {
            "configurable": {
                "thread_id": f"test-{expected_category}"
            }
        }
        result = self.app.invoke(self.initial_state(message), config)
        self.assertEqual(result["category"], expected_category)
        return result


if __name__ == "__main__":
    unittest.main(verbosity=2)
