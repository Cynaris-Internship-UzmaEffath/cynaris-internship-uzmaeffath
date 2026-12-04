# Test Results — W10D5

## Automated Tests

Command:
python -m pytest tests/test_support_agent.py -v

Result:
- 4 tests passed
- 0 tests failed

Test cases:
1. Request classification
2. Human-review flagging
3. Conversation persistence across turns
4. Customer session isolation

CrewAI emitted 60 non-fatal warnings during the test run.

## Offline Evaluation

Command:
python evaluation.py

Results:
- Evaluation samples: 4
- Category accuracy: 100%
- Context grounding rate: 100%
- MLflow experiment: W10D5-Customer-Support-Evaluation
- Ragas dataset samples prepared: 4
- Ragas metric scores: Not generated (offline mode)

Detailed results: outputs/evaluation_results.json
