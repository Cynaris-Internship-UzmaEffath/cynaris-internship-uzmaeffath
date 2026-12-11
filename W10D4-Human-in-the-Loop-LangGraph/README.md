# W10D4: Human-in-the-Loop with LangGraph

## 1. Overview

This project demonstrates a Human-in-the-Loop (HITL) workflow using LangGraph. It classifies user requests, routes them according to risk, and pauses execution when human approval is required.

## 2. Workflow Architecture

The workflow contains three nodes:

1. **Classify:** Categorizes requests as account, security, sensitive, technical, or general.
2. **Route:** Determines whether human approval is required. High-risk requests trigger a LangGraph interrupt.
3. **Respond:** Generates a response after automatic approval or human approval.

Conditional routing sends approved requests to the response node and rejected requests to the end of the workflow.

## 3. Technologies Used

- Python 3.11
- LangGraph
- SQLite checkpointing
- Python unittest
- PowerShell

## 4. Human-in-the-Loop Implementation

LangGraph's `interrupt()` pauses the workflow and presents the request for human review.

The workflow resumes using `Command(resume=decision)` with the same thread ID and SQLite checkpoint.

- `approve`: Continues to the response node.
- `reject`: Ends the workflow without generating an approved response.
- Low-risk requests: Receive automatic approval.

## 5. Project Structure

    W10D4-Human-in-the-Loop-LangGraph/
    ├── main.py
    ├── test_workflow.py
    ├── README.md
    ├── TEST_RESULTS.md
    ├── SELF_REVIEW.md
    └── data/
        └── hitl_checkpoints.sqlite

## 6. How to Run

Activate the project's Python virtual environment and navigate to this directory.

Run the application:

    python main.py

Enter a request when prompted.

For requests requiring human approval:
- Enter `approve` to continue the workflow.
- Enter `reject` to stop the workflow.

Low-risk requests are automatically approved.

## 7. Run Automated Tests

Execute the test suite:

    python -m unittest -v test_workflow.py

The test suite verifies:
1. Five classification categories.
2. General request automatic routing.
3. Technical request automatic routing.
4. Human approval and workflow resumption.
5. Human rejection and workflow termination.

## 8. Test Results

- Total automated tests: 5
- Passed: 5
- Failed: 0
- Status: All tests passed.

See `TEST_RESULTS.md` for detailed test evidence.

## 9. Learning Outcomes

- Built a multi-node LangGraph workflow.
- Implemented conditional routing.
- Used LangGraph interrupts for human approval.
- Resumed paused workflows using `Command`.
- Implemented SQLite checkpointing.
- Tested approval and rejection scenarios.
- Validated workflow behavior using automated tests.

## 10. Conclusion

This project demonstrates how human oversight can be integrated into LangGraph workflows using conditional routing, interrupts, approval decisions, and persistent checkpointing.

