# W10D1 - LangGraph Stateful Agent Graphs

## Objective
Build a stateful multi-node agent workflow using LangGraph, conditional routing, and human-in-the-loop interrupts.

## Technology Stack
- Python 3.11.9
- LangGraph 1.2.19
- TypedDict
- LangGraph MemorySaver checkpointing

## Architecture

The application contains three nodes:

1. **Classify:** Identifies whether an incoming request is technical, general, or requires human review.
2. **Route:** Processes technical requests and pauses sensitive requests for human approval.
3. **Respond:** Produces the final response based on classification and human input.

## Workflow

START -> Classify

- General -> Respond
- Technical -> Route -> Respond
- Human Review -> Route -> Interrupt -> Human Input -> Resume -> Respond

Respond -> END

## Human-in-the-Loop

LangGraph interrupt() pauses execution when human approval is required.

Command(resume="approved") resumes the graph with approval.

Command(resume="rejected") resumes the graph with rejection.

MemorySaver maintains graph checkpoints during execution.

## Execution

Activate the project virtual environment from the repository root, then run:

```powershell
python main.py
```

Run interrupt verification:

```powershell
python verify_interrupt.py
```

## Test Results

| Test | Category | Result |
|---|---|---|
| 1 | Technical | PASS |
| 2 | General | PASS |
| 3 | Human Review - Approved | PASS |
| 4 | Technical | PASS |
| 5 | General | PASS |

Human-in-the-loop verification:
- Interrupt triggered successfully.
- Human approval successfully resumed execution.
- Human rejection successfully resumed execution.

## Conclusion

Successfully implemented a three-node LangGraph workflow with shared state, conditional routing, checkpointing, and human-in-the-loop interrupt/resume functionality.
