# W10D2 - LangGraph State Machines & Conditional Edges

## Overview
This project implements a stateful agent workflow using LangGraph, demonstrating state management, conditional routing, and human-in-the-loop execution.

## Learning Objectives
- Build a three-node LangGraph state machine.
- Implement conditional edges based on classification.
- Route requests into technical, general, and human-review categories.
- Implement human-in-the-loop interruption.
- Resume interrupted graph execution using Command(resume=...).

## Architecture

START -> CLASSIFY -> ROUTE -> CONDITIONAL EDGE -> RESPOND -> END

### Nodes

1. **Classify:** Identifies the category of the incoming request.
2. **Route:** Determines the appropriate execution route.
3. **Respond:** Generates the response or requests human approval.

### Routing Categories

| Category | Description |
|---|---|
| Technical | Programming, debugging and LangGraph queries |
| General | General information requests |
| Human Review | Sensitive operations requiring approval |

## Human-in-the-Loop

The graph uses LangGraph's interrupt() function to pause execution when human approval is required.

Execution resumes using Command(resume=...) with the same thread ID and an in-memory checkpointer.

## Technology Stack
- Python 3.11
- LangGraph
- TypedDict
- MemorySaver
- PowerShell

## Execution

Activate the project virtual environment and run:

```powershell
python main.py
