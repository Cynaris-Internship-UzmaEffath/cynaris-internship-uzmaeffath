# W10D3: LangGraph + Memory — Persistent Conversations

A stateful conversation workflow built using LangGraph, SQLite checkpointing, conditional routing, and human-in-the-loop approval.

## 1. Overview

This project demonstrates how LangGraph can manage conversations using persistent state and checkpoint storage.

The application classifies incoming messages, routes them according to their category, generates responses, and requests human approval for sensitive operations.

The implementation runs locally without requiring an external LLM API or Ollama.

## 2. Learning Objectives

- Build a three-node LangGraph workflow.
- Implement conditional routing.
- Maintain conversation history using graph state.
- Persist conversations using SQLite checkpoints.
- Implement human-in-the-loop interruption and resume.
- Verify conversation recovery across application restarts.

## 3. Architecture

```text
START
  |
  v
CLASSIFY
  |
  v
ROUTE
  |
  +---- Approved ----> RESPOND ----> END
  |
  +---- Rejected ------------------> END

Sensitive requests:
ROUTE -> Human Interrupt -> Approval -> RESPOND
