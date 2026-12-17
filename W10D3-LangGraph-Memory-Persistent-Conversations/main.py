"""
W10D3: LangGraph + Memory — Persistent Conversations
Cynaris AI/ML Internship | Week 10 Day 3
"""

from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "conversation_memory.db"


# --------------------------------------------------
# 2. GRAPH STATE
# --------------------------------------------------

class ConversationState(TypedDict, total=False):
    message: str
    category: str
    approved: bool
    response: str
    approval_note: str
    history: list[str]


# --------------------------------------------------
# 3. NODE 1: CLASSIFY
# --------------------------------------------------

def classify(state: ConversationState) -> dict:
    """Classify the incoming message."""

    message = state["message"]
    text = message.lower()

    if any(word in text for word in [
        "delete all", "erase all", "remove all records",
        "transfer funds", "shutdown system"
    ]):
        category = "sensitive"

    elif any(word in text for word in [
        "password", "login", "account", "reset"
    ]):
        category = "account"

    elif any(word in text for word in [
        "langgraph", "python", "sqlite", "checkpoint",
        "code", "programming", "machine learning"
    ]):
        category = "technical"

    else:
        category = "general"

    history = list(state.get("history", []))
    history.append(f"User: {message}")

    print(f"\n[CLASSIFY] Category: {category}")

    return {
        "category": category,
        "history": history
    }


# --------------------------------------------------
# 4. NODE 2: ROUTE + HUMAN APPROVAL
# --------------------------------------------------

def route(state: ConversationState) -> dict:
    """Route messages and request approval when required."""

    category = state["category"]

    print(f"[ROUTE] Processing category: {category}")

    if category == "sensitive":

        print("[HUMAN REVIEW] Approval required.")

        decision = interrupt({
            "message": state["message"],
            "category": category,
            "question": "Approve this sensitive operation?",
            "options": ["approve", "reject"]
        })

        if isinstance(decision, dict):
            approved = decision.get("approved", False)
        else:
            approved = decision

        approved = bool(approved)

        print(f"[HUMAN REVIEW] Approved: {approved}")

        return {
            "approved": approved,
            "approval_note": (
                "Human approved the operation."
                if approved
                else "Human rejected the operation."
            )
        }

    return {
        "approved": True,
        "approval_note": "No human approval required."
    }


# --------------------------------------------------
# 5. NODE 3: RESPOND
# --------------------------------------------------

def respond(state: ConversationState) -> dict:
    """Generate a deterministic response."""

    category = state["category"]
    message = state["message"]

    responses = {
        "technical": (
            "This is a technical query. "
            "LangGraph supports stateful workflows, "
            "conditional routing and persistent checkpoints."
        ),
        "account": (
            "This is an account-related query. "
            "Please follow the verified account recovery procedure."
        ),
        "general": (
            "Hello! I am a stateful LangGraph conversation assistant. "
            "How can I help you?"
        ),
        "sensitive": (
            "The sensitive operation has received human approval. "
            "It is safe to proceed with the next authorized step."
        )
    }

    answer = responses.get(
        category,
        "I could not determine an appropriate response."
    )

    history = list(state.get("history", []))
    history.append(f"Assistant: {answer}")

    print(f"[RESPOND] {answer}")

    return {
        "response": answer,
        "history": history
    }


# --------------------------------------------------
# 6. CONDITIONAL ROUTING
# --------------------------------------------------

def approval_router(state: ConversationState) -> str:
    """Decide whether the workflow can continue."""

    if state.get("category") == "sensitive":
        if not state.get("approved", False):
            return "rejected"

    return "approved"


# --------------------------------------------------
# 7. BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

def build_graph(checkpointer):

    workflow = StateGraph(ConversationState)

    workflow.add_node("classify", classify)
    workflow.add_node("route", route)
    workflow.add_node("respond", respond)

    workflow.add_edge(START, "classify")
    workflow.add_edge("classify", "route")

    workflow.add_conditional_edges(
        "route",
        approval_router,
        {
            "approved": "respond",
            "rejected": END
        }
    )

    return workflow.compile(checkpointer=checkpointer)


# --------------------------------------------------
# 8. RUN FIVE TEST INPUTS
# --------------------------------------------------

def run_demo():

    print("=" * 60)
    print("W10D3: LANGGRAPH PERSISTENT CONVERSATIONS")
    print("=" * 60)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as saver:

        app = build_graph(saver)

        # Four messages share one conversation thread.
        conversation_config = {
            "configurable": {
                "thread_id": "cynaris-conversation-001"
            }
        }

        test_messages = [
            "Hello!",
            "Explain LangGraph",
            "What is SQLite checkpointing?",
            "How do I reset my account password?"
        ]

        for index, message in enumerate(test_messages, 1):

            print(f"\n{'-' * 50}")
            print(f"TEST {index}: {message}")

            result = app.invoke(
                {"message": message},
                conversation_config
            )

            print(f"[OUTPUT] {result['response']}")
            print(f"[MEMORY] History entries: {len(result['history'])}")

        # Fifth test demonstrates human interruption.
        print(f"\n{'-' * 50}")
        print("TEST 5: Human-in-the-loop approval")

        approval_config = {
            "configurable": {
                "thread_id": "cynaris-approval-001"
            }
        }

        paused = app.invoke(
            {"message": "Delete all customer records"},
            approval_config
        )

        if paused.get("__interrupt__"):

            print("[INTERRUPT] Workflow paused successfully.")
            print("[HUMAN INPUT] Simulating human approval...")

            resumed = app.invoke(
                Command(resume={"approved": True}),
                approval_config
            )

            print("[RESUME] Workflow resumed successfully.")

            if resumed.get("response"):
                print(f"[OUTPUT] {resumed['response']}")

        print("\n" + "=" * 60)
        print("ALL FIVE TEST INPUTS PROCESSED")
        print(f"SQLite database: {DB_PATH}")
        print("=" * 60)


if __name__ == "__main__":
    run_demo()
