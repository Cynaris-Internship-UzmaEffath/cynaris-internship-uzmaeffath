from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "hitl_checkpoints.sqlite"


class WorkflowState(TypedDict):
    user_input: str
    category: str
    approval_required: bool
    human_decision: str
    route: str
    response: str


# NODE 1: Classify the user's request
def classify_node(state: WorkflowState):
    message = state["user_input"].lower()

    if any(word in message for word in
           ["password", "account", "login"]):
        category = "account"

    elif any(word in message for word in
             ["security", "breach", "malware", "phishing"]):
        category = "security"

    elif any(word in message for word in
             ["delete", "transfer", "purchase", "payment"]):
        category = "sensitive"

    elif any(word in message for word in
             ["python", "code", "langgraph", "debug"]):
        category = "technical"

    else:
        category = "general"

    approval_required = category in {
        "account", "security", "sensitive"
    }

    print(f"\n[CLASSIFY] Category: {category}")
    print(f"[CLASSIFY] Human approval required: {approval_required}")

    return {
        "category": category,
        "approval_required": approval_required
    }


# NODE 2: Route the request and request human approval if needed
def route_node(state: WorkflowState):
    if state["approval_required"]:
        print("\n[ROUTE] Request requires human review.")

        decision = interrupt({
            "message": "Human approval is required.",
            "category": state["category"],
            "request": state["user_input"],
            "instructions": "Enter approve or reject."
        })

        print(f"[HUMAN REVIEW] Decision received: {decision}")

    else:
        decision = "approve"
        print("\n[ROUTE] Low-risk request. Automatic approval.")

    approved = str(decision).strip().lower() in {
        "approve", "approved", "yes"
    }

    return {
        "human_decision": "approved" if approved else "rejected",
        "route": "respond" if approved else "end"
    }


# Conditional edge after the routing node
def select_next_node(state: WorkflowState):
    return state["route"]


# NODE 3: Generate the final response
def respond_node(state: WorkflowState):
    category = state["category"]

    responses = {
        "account": "Account-related request reviewed and approved.",
        "security": "Security request reviewed and approved.",
        "sensitive": "Sensitive operation reviewed and approved.",
        "technical": "Here is the technical assistance you requested.",
        "general": "Here is the information you requested."
    }

    response = responses.get(
        category,
        "Your request has been processed."
    )

    print("\n[RESPOND] Generating final response.")

    return {"response": response}


# Build the three-node graph
def build_graph(checkpointer):
    builder = StateGraph(WorkflowState)

    builder.add_node("classify", classify_node)
    builder.add_node("route", route_node)
    builder.add_node("respond", respond_node)

    builder.add_edge(START, "classify")
    builder.add_edge("classify", "route")

    builder.add_conditional_edges(
        "route",
        select_next_node,
        {
            "respond": "respond",
            "end": END
        }
    )

    builder.add_edge("respond", END)

    return builder.compile(checkpointer=checkpointer)


# Execute a request and resume after human approval
def run_workflow(app, user_input, thread_id):
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    initial_state = {
        "user_input": user_input,
        "category": "",
        "approval_required": False,
        "human_decision": "",
        "route": "",
        "response": ""
    }

    print("\n" + "=" * 55)
    print(f"USER REQUEST: {user_input}")
    print("=" * 55)

    result = app.invoke(initial_state, config)

    # Check whether the graph paused at an interrupt
    snapshot = app.get_state(config)

    pending_interrupts = [
        item
        for task in snapshot.tasks
        for item in task.interrupts
    ]

    if pending_interrupts:
        print("\n[PAUSED] Waiting for human approval.")
        print("Review details:", pending_interrupts[0].value)

        decision = input(
            "\nEnter your decision (approve/reject): "
        ).strip().lower()

        result = app.invoke(
            Command(resume=decision),
            config
        )

    print("\n[FINAL RESULT]")

    if result.get("response"):
        print(result["response"])
        print("Status: COMPLETED")
    else:
        print("Request was rejected by human review.")
        print("Status: REJECTED")

    return result


if __name__ == "__main__":
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        app = build_graph(checkpointer)

        print("=" * 55)
        print("W10D4: HUMAN-IN-THE-LOOP WITH LANGGRAPH")
        print("=" * 55)

        user_request = input("\nEnter your request: ").strip()

        if not user_request:
            raise ValueError("Request cannot be empty.")

        run_workflow(
            app,
            user_request,
            thread_id="w10d4-demo"
        )
