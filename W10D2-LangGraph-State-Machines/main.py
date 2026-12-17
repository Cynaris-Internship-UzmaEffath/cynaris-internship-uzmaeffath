from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command


class AgentState(TypedDict):
    user_input: str
    category: Optional[str]
    route: Optional[str]
    response: Optional[str]
    human_feedback: Optional[str]


def classify(state: AgentState):
    """Classify the incoming request."""
    text = state["user_input"].lower()

    if any(word in text for word in ["approve", "payment", "delete", "transfer", "sensitive"]):
        category = "human_review"
    elif any(word in text for word in ["python", "code", "program", "error", "debug", "langgraph"]):
        category = "technical"
    else:
        category = "general"

    print(f"[CLASSIFY] Category: {category}")
    return {"category": category}


def route(state: AgentState):
    """Determine the execution route."""
    category = state["category"]

    if category == "human_review":
        selected_route = "human_review"
    elif category == "technical":
        selected_route = "technical"
    else:
        selected_route = "general"

    print(f"[ROUTE] Selected: {selected_route}")
    return {"route": selected_route}


def respond(state: AgentState):
    """Generate a response based on the selected route."""
    route_name = state["route"]

    if route_name == "technical":
        response = f"Technical assistance requested: {state['user_input']}"
    elif route_name == "general":
        response = f"General assistance requested: {state['user_input']}"
    else:
        feedback = interrupt({
            "message": "Human approval required before proceeding.",
            "request": state["user_input"],
            "action": "Approve or reject this request."
        })

        if isinstance(feedback, dict):
            decision = feedback.get("decision", "rejected")
        else:
            decision = str(feedback)

        if decision.lower() in ["approve", "approved", "yes"]:
            response = "Human reviewer approved the request."
        else:
            response = "Human reviewer rejected the request."

        print(f"[HUMAN REVIEW] Decision: {decision}")

    print(f"[RESPOND] {response}")
    return {"response": response}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify", classify)
    graph.add_node("route", route)
    graph.add_node("respond", respond)

    graph.add_edge(START, "classify")
    graph.add_edge("classify", "route")

    graph.add_conditional_edges(
        "route",
        lambda state: state["route"],
        {
            "technical": "respond",
            "general": "respond",
            "human_review": "respond"
        }
    )

    graph.add_edge("respond", END)

    return graph.compile(checkpointer=MemorySaver())


def run_tests():
    app = build_graph()

    test_inputs = [
        "Explain Python programming",
        "What is artificial intelligence?",
        "Debug my Python code",
        "Explain the LangGraph workflow",
        "Approve this sensitive payment"
    ]

    print("\n========== FIVE INPUT TESTS ==========\n")

    for index, user_input in enumerate(test_inputs, start=1):
        print(f"\nTEST {index}: {user_input}")

        config = {"configurable": {"thread_id": f"test-{index}"}}

        result = app.invoke(
            {
                "user_input": user_input,
                "category": None,
                "route": None,
                "response": None,
                "human_feedback": None
            },
            config
        )

        if result.get("__interrupt__"):
            print("[INTERRUPT] Graph paused for human review.")

            result = app.invoke(
                Command(resume={"decision": "approved"}),
                config
            )

            print("[RESUME] Graph execution completed.")

        print(f"[RESULT] {result['response']}")

    print("\n========== ALL FIVE TESTS COMPLETED ==========")


if __name__ == "__main__":
    run_tests()
