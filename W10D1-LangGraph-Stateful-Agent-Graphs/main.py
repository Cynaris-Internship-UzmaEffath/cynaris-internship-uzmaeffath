from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver


# 1. Define shared graph state
class AgentState(TypedDict):
    user_input: str
    classification: str
    route_decision: str
    human_approval: str
    response: str


# 2. Node: Classify the input
def classify(state: AgentState):
    text = state["user_input"].lower()

    if any(word in text for word in ["security", "payment", "delete account", "password"]):
        category = "human_review"
    elif any(word in text for word in ["python", "code", "debug", "langgraph"]):
        category = "technical"
    else:
        category = "general"

    print(f"[CLASSIFY] Category: {category}")
    return {"classification": category}


# 3. Conditional routing function
def classification_router(state: AgentState):
    if state["classification"] == "general":
        return "respond_directly"

    return "route_for_processing"


# 4. Node: Route and request human approval when needed
def route(state: AgentState):
    category = state["classification"]

    if category == "human_review":
        approval = interrupt({
            "message": "Human approval required",
            "request": state["user_input"],
            "question": "Approve this request? Reply approved or rejected."
        })

        return {
            "route_decision": "human_review",
            "human_approval": str(approval)
        }

    return {
        "route_decision": "technical",
        "human_approval": "not_required"
    }


# 5. Node: Generate response
def respond(state: AgentState):
    category = state["classification"]

    if category == "technical":
        answer = "Technical request received. Proceed with technical assistance."

    elif category == "human_review":
        if state.get("human_approval", "").lower() == "approved":
            answer = "Human approval received. Request may proceed."
        else:
            answer = "Request rejected or not approved by the human reviewer."

    else:
        answer = "General request received. Here is your general assistance."

    print(f"[RESPOND] {answer}")
    return {"response": answer}


# 6. Build the three-node graph
builder = StateGraph(AgentState)

builder.add_node("classify", classify)
builder.add_node("route", route)
builder.add_node("respond", respond)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    classification_router,
    {
        "route_for_processing": "route",
        "respond_directly": "respond"
    }
)

builder.add_edge("route", "respond")
builder.add_edge("respond", END)


# 7. Compile with in-memory checkpointing
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# 8. Run five test inputs
def run_tests():
    test_inputs = [
        "Explain LangGraph state management",
        "What is artificial intelligence?",
        "Help me with a security issue",
        "Debug my Python code",
        "Tell me about cloud computing"
    ]

    print("\n========== FIVE TEST CASES ==========")

    for index, user_input in enumerate(test_inputs, start=1):
        config = {
            "configurable": {
                "thread_id": f"w10d1-test-{index}"
            }
        }

        print(f"\nTest {index}: {user_input}")

        result = graph.invoke(
            {
                "user_input": user_input,
                "classification": "",
                "route_decision": "",
                "human_approval": "",
                "response": ""
            },
            config=config
        )

        if "__interrupt__" in result:
            print("[INTERRUPT] Waiting for human approval.")

            result = graph.invoke(
                Command(resume="approved"),
                config=config
            )

        print("[RESULT]", result["response"])


if __name__ == "__main__":
    run_tests()
