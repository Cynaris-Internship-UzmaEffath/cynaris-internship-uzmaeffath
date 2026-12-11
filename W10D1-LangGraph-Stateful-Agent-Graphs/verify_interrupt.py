from main import graph
from langgraph.types import Command

config = {
    "configurable": {
        "thread_id": "w10d1-human-interrupt-verification"
    }
}

initial_state = {
    "user_input": "Help me with a security issue",
    "classification": "",
    "route_decision": "",
    "human_approval": "",
    "response": ""
}

print("\nSTEP 1: Starting graph")
result = graph.invoke(initial_state, config=config)

print("\nSTEP 2: Checking interruption")

assert "__interrupt__" in result, "Graph did not pause!"

print("PASS: Graph paused for human input.")
print("Interrupt details:", result["__interrupt__"][0].value)

print("\nSTEP 3: Providing human decision: rejected")

result = graph.invoke(
    Command(resume="rejected"),
    config=config
)

print("\nSTEP 4: Checking resumed result")
print("Final response:", result["response"])

assert "rejected" in result["response"].lower()
print("PASS: Graph resumed successfully with human decision.")

print("\nALL HUMAN-IN-THE-LOOP CHECKS PASSED")
