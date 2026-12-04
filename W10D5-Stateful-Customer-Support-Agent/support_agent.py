from __future__ import annotations

import sqlite3
import uuid
from typing import TypedDict

from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph


KNOWLEDGE_BASE = {
    "orders": (
        "Customers can check order status using their order ID in the "
        "Orders section of their account."
    ),
    "refunds": (
        "Refund requests can be submitted from the Orders section. "
        "Approved refunds are returned to the original payment method."
    ),
    "payments": (
        "For payment issues, customers should verify the transaction "
        "status with their bank and retain the transaction reference."
    ),
    "accounts": (
        "Customers can reset their password using the Forgot Password "
        "option on the sign-in page."
    ),
    "general": (
        "A support ticket can be created for issues that need individual "
        "investigation by the customer support team."
    ),
}


class SupportState(TypedDict, total=False):
    customer_name: str
    customer_request: str
    category: str
    knowledge_context: str
    response: str
    ticket_id: str
    conversation_history: list[dict]
    requires_human: bool


class LocalSupportLLM(BaseLLM):
    """Deterministic local LLM for offline CrewAI execution."""

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ) -> str:
        if isinstance(messages, str):
            prompt = messages
        else:
            prompt = "\n".join(
                str(getattr(message, "content", message))
                for message in messages
            )

        context_marker = "Knowledge context:"
        request_marker = "Customer request:"

        context = ""
        if context_marker in prompt:
            context = prompt.split(context_marker, 1)[1]
            context = context.split(request_marker, 1)[0].strip()

        if not context:
            context = KNOWLEDGE_BASE["general"]

        return (
            "Thank you for contacting customer support. "
            f"{context} "
            "Please let us know if you need any further assistance."
        )

    def get_context_window_size(self) -> int:
        return 4096


def classify_request(state: SupportState) -> dict:
    request = state.get("customer_request", "").lower()

    if any(word in request for word in ("refund", "return", "reimbursement")):
        category = "refunds"
    elif any(word in request for word in ("payment", "charged", "transaction")):
        category = "payments"
    elif any(word in request for word in ("order", "delivery", "shipping", "tracking")):
        category = "orders"
    elif any(word in request for word in ("password", "login", "account", "sign in")):
        category = "accounts"
    else:
        category = "general"

    requires_human = any(
        word in request
        for word in ("fraud", "unauthorized", "legal", "complaint", "urgent")
    )

    return {
        "category": category,
        "requires_human": requires_human,
        "ticket_id": state.get("ticket_id") or f"TKT-{uuid.uuid4().hex[:8].upper()}",
    }


def retrieve_knowledge(state: SupportState) -> dict:
    category = state.get("category", "general")
    return {"knowledge_context": KNOWLEDGE_BASE.get(category, KNOWLEDGE_BASE["general"])}


def generate_response(state: SupportState) -> dict:
    agent = Agent(
        role="Customer Support Specialist",
        goal="Provide clear and helpful customer support responses.",
        backstory=(
            "You are a careful customer support specialist. "
            "Use only the supplied knowledge context and do not invent policies."
        ),
        llm=LocalSupportLLM(model="local-deterministic-support", temperature=0),
        verbose=False,
        allow_delegation=False,
        max_iter=1,
    )

    task = Task(
        description=(
            "Prepare a concise support response for {customer_name}.\n"
            "Knowledge context: {knowledge_context}\n"
            "Customer request: {customer_request}\n"
            "Use only the knowledge context. Do not invent facts."
        ),
        expected_output="A polite and accurate customer support response.",
        agent=agent,
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        verbose=False,
        tracing=False,
    )

    result = crew.kickoff(
        inputs={
            "customer_name": state.get("customer_name", "Customer"),
            "knowledge_context": state.get("knowledge_context", ""),
            "customer_request": state.get("customer_request", ""),
        }
    )

    response = str(result.raw).strip()

    history = list(state.get("conversation_history", []))
    history.append({
        "customer_request": state.get("customer_request", ""),
        "category": state.get("category", "general"),
        "response": response,
        "ticket_id": state.get("ticket_id", ""),
    })

    if state.get("requires_human"):
        response += (
            " This request has also been flagged for human support review."
        )

    return {
        "response": response,
        "conversation_history": history,
    }


def build_support_graph(database_path: str = "data/support_memory.sqlite"):
    """Build a LangGraph workflow with persistent SQLite checkpoints."""

    connection = sqlite3.connect(database_path, check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()

    workflow = StateGraph(SupportState)
    workflow.add_node("classify", classify_request)
    workflow.add_node("retrieve", retrieve_knowledge)
    workflow.add_node("respond", generate_response)

    workflow.add_edge(START, "classify")
    workflow.add_edge("classify", "retrieve")
    workflow.add_edge("retrieve", "respond")
    workflow.add_edge("respond", END)

    graph = workflow.compile(checkpointer=checkpointer)
    return graph, connection


def handle_customer_request(
    graph,
    customer_request: str,
    thread_id: str,
    customer_name: str = "Customer",
) -> dict:
    """Process a request while retaining state for the supplied thread."""

    result = graph.invoke(
        {
            "customer_name": customer_name,
            "customer_request": customer_request,
        },
        config={"configurable": {"thread_id": thread_id}},
    )

    return result


if __name__ == "__main__":
    from pathlib import Path

    Path("data").mkdir(exist_ok=True)

    support_graph, db_connection = build_support_graph()

    try:
        result = handle_customer_request(
            support_graph,
            customer_request="I want to know how to request a refund.",
            thread_id="demo-customer-001",
            customer_name="Alex",
        )

        print("\n=== CUSTOMER SUPPORT RESPONSE ===")
        print("Ticket ID:", result["ticket_id"])
        print("Category:", result["category"])
        print("Response:", result["response"])
        print("Conversation turns:", len(result["conversation_history"]))
    finally:
        db_connection.close()
