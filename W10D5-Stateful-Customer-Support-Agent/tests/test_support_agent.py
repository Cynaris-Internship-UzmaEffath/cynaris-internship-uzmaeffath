from support_agent import (
    build_support_graph,
    classify_request,
    handle_customer_request,
)


def test_request_classification():
    refund = classify_request({"customer_request": "I need a refund"})
    payment = classify_request({"customer_request": "My payment failed"})

    assert refund["category"] == "refunds"
    assert payment["category"] == "payments"


def test_human_review_flag():
    result = classify_request({
        "customer_request": "I suspect an unauthorized transaction"
    })

    assert result["requires_human"] is True


def test_conversation_persistence(tmp_path):
    database = str(tmp_path / "support.sqlite")
    graph, connection = build_support_graph(database)

    try:
        first = handle_customer_request(
            graph,
            "I need a refund",
            thread_id="customer-001",
            customer_name="Alex",
        )

        second = handle_customer_request(
            graph,
            "My payment has not arrived",
            thread_id="customer-001",
            customer_name="Alex",
        )

        assert len(first["conversation_history"]) == 1
        assert len(second["conversation_history"]) == 2
        assert first["ticket_id"] == second["ticket_id"]
        assert second["conversation_history"][0]["category"] == "refunds"
        assert second["conversation_history"][1]["category"] == "payments"
    finally:
        connection.close()


def test_customer_session_isolation(tmp_path):
    database = str(tmp_path / "isolation.sqlite")
    graph, connection = build_support_graph(database)

    try:
        first = handle_customer_request(
            graph,
            "How do I reset my password?",
            thread_id="customer-A",
            customer_name="Alex",
        )

        second = handle_customer_request(
            graph,
            "Where is my order?",
            thread_id="customer-B",
            customer_name="Sam",
        )

        assert len(first["conversation_history"]) == 1
        assert len(second["conversation_history"]) == 1
        assert first["ticket_id"] != second["ticket_id"]
        assert first["category"] == "accounts"
        assert second["category"] == "orders"
    finally:
        connection.close()
