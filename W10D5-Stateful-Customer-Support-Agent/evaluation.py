import json
from pathlib import Path

import mlflow
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

from support_agent import (
    KNOWLEDGE_BASE,
    build_support_graph,
    handle_customer_request,
)


def evaluate_support_agent():
    Path("data").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    graph, connection = build_support_graph()

    examples = [
        ("I need a refund for my order", "refunds"),
        ("My payment transaction failed", "payments"),
        ("How can I reset my password?", "accounts"),
        ("Where can I track my order?", "orders"),
    ]

    samples = []
    results = []

    mlflow.set_tracking_uri("sqlite:///data/mlflow.db")
    mlflow.set_experiment("W10D5-Customer-Support-Evaluation")

    try:
        with mlflow.start_run(run_name="offline-support-evaluation"):
            mlflow.log_param("agent", "CrewAI + LangGraph")
            mlflow.log_param("llm", "local-deterministic-support")
            mlflow.log_param("persistence", "LangGraph SQLite")
            mlflow.log_param("evaluation_mode", "deterministic_offline")
            mlflow.log_param("ragas_version", "0.4.3")

            for index, (question, expected_category) in enumerate(examples):
                result = handle_customer_request(
                    graph,
                    question,
                    thread_id=f"evaluation-customer-{index}",
                    customer_name="Evaluation Customer",
                )

                context = KNOWLEDGE_BASE[expected_category]
                response = result["response"]

                category_match = (
                    result["category"] == expected_category
                )
                context_grounded = context in response

                samples.append(
                    SingleTurnSample(
                        user_input=question,
                        retrieved_contexts=[context],
                        response=response,
                        reference=context,
                    )
                )

                results.append({
                    "question": question,
                    "expected_category": expected_category,
                    "predicted_category": result["category"],
                    "category_match": category_match,
                    "context_grounded": context_grounded,
                    "ticket_id": result["ticket_id"],
                    "response": response,
                })

            dataset = EvaluationDataset(samples=samples)

            category_accuracy = sum(
                item["category_match"] for item in results
            ) / len(results)

            grounding_rate = sum(
                item["context_grounded"] for item in results
            ) / len(results)

            mlflow.log_metric("category_accuracy", category_accuracy)
            mlflow.log_metric("context_grounding_rate", grounding_rate)
            mlflow.log_metric("evaluation_samples", len(results))

            output = {
                "evaluation_mode": "deterministic_offline",
                "ragas_dataset_prepared": True,
                "ragas_metric_scores_generated": False,
                "ragas_note": (
                    "Ragas Faithfulness and AnswerRelevancy require "
                    "an evaluator LLM and embeddings. No external "
                    "evaluator was used."
                ),
                "category_accuracy": category_accuracy,
                "context_grounding_rate": grounding_rate,
                "results": results,
            }

            Path("outputs/evaluation_results.json").write_text(
                json.dumps(output, indent=4),
                encoding="utf-8",
            )

            print("=== OFFLINE EVALUATION ===")
            print(f"Samples: {len(results)}")
            print(f"Category accuracy: {category_accuracy:.2%}")
            print(f"Context grounding rate: {grounding_rate:.2%}")
            print("Ragas dataset prepared:", len(dataset.samples))
            print("Ragas metric scores: Not generated (offline mode)")
            print("MLflow experiment:", mlflow.get_experiment_by_name(
                "W10D5-Customer-Support-Evaluation"
            ).name)
            print("Saved: outputs/evaluation_results.json")

    finally:
        connection.close()


if __name__ == "__main__":
    evaluate_support_agent()
