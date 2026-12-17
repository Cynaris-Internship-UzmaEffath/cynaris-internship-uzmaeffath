from pathlib import Path
import json

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "mlflow.db"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TRACKING_URI = f"sqlite:///{DATABASE_PATH.as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

EXPERIMENT_NAME = "W11D1-Iris-RandomForest"
mlflow.set_experiment(EXPERIMENT_NAME)

# Load the built-in Iris dataset.
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="target")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Five distinct hyperparameter configurations.
CONFIGURATIONS = [
    {"n_estimators": 50, "max_depth": 2, "min_samples_split": 2},
    {"n_estimators": 100, "max_depth": 3, "min_samples_split": 2},
    {"n_estimators": 150, "max_depth": 4, "min_samples_split": 2},
    {"n_estimators": 200, "max_depth": 5, "min_samples_split": 2},
    {"n_estimators": 100, "max_depth": None, "min_samples_split": 4},
]

results = []

print(f"Experiment: {EXPERIMENT_NAME}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print("\nStarting five MLflow runs...\n")

for index, params in enumerate(CONFIGURATIONS, start=1):
    with mlflow.start_run(run_name=f"random-forest-{index}") as run:
        model = RandomForestClassifier(
            **params,
            random_state=42,
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="weighted", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )

        mlflow.log_params({
            **params,
            "random_state": 42,
            "test_size": 0.20,
            "dataset": "Iris",
        })

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
        })

        signature = infer_signature(X_train, model.predict(X_train))

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
            signature=signature,
            input_example=X_train.head(3),
        )

        report = classification_report(
            y_test,
            predictions,
            target_names=iris.target_names,
            output_dict=True,
            zero_division=0,
        )

        report_path = OUTPUT_DIR / f"classification_report_run_{index}.json"
        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        mlflow.log_artifact(str(report_path), artifact_path="reports")

        result = {
            "run_number": index,
            "run_id": run.info.run_id,
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "model_uri": model_info.model_uri,
            "parameters": params,
        }
        results.append(result)

        print(
            f"Run {index}: "
            f"accuracy={accuracy:.4f}, "
            f"precision={precision:.4f}, "
            f"recall={recall:.4f}, "
            f"f1={f1:.4f}"
        )

# Select the best run using test accuracy.
best_result = max(results, key=lambda item: item["accuracy"])

summary = {
    "experiment_name": EXPERIMENT_NAME,
    "tracking_uri": TRACKING_URI,
    "total_runs": len(results),
    "selection_metric": "accuracy",
    "best_run": best_result,
    "all_runs": results,
}

summary_path = OUTPUT_DIR / "experiment_summary.json"
with summary_path.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\nAll five runs completed.")
print(f"Best run: {best_result['run_number']}")
print(f"Best accuracy: {best_result['accuracy']:.4f}")
print(f"Best run ID: {best_result['run_id']}")
print(f"Best model URI: {best_result['model_uri']}")
print(f"Summary saved to: {summary_path}")
print(f"MLflow database: {DATABASE_PATH}")

