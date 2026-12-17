from pathlib import Path
import json

import mlflow
from mlflow import MlflowClient


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "mlflow.db"
SUMMARY_PATH = BASE_DIR / "outputs" / "experiment_summary.json"
REGISTRY_OUTPUT = BASE_DIR / "outputs" / "registry_summary.json"

TRACKING_URI = f"sqlite:///{DATABASE_PATH.as_posix()}"
MODEL_NAME = "W11D1_Iris_RandomForest_Classifier"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()

summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
best_run = summary["best_run"]

model_uri = best_run["model_uri"]
run_id = best_run["run_id"]

print("Registering selected model...")
print("Registered model name:", MODEL_NAME)
print("Source model URI:", model_uri)

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME,
    await_registration_for=300,
)

version = str(registered_model.version)

client.update_model_version(
    name=MODEL_NAME,
    version=version,
    description=(
        "Best Random Forest model from five MLflow experiments "
        "using the Iris dataset. Selected by test accuracy."
    ),
)

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=version,
)

registry_summary = {
    "registered_model_name": MODEL_NAME,
    "version": version,
    "alias": "champion",
    "run_id": run_id,
    "source_model_uri": model_uri,
    "accuracy": best_run["accuracy"],
    "status": registered_model.status,
}

REGISTRY_OUTPUT.write_text(
    json.dumps(registry_summary, indent=4),
    encoding="utf-8",
)

print("\nModel registration successful.")
print("Model name:", MODEL_NAME)
print("Model version:", version)
print("Alias: champion")
print("Accuracy:", best_run["accuracy"])
print("Registry details:", REGISTRY_OUTPUT)
