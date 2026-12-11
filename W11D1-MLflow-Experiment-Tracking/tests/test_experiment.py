import json
from pathlib import Path
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

BASE = Path(__file__).resolve().parents[1]
DB = BASE / "mlflow.db"
URI = f"sqlite:///{DB.as_posix()}"

def test_five_experiments_completed():
    mlflow.set_tracking_uri(URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name("W11D1-Iris-RandomForest")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert sum(r.info.status == "FINISHED" for r in runs) == 5

def test_experiment_summary():
    summary = json.loads(
        (BASE / "outputs" / "experiment_summary.json").read_text(encoding="utf-8")
    )
    assert summary["total_runs"] == 5
    assert summary["best_run"]["accuracy"] >= 0.90

def test_champion_model_prediction():
    mlflow.set_tracking_uri(URI)
    mlflow.set_registry_uri(URI)
    model = mlflow.sklearn.load_model(
        "models:/W11D1_Iris_RandomForest_Classifier@champion"
    )
    prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])
    assert int(prediction[0]) == 0
