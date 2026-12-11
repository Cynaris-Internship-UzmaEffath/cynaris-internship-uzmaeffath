from pathlib import Path
import os
import subprocess
import sys

BASE = Path(__file__).resolve().parent
REGISTRY = BASE.parent / "W11D1-MLflow-Experiment-Tracking"
DATABASE = REGISTRY / "mlflow.db"

os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{DATABASE.as_posix()}"
os.environ["MLFLOW_REGISTRY_URI"] = os.environ["MLFLOW_TRACKING_URI"]
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

command = [
    sys.executable, "-m", "mlflow", "models", "serve",
    "--model-uri", "models:/W11D1_Iris_RandomForest_Classifier@champion",
    "--host", "127.0.0.1", "--port", "8080",
    "--env-manager", "local"
]

print("Starting MLflow Model Serving on port 8080", flush=True)
subprocess.run(command, cwd=REGISTRY, check=False)
