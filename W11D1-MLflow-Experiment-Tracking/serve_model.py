from pathlib import Path
import os
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent
VENV_SCRIPTS = Path(sys.executable).resolve().parent
DATABASE = BASE_DIR / "mlflow.db"

TRACKING_URI = f"sqlite:///{DATABASE.as_posix()}"
MODEL_URI = "models:/W11D1_Iris_RandomForest_Classifier@champion"

# Make virtual-environment executables visible to MLflow's child process.
os.environ["PATH"] = (
    str(VENV_SCRIPTS) + os.pathsep + os.environ.get("PATH", "")
)
os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
os.environ["MLFLOW_REGISTRY_URI"] = TRACKING_URI

command = [
    sys.executable,
    "-m",
    "mlflow",
    "models",
    "serve",
    "--model-uri",
    MODEL_URI,
    "--host",
    "127.0.0.1",
    "--port",
    "8080",
    "--env-manager",
    "local",
]

print("Starting MLflow model serving...")
print("Python:", sys.executable)
print("Uvicorn:", VENV_SCRIPTS / "uvicorn.exe")
print("Model:", MODEL_URI)
print("Endpoint: http://127.0.0.1:8080")
print("Press CTRL+C to stop the server.")

subprocess.run(command, cwd=BASE_DIR, check=False)
