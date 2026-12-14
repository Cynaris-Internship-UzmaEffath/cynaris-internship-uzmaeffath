"""Train and save the Iris Random Forest model."""

from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "app" / "model.joblib"


def train_model():
    iris = load_iris()

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )
    model.fit(iris.data, iris.target)

    joblib.dump(
        {
            "model": model,
            "target_names": iris.target_names.tolist(),
            "feature_names": iris.feature_names,
            "training_samples": len(iris.data),
        },
        MODEL_PATH,
    )

    print(f"Model saved: {MODEL_PATH}")
    print(f"Training samples: {len(iris.data)}")
    print(f"Classes: {iris.target_names.tolist()}")


if __name__ == "__main__":
    train_model()
