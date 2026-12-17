"""W12D1 ML prediction API."""

from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

if not MODEL_PATH.exists():
    raise RuntimeError(
        "Model artifact missing. Run python train_model.py first."
    )

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
target_names = artifact["target_names"]

app = FastAPI(
    title="W12D1 Iris ML API",
    description="Dockerised Random Forest prediction service",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        min_length=4,
        max_length=4,
        description="Sepal length, sepal width, petal length, petal width",
    )


@app.get("/")
def root():
    return {
        "message": "W12D1 Iris ML API is running",
        "model": "Random Forest",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "training_samples": artifact["training_samples"],
        "features": artifact["feature_names"],
        "classes": target_names,
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    prediction = int(model.predict([request.features])[0])
    probabilities = model.predict_proba([request.features])[0]

    return {
        "prediction": target_names[prediction],
        "class_index": prediction,
        "probabilities": {
            name: round(float(probability), 4)
            for name, probability in zip(target_names, probabilities)
        },
    }
