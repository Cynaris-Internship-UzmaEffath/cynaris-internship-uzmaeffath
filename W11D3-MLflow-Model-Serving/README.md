# W11D3: MLflow Model Serving & REST API

## Registered Model
- Model: W11D1_Iris_RandomForest_Classifier
- Version: 1
- Alias: champion
- Accuracy: 96.67%

Reuses the registered W11D1 model.

## Start Serving
From repository root:

    python W11D3-MLflow-Model-Serving/serve_model.py

## REST Endpoints
- GET /ping - Health check
- POST /invocations - Model prediction

## Run Tests
    python -m unittest discover -s W11D3-MLflow-Model-Serving/tests -v

## Technologies
Python 3.11, MLflow 3.18, Scikit-learn, SQLite, REST API.
