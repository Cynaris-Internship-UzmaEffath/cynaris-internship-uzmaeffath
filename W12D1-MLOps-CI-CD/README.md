# W12D1 — MLOps CI/CD for ML Systems

## Overview

A containerised Iris classification API using FastAPI and a Random Forest model.

The project demonstrates model packaging, automated testing, Docker image creation, CI/CD and monitoring.

## Architecture

1. `train_model.py` trains a Random Forest classifier on the Iris dataset.
2. The trained model is saved as `app/model.joblib`.
3. FastAPI exposes prediction and health endpoints.
4. Pytest validates the API.
5. Docker packages the application and model.
6. GitHub Actions runs linting, tests and Docker image publishing.

## Local setup

```powershell
python -m pip install -r requirements-dev.txt
python train_model.py
ruff check app tests train_model.py
pytest -v
```

## Run the API

```powershell
uvicorn app.main:app --reload
```

Open:
- http://127.0.0.1:8000/
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/model-info
- http://127.0.0.1:8000/docs

## Example prediction

POST `/predict`

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

Expected predicted class: `setosa`.

## Docker

Build and run:

```powershell
docker build -t w12d1-iris-ml-api .
docker run --rm -p 8000:8000 w12d1-iris-ml-api
```

Docker builds the model artifact inside the image.

## CI/CD

GitHub Actions runs:
- Ruff lint checks
- Pytest API tests
- Docker image build
- GHCR publishing on branch pushes and manual workflow runs

Pull requests run validation and image building without publishing.

## Registry

The intended registry is GitHub Container Registry (GHCR).

Image tags include the commit SHA and `latest`.

## Limitations

This is an educational Iris classification service. It is not a production clinical or high-stakes prediction system. The example does not implement automatic retraining or live production monitoring.
