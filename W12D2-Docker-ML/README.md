# W12D2 — Containerising ML Apps with Docker

## Overview

This project demonstrates containerisation and CI/CD for a machine learning prediction API.

It uses a Random Forest classifier trained on the Iris dataset and exposes predictions through FastAPI.

## Technology Stack

- Python 3.11
- FastAPI
- Scikit-learn
- Docker
- GitHub Actions
- GitHub Container Registry (GHCR)
- Pytest
- Ruff

## Project Structure

```text
W12D2-Docker-ML/
├── app/
│   ├── __init__.py
│   └── main.py
├── tests/
│   └── test_api.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-dev.txt
├── train_model.py
├── MONITORING.md
├── README.md
└── SELF_REVIEW.md
```

## Run Locally Without Docker

Install dependencies:

```bash
pip install -r requirements-dev.txt
```

Generate the model:

```bash
python train_model.py
```

Run tests:

```bash
pytest -v
```

Run lint:

```bash
ruff check app tests train_model.py
```

Start the API:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

Health endpoint: http://127.0.0.1:8000/health

## Docker Commands

Build:

```bash
docker build -t w12d2-docker-ml:latest .
```

Run:

```bash
docker run -d --name w12d2-ml-api -p 8000:8000 w12d2-docker-ml:latest
```

Check container:

```bash
docker ps
docker inspect --format='{{.State.Health.Status}}' w12d2-ml-api
```

Test health:

```bash
curl http://localhost:8000/health
```

Stop and remove:

```bash
docker stop w12d2-ml-api
docker rm w12d2-ml-api
```

## CI/CD Pipeline

GitHub Actions performs:

1. Ruff lint checks.
2. Automated pytest execution.
3. Docker image build.
4. Docker image publishing to GHCR on branch pushes.

Pull requests run the validation and image build without publishing.

## Model Prediction Example

POST `/predict`

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}
```

## Monitoring

See [MONITORING.md](MONITORING.md) for health checks, performance metrics, alert thresholds, model drift and retraining strategy.

## Limitations

The project demonstrates a containerised ML API and CI/CD workflow. Live monitoring dashboards and automatic retraining are future extensions.
