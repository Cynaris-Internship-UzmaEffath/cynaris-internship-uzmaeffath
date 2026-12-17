# W12D4 – End-to-End MLOps Pipeline Review

## Objective
Review an end-to-end machine learning deployment pipeline integrating Docker, GitHub Actions CI/CD, API testing, and production monitoring.

## Existing Implementation

### Model API and Containerisation
- Project: W12D2-Docker-ML
- Framework: FastAPI
- Model: Random Forest classifier
- Dataset: Iris
- Container base image: Python 3.11 slim
- API port: 8000
- Health endpoint: /health
- Prediction endpoint: /predict
- Docker health check configured.
- Application runs as a non-root user.

### Continuous Integration and Delivery
Workflow: .github/workflows/w12d2-docker-ml.yml

Pipeline stages:
1. Checkout source code.
2. Install Python dependencies.
3. Run Ruff lint checks.
4. Generate model artifact.
5. Run pytest.
6. Build Docker image.
7. Publish image to GitHub Container Registry when permitted.

### Production Monitoring
Project: W12D3-Monitoring-ML-Models

Monitoring includes:
- Population Stability Index (PSI).
- Feature distribution drift.
- Prediction class distribution.
- Accuracy and macro F1 when labels are available.
- API availability and HTTP 5xx rate.
- P95 latency and memory usage.

### Retraining Strategy
Investigate retraining when sustained feature drift or declining model performance is detected. Validate candidate models against holdout data before deployment and retain rollback capability.

## Pipeline Architecture

Source Code → Lint → Tests → Docker Build → Container Registry → Deployment → Monitoring → Retraining Review

## Verification Status
- Existing Docker implementation inspected.
- Existing API endpoints and tests inspected.
- Existing CI workflow inspected.
- Existing monitoring strategy inspected.
- Local Docker CLI availability: Not detected during initial verification.
- Docker image build and container execution: Pending Docker availability.
- CI execution: Pending GitHub Actions run.

## Limitations
This project demonstrates a local MLOps pipeline. Automated production monitoring, notifications, retraining, and deployment are not claimed as implemented.
