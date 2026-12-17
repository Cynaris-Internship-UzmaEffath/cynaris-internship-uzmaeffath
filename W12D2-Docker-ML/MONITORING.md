# Monitoring Strategy — W12D2

## 1. Application Metrics

| Metric | Purpose |
|---|---|
| API availability | Detect service downtime |
| Request count | Track prediction traffic |
| Response latency | Identify slow predictions |
| HTTP error rate | Detect failed requests |
| Prediction distribution | Identify unusual output patterns |
| Input feature distribution | Detect data drift |
| CPU usage | Monitor container processing |
| Memory usage | Detect excessive resource consumption |
| Model version | Track deployed model changes |

## 2. Proposed Alert Thresholds

| Condition | Initial threshold | Action |
|---|---|---|
| Health check failure | 2 consecutive failures | Inspect API and service |
| HTTP 5xx error rate | Above 5% over 5 minutes | Investigate application errors |
| P95 latency | Above 1 second for 5 minutes | Investigate performance |
| Memory usage | Above 85% for 5 minutes | Inspect memory consumption |
| Feature drift | PSI above 0.2 | Investigate incoming data |

These are proposed thresholds, not measured production results.

## 3. Container Monitoring

Monitor:

- Docker container health status.
- Container restart count.
- CPU and memory utilisation.
- Application logs.
- API endpoint availability.

The Dockerfile includes a HEALTHCHECK instruction targeting the API health endpoint. Container health behaviour has not been locally tested because Docker was not installed.

## 4. Model Monitoring

Monitor incoming feature distributions and prediction class distributions.

Compare incoming features with the training reference distribution using statistical methods such as Population Stability Index (PSI).

When labelled data becomes available, evaluate model performance using appropriate classification metrics.

## 5. Retraining Triggers

Consider retraining when:

- Validated model performance falls below the agreed threshold.
- Sustained feature drift is detected.
- New representative labelled data becomes available.
- A new model performs better during validation.

Retraining process:

1. Validate incoming training data.
2. Train a candidate model.
3. Evaluate against the current baseline.
4. Run automated tests.
5. Approve and deploy the new model.

Data drift alone must not automatically trigger deployment.

## 6. Monitoring Tools

| Tool | Purpose |
|---|---|
| FastAPI | API health and prediction endpoints |
| Docker | Container health and resource monitoring |
| GitHub Actions | CI/CD build and test monitoring |
| Python logging | Application event tracking |
| Prometheus | Future metrics collection |
| Grafana | Future monitoring dashboards |

## 7. Security

- Run containers as a non-root user.
- Keep secrets outside source code.
- Use GitHub Actions secrets for registry authentication.
- Avoid logging sensitive input data.
- Use trusted and maintained base images.

## 8. Current Limitations

The API health and prediction endpoints have been verified locally. Automated tests and lint checks have passed.

Docker configuration is included, but local image building and container execution were not performed. GitHub Actions execution, GHCR publishing, Prometheus, Grafana, automated alert delivery, live drift detection, and automatic retraining remain unverified or future extensions.
