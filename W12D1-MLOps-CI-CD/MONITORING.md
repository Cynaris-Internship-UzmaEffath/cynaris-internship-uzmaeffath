# Monitoring Strategy — W12D1

## 1. Metrics

| Metric | Purpose |
|---|---|
| API availability | Detect service downtime |
| Request count | Understand API traffic |
| Response latency | Identify slow predictions |
| HTTP error rate | Detect failed requests |
| Prediction distribution | Identify unusual output patterns |
| Input feature distribution | Detect potential data drift |
| CPU and memory | Monitor container resource usage |
| Model version | Track deployed model changes |

## 2. Initial Alert Thresholds

| Condition | Initial threshold | Response |
|---|---|---|
| API health failure | 2 consecutive failures | Inspect application and container |
| HTTP 5xx rate | Above 5% over 5 minutes | Investigate API errors |
| P95 prediction latency | Above 1 second for 5 minutes | Inspect resource usage |
| Memory usage | Above 85% for 5 minutes | Investigate memory consumption |
| Input data drift | PSI above 0.2 | Investigate incoming feature distribution |

These are example thresholds, not measured production results.

## 3. Model Monitoring

Monitor incoming feature distributions and prediction class distributions.

Compare incoming data with the training reference distribution. Use a suitable statistical drift method such as Population Stability Index (PSI).

Do not treat data drift alone as proof of model failure. Validate against labelled data when available.

## 4. Retraining Triggers

Consider retraining when:
- Validated model performance falls below the agreed threshold.
- Sustained feature drift is detected.
- New representative labelled training data becomes available.
- A new model version demonstrates better validation performance.

Retraining must include:
1. Data validation.
2. Model training.
3. Evaluation against a baseline.
4. Regression testing.
5. Approval before deployment.

## 5. Tools

- FastAPI: health and prediction endpoints.
- Docker: container lifecycle and resource checks.
- GitHub Actions: CI status and build results.
- Python logging: application events.
- Future extension: Prometheus and Grafana.

## 6. Security

- Never store secrets in source code.
- Use GitHub Actions secrets for registry authentication.
- Avoid logging sensitive input data.
- Run the application as a non-root container user.

## 7. Limitations

The current project demonstrates monitoring strategy documentation and basic health checks. It does not yet implement Prometheus, Grafana, automated drift detection, alert delivery or automatic retraining.
