# Production ML Monitoring Strategy

## 1. Purpose
The objective is to monitor a deployed machine learning model for changes in input data, prediction behaviour, and model performance.

## 2. Metrics

| Metric | Purpose |
|---|---|
| Population Stability Index (PSI) | Detect changes in input feature distributions |
| Prediction distribution | Identify unusual changes in predicted classes |
| Accuracy | Measure prediction correctness when labels are available |
| Macro F1 | Evaluate performance across all classes |
| API availability | Track service availability |
| HTTP 5xx rate | Identify server errors |
| P95 latency | Track prediction response time |
| Memory usage | Monitor resource consumption |

## 3. Feature Drift Thresholds

| PSI | Status | Action |
|---|---|---|
| Below 0.10 | Stable | Continue monitoring |
| 0.10 to 0.19 | Moderate drift | Investigate input distribution |
| 0.20 or above | High drift | Trigger investigation and review |

The current implementation calculates PSI for each Iris input feature and generates alerts for high drift.

## 4. Performance Monitoring
When ground-truth labels become available, calculate accuracy and macro F1.

Proposed alert:
- Accuracy below 0.85: investigate model performance.
- A sustained decline in macro F1: review class-level performance and data quality.

Performance metrics are not calculated when ground-truth labels are unavailable.

## 5. Prediction Distribution
Track the number and proportion of predictions for each class. Investigate unexpected changes in class distribution.

## 6. Infrastructure Alert Policies
The following are proposed production policies, not active integrations in this local project:
- API availability below 99%: investigate service health.
- HTTP 5xx rate above 5%: investigate server errors.
- P95 latency above 500 ms: investigate performance.
- Memory usage above 85%: investigate resource consumption.

## 7. Retraining Strategy
Consider retraining when:
1. High feature drift is sustained.
2. Accuracy or macro F1 falls below the agreed threshold.
3. Input data or class distribution changes significantly.

Before deployment, validate the candidate model against a holdout dataset, compare it with the current model, and retain a rollback option.

## 8. Current Implementation
The W12D3 monitoring module:
- Loads the trained model.
- Compares reference and synthetic input distributions.
- Calculates PSI for each feature.
- Tracks prediction class counts.
- Calculates performance metrics when labels are supplied.
- Generates a JSON report containing alerts and overall status.

## 9. Limitations and Future Improvements
The current implementation is a local demonstration. Future improvements include:
- Prometheus metrics and Grafana dashboards.
- Live API monitoring.
- Automated alert notifications.
- Scheduled monitoring and retraining evaluation.
- Production data validation and model version tracking.

Automatic retraining and deployment are not implemented.
