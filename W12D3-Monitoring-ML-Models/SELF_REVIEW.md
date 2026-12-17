# W12D3: Monitoring ML Models in Production

## Overview

This project implements a practical monitoring system for a Random Forest
classifier trained on the Iris dataset.

It detects feature distribution drift, tracks prediction distributions,
evaluates model performance when labels are available, and generates
JSON monitoring reports.

## Technology Stack

- Python 3.11
- Scikit-learn
- NumPy
- Joblib
- Population Stability Index (PSI)
- Pytest
- Ruff
- GitHub Actions

## Project Structure

```text
W12D3-Monitoring-ML-Models/
├── monitoring/
│   ├── __init__.py
│   └── monitor.py
├── tests/
│   └── test_monitoring.py
├── reports/
│   └── monitoring_report.json
├── model.joblib
├── requirements.txt
├── requirements-dev.txt
├── MONITORING.md
├── README.md
└── SELF_REVIEW.md
