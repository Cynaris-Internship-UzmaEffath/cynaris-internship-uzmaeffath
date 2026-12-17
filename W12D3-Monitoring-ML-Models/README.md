# W12D3 - Monitoring ML Models in Production

## Overview
This project implements a monitoring pipeline for a trained Iris Random Forest classifier. It detects feature drift, monitors prediction distribution, evaluates model performance when labels are available, and generates a JSON report.

## Technologies
- Python 3.11
- NumPy
- Scikit-learn
- Joblib
- Pytest
- Ruff
- GitHub Actions

## Project Structure
- `model.joblib` – Trained machine learning model.
- `monitoring/monitor.py` – Monitoring and drift detection logic.
- `tests/test_monitoring.py` – Automated tests.
- `reports/monitoring_report.json` – Generated monitoring report.
- `MONITORING.md` – Monitoring strategy.

## Installation
```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
