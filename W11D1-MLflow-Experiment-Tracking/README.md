# W11D1 — MLflow Experiment Tracking

## Overview
A reproducible Iris classification workflow using scikit-learn and MLflow 3.18.0. Five Random Forest configurations were trained, evaluated, tracked, and compared. The best model was registered with the champion alias.

## Technologies
- Python 3.11
- scikit-learn
- MLflow 3.18.0
- SQLite
- pytest

## Results
- Completed MLflow runs: 5
- Best test accuracy: 96.67%
- Registered model: W11D1_Iris_RandomForest_Classifier
- Model version: 1
- Alias: champion

## Run experiment
```powershell
& "..\.venv\Scripts\python.exe" .\experiment.py
