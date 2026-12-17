# W11D1 Test Results

Date: 08 December 2026

## Automated Tests

Command:
python -m pytest .\tests\test_experiment.py -v

Result: 3 passed, 2 warnings in 16.79 seconds.

- [x] Five completed MLflow runs verified.
- [x] Experiment summary and best accuracy verified.
- [x] Registered champion model loaded and prediction verified.

## REST Serving Verification

- Server started using serve_model.py.
- Health endpoint: GET /ping responded successfully.
- Prediction endpoint: POST /invocations returned prediction 0.
- Sample: [5.1, 3.5, 1.4, 0.2].
- Expected class: 0 (Iris setosa).
- Result: PASS.

## Warnings

- SQLAlchemy noload loader deprecation warning.
- Scikit-learn feature-name warning during prediction.

Both warnings were non-blocking. All automated tests passed.

Overall status: PASS.
