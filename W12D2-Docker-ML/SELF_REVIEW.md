# W12D2 Self-Review Checklist

## Implementation
- [x] Dedicated W12D2 project created.
- [x] FastAPI prediction application included.
- [x] Model training script included.
- [x] Dockerfile configured.
- [x] Non-root container user configured.
- [x] Docker health check configured.
- [ ] Docker image built locally.
- [ ] Container started locally.
- [x] API health endpoint verified locally.
- [x] Prediction endpoint verified locally.

## Testing and CI/CD
- [x] Dependencies installed.
- [x] Ruff lint checks passed.
- [x] All six pytest tests passed.
- [x] GitHub Actions workflow added to repository root.
- [ ] GitHub Actions lint job verified remotely.
- [ ] GitHub Actions test job verified remotely.
- [ ] Remote Docker build verified.
- [x] GHCR publishing configured.
- [ ] GHCR publishing verified.

## Documentation
- [x] README completed.
- [x] Monitoring strategy documented.
- [x] Proposed alert thresholds documented.
- [x] Retraining triggers documented.
- [x] Limitations documented.
- [x] Local Docker verification limitation disclosed.

## Evidence and Git
- [x] API health response verified.
- [x] Prediction response verified.
- [x] Six passing tests verified.
- [x] Ruff checks verified.
- [ ] Two descriptive commits created.
- [ ] Changes pushed to feature branch.
- [ ] Pull request status verified.
- [ ] CIA interaction 1 completed and logged.
- [ ] CIA interaction 2 completed and logged.

## Verification Notes

Local environment: Python 3.11.9.

API health: healthy; model_loaded=True.

Sample prediction: setosa.

Tests: 6 passed.

Lint: all checks passed.

Docker was not installed locally. Docker image building and container execution were not performed locally. GitHub Actions and GHCR results must be verified separately.
