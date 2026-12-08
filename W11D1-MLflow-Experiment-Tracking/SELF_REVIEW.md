# W11D1 Self Review

## Completed
- [x] Created an MLflow experiment tracking workflow.
- [x] Trained and evaluated five Random Forest configurations.
- [x] Logged parameters, metrics, and model artifacts.
- [x] Compared five experiment runs.
- [x] Registered the selected model in MLflow Model Registry.
- [x] Assigned the champion alias.
- [x] Loaded the registered model and verified a prediction.
- [x] Started MLflow model serving locally.
- [x] Verified the REST health endpoint.
- [x] Verified REST prediction through /invocations.
- [x] Created automated pytest tests.
- [x] All 3 automated tests passed.
- [x] Saved test results and experiment summaries.

## Best result
- Test accuracy: 96.67%.
- Selected run: 2.
- Model: W11D1_Iris_RandomForest_Classifier.
- Registered version: 1.
- Alias: champion.

## REST Prediction Evidence
- Endpoint: http://127.0.0.1:8080/invocations
- Input: Iris sample [5.1, 3.5, 1.4, 0.2].
- Output: prediction 0 (Iris setosa).
- Result: PASS.

## Viva Questions
1. Experiment vs run: An experiment groups related runs. A run is one execution that records parameters, metrics, and artifacts.
2. Model registration vs artifact logging: Artifact logging saves model files within a run. Registration creates a managed model version in the Model Registry.
3. A/B testing: Comparing candidate models under controlled conditions using evaluation metrics or traffic splits.
4. Model alias: A named reference such as champion that points to a registered model version.

## Pending
- CIA Full Stack Mentor Mode review and two review interactions.
- Final Git commits, push, and pull request.
