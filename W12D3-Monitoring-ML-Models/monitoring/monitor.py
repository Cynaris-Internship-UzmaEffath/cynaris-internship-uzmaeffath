"""Production ML model monitoring utilities."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model.joblib"


def load_monitoring_data():
    """Load original Iris training data as reference."""
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names


def calculate_psi(reference, current, bins=10):
    """Calculate Population Stability Index."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.maximum(ref_counts / len(reference), 0.0001)
    cur_pct = np.maximum(cur_counts / len(current), 0.0001)

    return float(
        np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    )


def detect_feature_drift(reference, current, feature_names):
    """Calculate PSI for every input feature."""
    results = {}

    for index, name in enumerate(feature_names):
        psi = calculate_psi(
            reference[:, index],
            current[:, index],
        )

        results[name] = {
            "psi": round(psi, 4),
            "status": (
                "high_drift" if psi >= 0.2
                else "moderate_drift" if psi >= 0.1
                else "stable"
            ),
        }

    return results


def evaluate_predictions(model, features, target_names):
    """Monitor prediction distribution."""
    predictions = model.predict(features)

    counts = {
        name: int(np.sum(predictions == index))
        for index, name in enumerate(target_names)
    }

    return {
        "total_predictions": len(predictions),
        "class_distribution": counts,
    }


def evaluate_performance(model, features, labels):
    """Evaluate model performance when ground-truth labels exist."""
    predictions = model.predict(features)

    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_f1": round(
            float(f1_score(labels, predictions, average="macro")), 4
        ),
    }


def generate_report(model, current, reference, feature_names,
                    target_names, labels=None):
    """Generate a complete monitoring report."""
    drift = detect_feature_drift(
        reference, current, feature_names
    )

    predictions = evaluate_predictions(
        model, current, target_names
    )

    report = {
        "monitor": "W12D3 Production ML Monitoring",
        "samples_monitored": len(current),
        "feature_drift": drift,
        "prediction_distribution": predictions,
        "alerts": [],
    }

    for feature, result in drift.items():
        if result["psi"] >= 0.2:
            report["alerts"].append(
                f"High feature drift detected: {feature}"
            )

    if labels is not None:
        performance = evaluate_performance(model, current, labels)
        report["model_performance"] = performance

        if performance["accuracy"] < 0.85:
            report["alerts"].append(
                "Model accuracy below 85% threshold"
            )
    else:
        report["model_performance"] = (
            "Not evaluated: ground-truth labels unavailable"
        )

    report["overall_status"] = (
        "ALERT" if report["alerts"] else "HEALTHY"
    )

    return report


def save_report(report, path):
    """Save monitoring results as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)


def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact["model"], artifact["target_names"]


def run_monitoring():
    """Run monitoring against deterministic synthetic production data."""
    model, target_names = load_model()
    reference, _, feature_names = load_monitoring_data()

    rng = np.random.default_rng(42)

    current = reference[
        rng.integers(0, len(reference), size=100)
    ].copy()

    # Simulate a change in incoming petal measurements.
    current[:, 2] += 1.0
    current[:, 3] += 0.5

    report = generate_report(
        model=model,
        current=current,
        reference=reference,
        feature_names=feature_names,
        target_names=target_names,
    )

    output_path = BASE_DIR / "reports" / "monitoring_report.json"
    save_report(report, output_path)

    print(json.dumps(report, indent=4))
    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    run_monitoring()
