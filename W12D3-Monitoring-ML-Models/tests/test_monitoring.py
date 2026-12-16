import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from monitoring.monitor import (
    calculate_psi,
    detect_feature_drift,
    evaluate_performance,
    evaluate_predictions,
    generate_report,
    load_model,
    load_monitoring_data,
    save_report,
)


def test_psi_is_zero_for_identical_data():
    values = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    assert calculate_psi(values, values) == 0.0


def test_psi_detects_distribution_change():
    reference = np.linspace(0, 10, 500)
    current = np.linspace(20, 30, 500)
    assert calculate_psi(reference, current) > 0.2


def test_feature_drift_returns_all_features():
    reference, _, names = load_monitoring_data()
    result = detect_feature_drift(reference, reference, names)
    assert len(result) == 4
    assert all(item["status"] == "stable" for item in result.values())


def test_prediction_distribution():
    model, classes = load_model()
    reference, _, _ = load_monitoring_data()

    result = evaluate_predictions(model, reference, classes)

    assert result["total_predictions"] == 150
    assert sum(result["class_distribution"].values()) == 150


def test_performance_metrics():
    model, _ = load_model()
    reference, labels, _ = load_monitoring_data()

    result = evaluate_performance(model, reference, labels)

    assert result["accuracy"] >= 0.85
    assert 0 <= result["macro_f1"] <= 1


def test_monitoring_report_without_labels():
    model, classes = load_model()
    reference, _, names = load_monitoring_data()

    report = generate_report(
        model, reference, reference, names, classes
    )

    assert report["overall_status"] == "HEALTHY"
    assert report["samples_monitored"] == 150
    assert "feature_drift" in report


def test_report_is_saved(tmp_path):
    report = {"overall_status": "HEALTHY"}
    output = tmp_path / "report.json"

    save_report(report, output)

    assert output.exists()
    assert '"HEALTHY"' in output.read_text()
