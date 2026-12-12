import numpy as np
import pandas as pd
import pytest

from calibrated_probability.app import run_experiment
from calibrated_probability.calibration import PlattScaler
from calibrated_probability.data import load_dataset, split_dataset
from calibrated_probability.evaluation import expected_calibration_error


def test_ece_weights_each_bin_by_its_sample_fraction() -> None:
    outcomes = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.9, 0.1, 0.1])

    assert expected_calibration_error(outcomes, probabilities, n_bins=2) == pytest.approx(0.1)


def test_ece_handles_probability_one_in_last_bin() -> None:
    assert expected_calibration_error([1, 0], [1.0, 0.0], n_bins=10) == 0.0


@pytest.mark.parametrize(
    ("outcomes", "probabilities", "n_bins"),
    [
        ([1], [0.2, 0.3], 10),
        ([1], [0.2], 0),
        ([1], [1.1], 10),
        ([2], [0.5], 10),
    ],
)
def test_ece_rejects_invalid_inputs(outcomes, probabilities, n_bins) -> None:
    with pytest.raises(ValueError):
        expected_calibration_error(outcomes, probabilities, n_bins=n_bins)


def test_platt_scaler_returns_probabilities() -> None:
    raw = np.linspace(0.05, 0.95, 100)
    outcomes = (raw > 0.55).astype(int)
    calibrated = PlattScaler().fit(raw, outcomes).predict(raw)

    assert calibrated.shape == raw.shape
    assert np.isfinite(calibrated).all()
    assert ((calibrated >= 0) & (calibrated <= 1)).all()


def test_split_is_stratified_and_partitions_do_not_overlap() -> None:
    features, target = load_dataset()
    splits = split_dataset(features, target, random_state=10)

    indices = [
        set(splits.X_train.index),
        set(splits.X_calibration.index),
        set(splits.X_test.index),
    ]
    assert not (indices[0] & indices[1] or indices[0] & indices[2] or indices[1] & indices[2])
    assert len(splits.X_train) + len(splits.X_calibration) + len(splits.X_test) == len(features)
    for outcome in (splits.y_train, splits.y_calibration, splits.y_test):
        assert 0.3 < outcome.mean() < 0.5


def test_experiment_writes_results_and_keeps_probabilities_valid(tmp_path) -> None:
    metrics = run_experiment(tmp_path, random_state=7, n_bins=8)

    assert len(metrics) == 4
    assert {"ece", "brier_score", "roc_auc", "log_loss", "accuracy_at_0.5"} <= set(
        metrics.columns
    )
    assert {"metrics.csv", "test_predictions.csv", "calibration_comparison.png", "report.md"} <= {
        path.name for path in tmp_path.iterdir()
    }

    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    probability_columns = [column for column in predictions if column.endswith("_probability")]
    assert len(probability_columns) == 4
    assert np.isfinite(predictions[probability_columns].to_numpy()).all()
    assert ((predictions[probability_columns] >= 0) & (predictions[probability_columns] <= 1)).all().all()
    assert "Held-out results" in (tmp_path / "report.md").read_text(encoding="utf-8")
