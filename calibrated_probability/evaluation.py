"""Probability metrics used for held-out model evaluation."""

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute binary ECE using equally spaced probability bins.

    Each bin's absolute confidence/accuracy gap is weighted by its fraction of
    all observations. Empty bins contribute zero.
    """
    outcomes = np.asarray(y_true).ravel()
    predictions = np.asarray(probabilities, dtype=float).ravel()
    if outcomes.size != predictions.size or outcomes.size == 0:
        raise ValueError("y_true and probabilities must have the same non-zero length.")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    if not np.isfinite(predictions).all() or (
        (predictions < 0).any() or (predictions > 1).any()
    ):
        raise ValueError("probabilities must be finite values between 0 and 1.")
    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("y_true must contain only binary values 0 and 1.")

    bin_indices = np.minimum((predictions * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for bin_index in range(n_bins):
        in_bin = bin_indices == bin_index
        if in_bin.any():
            confidence = predictions[in_bin].mean()
            accuracy = outcomes[in_bin].mean()
            ece += in_bin.mean() * abs(confidence - accuracy)
    return float(ece)


def evaluate_probabilities(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Return discrimination, thresholded, and probability-quality metrics."""
    outcomes = np.asarray(y_true).ravel()
    predictions = np.asarray(probabilities, dtype=float).ravel()
    if outcomes.size != predictions.size or outcomes.size == 0:
        raise ValueError("y_true and probabilities must have the same non-zero length.")
    clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
    return {
        "accuracy_at_0.5": float(accuracy_score(outcomes, predictions >= 0.5)),
        "roc_auc": float(roc_auc_score(outcomes, predictions)),
        "brier_score": float(np.mean((predictions - outcomes) ** 2)),
        "log_loss": float(log_loss(outcomes, clipped, labels=[0, 1])),
        "ece": expected_calibration_error(outcomes, predictions, n_bins=n_bins),
    }
