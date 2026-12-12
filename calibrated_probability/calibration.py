"""Platt scaling fitted on a held-out calibration partition."""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattScaler:
    """Fit a sigmoid mapping from base-model probabilities to outcomes."""

    def __init__(self) -> None:
        self._model = LogisticRegression(solver="lbfgs", max_iter=1000)

    @staticmethod
    def _log_odds(probabilities: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    def fit(self, probabilities: np.ndarray, outcomes: np.ndarray) -> "PlattScaler":
        self._model.fit(self._log_odds(probabilities), outcomes)
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(self._log_odds(probabilities))[:, 1]
