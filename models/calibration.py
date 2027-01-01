from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    """Calibra probabilidades crudas con Platt scaling o regresión isotónica."""

    def __init__(self, method: str = "platt") -> None:
        if method not in {"platt", "isotonic"}:
            raise ValueError(f"Método no soportado: {method}")
        self.method = method
        self._model: LogisticRegression | IsotonicRegression | None = None

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        eps = 1e-6
        clipped = np.clip(probs, eps, 1.0 - eps)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        probs_arr = np.asarray(probs, dtype=float)
        y_arr = np.asarray(y_true, dtype=int)

        if self.method == "platt":
            cal = LogisticRegression()
            cal.fit(self._to_logits(probs_arr), y_arr)
            self._model = cal
        else:
            cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            cal.fit(probs_arr, y_arr)
            self._model = cal
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("El calibrador aún no ha sido entrenado.")
        probs_arr = np.asarray(probs, dtype=float)

        if self.method == "platt":
            return self._model.predict_proba(self._to_logits(probs_arr))[:, 1]
        return self._model.transform(probs_arr)
