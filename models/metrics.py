from __future__ import annotations

import numpy as np


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss_score(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(np.mean(y[mask]) - np.mean(p[mask]))
    return float(ece)
