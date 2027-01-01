from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
import pkgutil
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import models
from models.calibration import ProbabilityCalibrator


class _FallbackFirstBasketModel:
    """Respaldo si el paquete models/ no expone una clase compatible con fit/predict_proba."""

    def __init__(self) -> None:
        self.backend_ = "sklearn_logreg_fallback"
        self.estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self._single_class: int | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_FallbackFirstBasketModel":
        classes = np.unique(y)
        if len(classes) < 2:
            self._single_class = int(classes[0])
        else:
            self._single_class = None
            self.estimator.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._single_class is not None:
            val = 0.99 if self._single_class == 1 else 0.01
            return np.full(len(X), val, dtype=float)
        return self.estimator.predict_proba(X)[:, 1]


def _load_model_factory():
    if hasattr(models, "__path__"):
        for _, mod_name, _ in pkgutil.iter_modules(models.__path__):
            if mod_name == "calibration":
                continue
            mod = importlib.import_module(f"models.{mod_name}")
            for _, obj in inspect.getmembers(mod, inspect.isclass):
                if (
                    obj.__module__ == mod.__name__
                    and obj is not ProbabilityCalibrator
                    and hasattr(obj, "fit")
                    and hasattr(obj, "predict_proba")
                ):
                    return obj, obj.__name__
    return _FallbackFirstBasketModel, _FallbackFirstBasketModel.__name__


def _predict_calibrated(calibrator: ProbabilityCalibrator, probs: np.ndarray) -> np.ndarray:
    for method_name in ("predict_proba", "predict", "transform", "calibrate"):
        if hasattr(calibrator, method_name):
            out = getattr(calibrator, method_name)(probs)
            arr = np.asarray(out, dtype=float)
            return arr[:, 1] if arr.ndim == 2 else arr
    if callable(calibrator):
        out = calibrator(probs)
        arr = np.asarray(out, dtype=float)
        return arr[:, 1] if arr.ndim == 2 else arr
    raise AttributeError("ProbabilityCalibrator no expone un método de predicción compatible.")


def build_training_frame(history_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    work = history_df.dropna(subset=["tip_winner_team", "first_scorer_team"]).copy()
    work["tip_winner_team"] = work["tip_winner_team"].astype(str).str.strip()
    work["first_scorer_team"] = work["first_scorer_team"].astype(str).str.strip()

    y = (work["tip_winner_team"] == work["first_scorer_team"]).astype(int).to_numpy()

    X = pd.DataFrame({
        "is_home_tip_winner": work.get("is_home_tip_winner", pd.Series(0.5, index=work.index)).astype(float),
        "tip_win_prob": work.get("tip_win_prob", pd.Series(0.55, index=work.index)).astype(float),
        "team_off_rating_diff": work.get("team_off_rating_diff", pd.Series(0.0, index=work.index)).astype(float),
        "pace_avg": work.get("pace_avg", pd.Series(99.0, index=work.index)).astype(float),
    })
    return X, y


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def log_loss_score(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1.0 - p)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(probs)) * abs(np.mean(probs[mask]) - np.mean(y_true[mask]))
    return float(ece)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena, calibra y serializa el modelo de First Basket.")
    parser.add_argument("--input", default=Path("datos/first_basket_history.parquet"), type=Path)
    parser.add_argument("--out-dir", default=Path("modelos/first_basket_v1"), type=Path)
    parser.add_argument("--val-ratio", default=0.20, type=float)
    args = parser.parse_args()

    df = (
        pd.read_csv(args.input)
        if args.input.suffix.lower() == ".csv"
        else pd.read_parquet(args.input)
    )
    X, y = build_training_frame(df)
    if len(X) < 10:
        raise ValueError(f"Se requieren al menos 10 juegos para entrenar; recibidos: {len(X)}")

    split_idx = max(1, int(len(X) * (1.0 - args.val_ratio)))
    X_train, y_train = X.iloc[:split_idx], y[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y[split_idx:]

    model_cls, model_class_name = _load_model_factory()
    model = model_cls().fit(X_train, y_train)
    raw_val = np.asarray(model.predict_proba(X_val), dtype=float)
    if raw_val.ndim == 2:
        raw_val = raw_val[:, 1]

    has_two_classes = len(np.unique(y_val)) >= 2
    if has_two_classes:
        calibrator = ProbabilityCalibrator(method="platt").fit(raw_val, y_val)
        cal_val = _predict_calibrated(calibrator, raw_val)
    else:
        calibrator = None
        cal_val = raw_val

    metrics = {
        "model_class": model_class_name,
        "backend": getattr(model, "backend_", "unknown"),
        "rows_total": int(len(X)),
        "val_rows": int(len(X_val)),
        "calibrated": has_two_classes,
        "raw_brier": brier_score(y_val, raw_val),
        "cal_brier": brier_score(y_val, cal_val),
        "cal_log_loss": log_loss_score(y_val, cal_val),
        "cal_ece": expected_calibration_error(y_val, cal_val),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "calibrator": calibrator,
        "feature_columns": list(X.columns),
        "metrics": metrics,
    }
    joblib.dump(bundle, args.out_dir / "model_bundle.joblib")
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
