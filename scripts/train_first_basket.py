from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from models.calibration import ProbabilityCalibrator
from models.metrics import brier_score, expected_calibration_error


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    work = df.copy()
    work["tip_winner_team"] = work["tip_winner_team"].fillna("UNK")
    work["first_scorer_team"] = work["first_scorer_team"].fillna("UNK")
    work["turnover_before_first_shot"] = work["turnover_before_first_shot"].fillna(False).astype(int)
    work["is_free_throw"] = work["is_free_throw"].fillna(False).astype(int)

    y = (work["first_scorer_team"] == work["tip_winner_team"]).astype(int).to_numpy()
    X = pd.get_dummies(
        work[["tip_winner_team", "turnover_before_first_shot", "is_free_throw"]],
        columns=["tip_winner_team"],
        drop_first=False,
    ).astype(float)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena baseline calibrado para First Basket.")
    parser.add_argument("--input", default=Path("datos/first_basket_history.parquet"), type=Path)
    parser.add_argument("--out-dir", default=Path("modelos/first_basket_v1"), type=Path)
    args = parser.parse_args()

    df = (
        pd.read_csv(args.input)
        if args.input.suffix.lower() == ".csv"
        else pd.read_parquet(args.input)
    )
    X, y = build_features(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )

    try:
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        raw_val = model.predict_proba(X_val)[:, 1]
        backend = "lightgbm"
    except Exception:
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=500)
        model.fit(X_train, y_train)
        raw_val = model.predict_proba(X_val)[:, 1]
        backend = "logistic_fallback"

    calibrator = ProbabilityCalibrator(method="platt").fit(raw_val, y_val)
    cal_val = calibrator.predict(raw_val)

    metrics = {
        "backend": backend,
        "rows_total": int(len(df)),
        "val_rows": int(len(y_val)),
        "raw_brier": brier_score(raw_val, y_val),
        "cal_brier": brier_score(cal_val, y_val),
        "cal_log_loss": float(log_loss(y_val, np.clip(cal_val, 1e-6, 1.0 - 1e-6))),
        "cal_ece": expected_calibration_error(cal_val, y_val),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
