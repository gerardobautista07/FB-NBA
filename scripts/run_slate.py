from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class _FallbackFirstBasketModel:
    """Respaldo compatible con joblib/pickle cuando el bundle usa el modelo fallback."""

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


def _load_bundle_safe(bundle_path: Path):
    if not bundle_path.exists():
        return None
    try:
        return joblib.load(bundle_path)
    except AttributeError:
        import sys

        train_mod = sys.modules.get("scripts.train_first_basket")
        run_mod = sys.modules.get("scripts.run_slate")
        added_train = False
        added_run = False
        if train_mod is not None and not hasattr(train_mod, "_FallbackFirstBasketModel"):
            setattr(train_mod, "_FallbackFirstBasketModel", _FallbackFirstBasketModel)
            added_train = True
        if run_mod is not None and not hasattr(run_mod, "_FallbackFirstBasketModel"):
            setattr(run_mod, "_FallbackFirstBasketModel", _FallbackFirstBasketModel)
            added_run = True
        try:
            return joblib.load(bundle_path)
        finally:
            if added_train and train_mod is not None:
                delattr(train_mod, "_FallbackFirstBasketModel")
            if added_run and run_mod is not None:
                delattr(run_mod, "_FallbackFirstBasketModel")


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _predict_calibrated(calibrator, probs: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return probs
    for method_name in ("predict_proba", "predict", "transform", "calibrate"):
        if hasattr(calibrator, method_name):
            out = getattr(calibrator, method_name)(probs)
            arr = np.asarray(out, dtype=float)
            return arr[:, 1] if arr.ndim == 2 else arr
    if callable(calibrator):
        out = calibrator(probs)
        arr = np.asarray(out, dtype=float)
        return arr[:, 1] if arr.ndim == 2 else arr
    return probs


def _default_slate() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "game_id": "slate_001",
            "home_team": "BOS",
            "away_team": "LAL",
            "home_center": "A. Horford",
            "away_center": "A. Davis",
            "team_off_rating_diff": 2.5,
            "pace_avg": 99.5,
        },
        {
            "game_id": "slate_002",
            "home_team": "DEN",
            "away_team": "MIA",
            "home_center": "N. Jokic",
            "away_center": "B. Adebayo",
            "team_off_rating_diff": 3.0,
            "pace_avg": 98.0,
        },
    ])


def _elo_map(elo_df: pd.DataFrame) -> dict[str, float]:
    if elo_df.empty:
        return {}
    key_col = next((c for c in ("player", "athlete_name", "name", "team") if c in elo_df.columns), None)
    val_col = next((c for c in ("elo", "rating", "tipoff_elo", "elo_rating") if c in elo_df.columns), None)
    if key_col is None or val_col is None:
        return {}
    return dict(
        zip(
            elo_df[key_col].astype(str).str.strip(),
            pd.to_numeric(elo_df[val_col], errors="coerce").fillna(1500.0),
        )
    )


def _shares_by_team(shares_df: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    if shares_df.empty:
        return {}
    team_col = next((c for c in ("team", "team_abbreviation", "equipo") if c in shares_df.columns), None)
    player_col = next((c for c in ("player", "athlete_name", "name", "jugador") if c in shares_df.columns), None)
    share_col = next((c for c in ("share", "smoothed_share", "first_basket_share", "prob") if c in shares_df.columns), None)
    if team_col is None or player_col is None or share_col is None:
        return {}

    grouped: dict[str, list[tuple[str, float]]] = {}
    for team, grp in shares_df.groupby(shares_df[team_col].astype(str).str.strip()):
        pairs = [
            (str(r[player_col]).strip(), float(r[share_col]))
            for _, r in grp.iterrows()
            if pd.notna(r[share_col])
        ]
        total = sum(p for _, p in pairs)
        if total > 0:
            pairs = [(name, p / total) for name, p in pairs]
        pairs.sort(key=lambda x: x[1], reverse=True)
        grouped[team] = pairs
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera probabilidades de First Basket para la jornada.")
    parser.add_argument("--slate", type=Path, default=None)
    parser.add_argument("--elo", type=Path, default=Path("datos/tipoff_elo_ratings.parquet"))
    parser.add_argument("--shares", type=Path, default=Path("datos/player_first_basket_shares.parquet"))
    parser.add_argument("--model-bundle", type=Path, default=Path("modelos/first_basket_v1/model_bundle.joblib"))
    parser.add_argument("--output", type=Path, default=Path("datos/slate_predictions.parquet"))
    args = parser.parse_args()

    slate_df = _read_table(args.slate) if args.slate and args.slate.exists() else _default_slate()
    elo_lookup = _elo_map(_read_table(args.elo)) if args.elo.exists() else {}
    team_shares = _shares_by_team(_read_table(args.shares)) if args.shares.exists() else {}

    bundle = _load_bundle_safe(args.model_bundle)
    model = bundle.get("model") if isinstance(bundle, dict) else None
    calibrator = bundle.get("calibrator") if isinstance(bundle, dict) else None
    feature_cols = bundle.get("feature_columns") if isinstance(bundle, dict) else None

    rows = []
    for _, game in slate_df.iterrows():
        home_team = str(game.get("home_team", "")).strip()
        away_team = str(game.get("away_team", "")).strip()
        home_center = str(game.get("home_center", "")).strip()
        away_center = str(game.get("away_center", "")).strip()

        home_elo = elo_lookup.get(home_center, elo_lookup.get(home_team, 1500.0))
        away_elo = elo_lookup.get(away_center, elo_lookup.get(away_team, 1500.0))
        home_tip_prob = 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo) / 400.0))

        feat_row = {
            "is_home_tip_winner": 1.0 if home_tip_prob >= 0.5 else 0.0,
            "tip_win_prob": float(home_tip_prob),
            "team_off_rating_diff": float(game.get("team_off_rating_diff", 0.0)),
            "pace_avg": float(game.get("pace_avg", 99.0)),
        }

        if model is not None:
            cols = feature_cols or list(feat_row.keys())
            X_game = pd.DataFrame([{c: feat_row.get(c, 0.0) for c in cols}])
            raw_prob = np.asarray(model.predict_proba(X_game), dtype=float)
            raw_p = float(raw_prob[0, 1] if raw_prob.ndim == 2 else raw_prob[0])
            tip_scorer_prob = float(np.clip(_predict_calibrated(calibrator, np.array([raw_p]))[0], 0.0, 1.0))
        else:
            tip_scorer_prob = 0.65

        home_fb_prob = float(
            np.clip(
                home_tip_prob * tip_scorer_prob + (1.0 - home_tip_prob) * (1.0 - tip_scorer_prob),
                0.0,
                1.0,
            )
        )
        away_fb_prob = 1.0 - home_fb_prob

        home_players = team_shares.get(home_team, [])
        away_players = team_shares.get(away_team, [])
        top_home = home_players[0] if home_players else ("N/A", 0.0)
        top_away = away_players[0] if away_players else ("N/A", 0.0)

        rows.append({
            "game_id": str(game.get("game_id", "")),
            "matchup": f"{away_team} @ {home_team}",
            "home_tip_prob": round(home_tip_prob, 4),
            "home_first_basket_prob": round(home_fb_prob, 4),
            "away_first_basket_prob": round(away_fb_prob, 4),
            "top_home_scorer": top_home[0],
            "top_home_scorer_prob": round(home_fb_prob * top_home[1], 4),
            "top_away_scorer": top_away[0],
            "top_away_scorer_prob": round(away_fb_prob * top_away[1], 4),
        })

    out_df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        out_df.to_csv(args.output, index=False)
    else:
        out_df.to_parquet(args.output, index=False)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
