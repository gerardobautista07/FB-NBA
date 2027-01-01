from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd


def audit_table(df: pd.DataFrame) -> dict[str, object]:
    total_games = int(len(df))
    missing_tip = int(df["tip_winner_team"].isna().sum()) if "tip_winner_team" in df.columns else total_games
    missing_scorer = int(df["first_scorer_name"].isna().sum()) if "first_scorer_name" in df.columns else total_games
    missing_team = int(df["first_scorer_team"].isna().sum()) if "first_scorer_team" in df.columns else total_games
    ft_rate = float(df["is_free_throw"].fillna(False).mean()) if "is_free_throw" in df.columns and total_games else 0.0
    to_rate = (
        float(df["turnover_before_first_shot"].fillna(False).mean())
        if "turnover_before_first_shot" in df.columns and total_games
        else 0.0
    )

    return {
        "total_games": total_games,
        "missing_tip_winner": missing_tip,
        "missing_first_scorer": missing_scorer,
        "missing_first_scorer_team": missing_team,
        "free_throw_first_basket_rate": round(ft_rate, 4),
        "turnover_before_first_shot_rate": round(to_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita cobertura y calidad del dataset de First Basket.")
    parser.add_argument("--input", default=Path("datos/first_basket_history.parquet"), type=Path)
    parser.add_argument("--output", default=Path("resultados/first_basket_audit.json"), type=Path)
    args = parser.parse_args()

    df = (
        pd.read_csv(args.input)
        if args.input.suffix.lower() == ".csv"
        else pd.read_parquet(args.input)
    )
    report = audit_table(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
