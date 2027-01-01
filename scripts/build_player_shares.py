from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def compute_player_first_basket_shares(
    history_df: pd.DataFrame,
    prior_games: float = 15.0,
    base_share: float = 0.20,
) -> pd.DataFrame:
    work = history_df.dropna(subset=["first_scorer_team", "first_scorer_name"]).copy()
    work["first_scorer_team"] = work["first_scorer_team"].astype(str).str.strip()
    work["first_scorer_name"] = work["first_scorer_name"].astype(str).str.strip()

    team_totals = (
        work.groupby("first_scorer_team", as_index=False)
        .size()
        .rename(columns={"size": "team_first_baskets"})
    )
    player_counts = (
        work.groupby(["first_scorer_team", "first_scorer_name"], as_index=False)
        .size()
        .rename(columns={"size": "player_first_baskets"})
    )

    merged = player_counts.merge(team_totals, on="first_scorer_team", how="left")
    merged["raw_share"] = merged["player_first_baskets"] / merged["team_first_baskets"].clip(lower=1)
    merged["smoothed_share"] = (
        merged["player_first_baskets"] + prior_games * base_share
    ) / (merged["team_first_baskets"] + prior_games)

    merged = merged.rename(
        columns={
            "first_scorer_team": "team",
            "first_scorer_name": "player",
        }
    ).sort_values(["team", "smoothed_share"], ascending=[True, False])

    merged["raw_share"] = merged["raw_share"].round(4)
    merged["smoothed_share"] = merged["smoothed_share"].round(4)
    return merged.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcula participación suavizada de First Basket por jugador.")
    parser.add_argument("--input", default=Path("datos/first_basket_history.parquet"), type=Path)
    parser.add_argument("--output", default=Path("datos/player_first_basket_shares.parquet"), type=Path)
    parser.add_argument("--prior-games", default=15.0, type=float)
    parser.add_argument("--base-share", default=0.20, type=float)
    args = parser.parse_args()

    df = (
        pd.read_csv(args.input)
        if args.input.suffix.lower() == ".csv"
        else pd.read_parquet(args.input)
    )
    shares_df = compute_player_first_basket_shares(
        df,
        prior_games=args.prior_games,
        base_share=args.base_share,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        shares_df.to_csv(args.output, index=False)
    else:
        shares_df.to_parquet(args.output, index=False)

    print(f"Jugadores procesados: {len(shares_df)} en {args.output}")


if __name__ == "__main__":
    main()
