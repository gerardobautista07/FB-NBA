from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from games.tipoff_elo import TipoffElo


def build_elo_history(
    jump_balls: pd.DataFrame,
    k_factor: float = 24.0,
    base_rating: float = 1500.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    elo = TipoffElo(k_factor=k_factor, base_rating=base_rating)
    pre_rows: list[dict[str, object]] = []

    for row in jump_balls.itertuples(index=False):
        game_id = str(getattr(row, "game_id", ""))
        jumper_a = getattr(row, "jumper_a", None)
        jumper_b = getattr(row, "jumper_b", None)
        tip_to = getattr(row, "tip_to_player", None)
        winner_team = getattr(row, "winner_team", None)

        if not jumper_a or not jumper_b:
            continue

        a = str(jumper_a).strip()
        b = str(jumper_b).strip()
        p_a = elo.expected_win_prob(a, b)
        elo_a_pre = elo.get(a)
        elo_b_pre = elo.get(b)

        winner: str | None = None
        loser: str | None = None
        if tip_to:
            tip_norm = str(tip_to).strip().lower()
            if a.lower() in tip_norm or tip_norm in a.lower():
                winner, loser = a, b
            elif b.lower() in tip_norm or tip_norm in b.lower():
                winner, loser = b, a

        if winner and loser:
            elo.update(winner, loser)

        pre_rows.append({
            "game_id": game_id,
            "jumper_a": a,
            "jumper_b": b,
            "elo_a_pre": round(elo_a_pre, 2),
            "elo_b_pre": round(elo_b_pre, 2),
            "tip_prob_a_pre": round(p_a, 4),
            "winner_player": winner,
            "winner_team": winner_team,
        })

    ratings_df = pd.DataFrame(
        [{"player": p, "elo": round(r, 2)} for p, r in elo.ratings.items()]
    ).sort_values("elo", ascending=False)

    return pd.DataFrame.from_records(pre_rows), ratings_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcula Elo histórico de salto inicial por juego y jugador.")
    parser.add_argument("--input", default=Path("datos/opening_jump_balls.parquet"), type=Path)
    parser.add_argument("--games-out", default=Path("datos/tipoff_elo_games.parquet"), type=Path)
    parser.add_argument("--ratings-out", default=Path("datos/tipoff_elo_ratings.parquet"), type=Path)
    parser.add_argument("--k-factor", default=24.0, type=float)
    args = parser.parse_args()

    df = (
        pd.read_csv(args.input)
        if args.input.suffix.lower() == ".csv"
        else pd.read_parquet(args.input)
    )
    games_df, ratings_df = build_elo_history(df, k_factor=args.k_factor)

    args.games_out.parent.mkdir(parents=True, exist_ok=True)
    args.ratings_out.parent.mkdir(parents=True, exist_ok=True)
    games_df.to_parquet(args.games_out, index=False)
    ratings_df.to_parquet(args.ratings_out, index=False)

    print(f"Juegos procesados: {len(games_df)} | Jugadores con Elo: {len(ratings_df)}")


if __name__ == "__main__":
    main()
