from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import pandas as pd


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def build_elo_history(
    jumps_df: pd.DataFrame,
    k_factor: float = 20.0,
    initial_elo: float = 1500.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    empty_games = pd.DataFrame(
        columns=[
            "game_id",
            "game_date",
            "winner_player",
            "loser_player",
            "winner_team",
            "loser_team",
            "winner_elo_before",
            "loser_elo_before",
            "winner_expected",
            "winner_elo_after",
            "loser_elo_after",
        ]
    )
    empty_ratings = pd.DataFrame(
        columns=["player", "team", "elo", "games", "wins", "losses", "win_rate"]
    )

    if jumps_df is None or jumps_df.empty:
        return empty_games, empty_ratings

    col_game = _pick_col(jumps_df, ["game_id", "id"])
    col_date = _pick_col(jumps_df, ["game_date", "date"])
    col_win_p = _pick_col(jumps_df, ["winner_player", "tip_winner_player", "jump_winner"])
    col_los_p = _pick_col(jumps_df, ["loser_player", "tip_loser_player", "jump_loser"])
    col_win_t = _pick_col(jumps_df, ["winner_team", "tip_winner_team"])
    col_los_t = _pick_col(jumps_df, ["loser_team", "tip_loser_team"])
    col_p1 = _pick_col(jumps_df, ["jump_ball_player_1", "player_1"])
    col_p2 = _pick_col(jumps_df, ["jump_ball_player_2", "player_2"])

    work = jumps_df.copy()
    if col_date is not None:
        work = work.sort_values(col_date, kind="mergesort")

    ratings: dict[str, float] = {}
    stats: dict[str, dict[str, Any]] = {}
    game_rows: list[dict[str, Any]] = []

    for idx, row in work.iterrows():
        gid = str(row[col_game]).strip() if col_game and pd.notna(row[col_game]) else str(idx)
        gdate = str(row[col_date]).strip() if col_date and pd.notna(row[col_date]) else ""
        w_team = str(row[col_win_t]).strip() if col_win_t and pd.notna(row[col_win_t]) else ""
        l_team = str(row[col_los_t]).strip() if col_los_t and pd.notna(row[col_los_t]) else ""

        w_player = str(row[col_win_p]).strip() if col_win_p and pd.notna(row[col_win_p]) else ""
        l_player = str(row[col_los_p]).strip() if col_los_p and pd.notna(row[col_los_p]) else ""

        if (not w_player or not l_player) and col_p1 and col_p2:
            p1 = str(row[col_p1]).strip() if pd.notna(row[col_p1]) else ""
            p2 = str(row[col_p2]).strip() if pd.notna(row[col_p2]) else ""
            if p1 and p2:
                w_player = w_player or p1
                l_player = l_player or (p2 if w_player == p1 else p1)

        if not w_player:
            w_player = w_team
        if not l_player:
            l_player = l_team

        if not w_player or not l_player or w_player == l_player:
            continue

        w_before = ratings.get(w_player, initial_elo)
        l_before = ratings.get(l_player, initial_elo)
        expected_w = _expected_score(w_before, l_before)

        w_after = w_before + k_factor * (1.0 - expected_w)
        l_after = l_before + k_factor * (0.0 - (1.0 - expected_w))

        ratings[w_player] = w_after
        ratings[l_player] = l_after

        w_stat = stats.setdefault(w_player, {"team": w_team, "games": 0, "wins": 0, "losses": 0})
        l_stat = stats.setdefault(l_player, {"team": l_team, "games": 0, "wins": 0, "losses": 0})
        if w_team:
            w_stat["team"] = w_team
        if l_team:
            l_stat["team"] = l_team
        w_stat["games"] += 1
        w_stat["wins"] += 1
        l_stat["games"] += 1
        l_stat["losses"] += 1

        game_rows.append({
            "game_id": gid,
            "game_date": gdate,
            "winner_player": w_player,
            "loser_player": l_player,
            "winner_team": w_team,
            "loser_team": l_team,
            "winner_elo_before": round(w_before, 2),
            "loser_elo_before": round(l_before, 2),
            "winner_expected": round(expected_w, 4),
            "winner_elo_after": round(w_after, 2),
            "loser_elo_after": round(l_after, 2),
        })

    if not ratings:
        return empty_games, empty_ratings

    rating_rows = []
    for player, elo_val in ratings.items():
        st = stats[player]
        games = st["games"]
        wins = st["wins"]
        losses = st["losses"]
        rating_rows.append({
            "player": player,
            "team": st["team"],
            "elo": round(float(elo_val), 2),
            "games": int(games),
            "wins": int(wins),
            "losses": int(losses),
            "win_rate": round(float(wins / games), 4) if games > 0 else 0.0,
        })

    games_df = pd.DataFrame(game_rows)
    ratings_df = pd.DataFrame(rating_rows).sort_values("elo", ascending=False).reset_index(drop=True)
    return games_df, ratings_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcula ratings Elo históricos de salto inicial.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--games-out", default=Path("datos/processed/elo_games.parquet"), type=Path)
    parser.add_argument("--ratings-out", default=Path("datos/processed/tipoff_elo_ratings.parquet"), type=Path)
    parser.add_argument("--k-factor", default=20.0, type=float)
    args = parser.parse_args()

    df = (
        pd.read_csv(args.input)
        if args.input.suffix.lower() == ".csv"
        else pd.read_parquet(args.input)
    )
    games_df, ratings_df = build_elo_history(df, k_factor=args.k_factor)

    args.games_out.parent.mkdir(parents=True, exist_ok=True)
    args.ratings_out.parent.mkdir(parents=True, exist_ok=True)

    if args.games_out.suffix.lower() == ".csv":
        games_df.to_csv(args.games_out, index=False)
    else:
        games_df.to_parquet(args.games_out, index=False)

    if args.ratings_out.suffix.lower() == ".csv":
        ratings_df.to_csv(args.ratings_out, index=False)
    else:
        ratings_df.to_parquet(args.ratings_out, index=False)

    print(f"Juegos procesados: {len(games_df)} | Jugadores con Elo: {len(ratings_df)}")


if __name__ == "__main__":
    main()
