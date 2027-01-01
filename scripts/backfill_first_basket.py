from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from data.hoopr_source import filter_q1_events, load_hoopr_pbp
from games.first_basket_events import extract_first_basket


def _map_hoopr_to_events(df_q1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    grouped: dict[str, pd.DataFrame] = {}
    game_col = next((c for c in ("game_id", "id") if c in df_q1.columns), None)
    if game_col is None:
        return grouped

    for game_id, sub in df_q1.groupby(game_col):
        rows = []
        for idx, r in enumerate(sub.itertuples(index=False)):
            text = str(getattr(r, "text", "") or getattr(r, "play_text", "") or "").lower()
            scoring = bool(getattr(r, "scoring_play", False))
            if "jump ball" in text:
                kind = "jump_ball"
            elif scoring and "free throw" in text:
                kind = "made_ft"
            elif scoring:
                kind = "made_fg"
            elif "turnover" in text:
                kind = "turnover"
            else:
                kind = "other"

            rows.append({
                "event_seq": int(getattr(r, "sequence_number", idx)),
                "event_kind": kind,
                "team_abbr": str(getattr(r, "team_abbreviation", "") or ""),
                "player_name": str(getattr(r, "athlete_name", "") or ""),
            })
        grouped[str(game_id)] = pd.DataFrame(rows)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill histórico de First Basket desde hoopR.")
    parser.add_argument("--input", required=True, type=Path, help="Ruta a Parquet/CSV de hoopR")
    parser.add_argument("--output", default=Path("datos/first_basket_history.parquet"), type=Path)
    args = parser.parse_args()

    raw_df = load_hoopr_pbp(args.input)
    q1_df = filter_q1_events(raw_df)
    games = _map_hoopr_to_events(q1_df)

    records = [extract_first_basket(ev, gid).__dict__ for gid, ev in games.items()]
    out_df = pd.DataFrame.from_records(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        out_df.to_csv(args.output, index=False)
    else:
        out_df.to_parquet(args.output, index=False)

    print(f"Guardados {len(out_df)} juegos en {args.output}")


if __name__ == "__main__":
    main()
