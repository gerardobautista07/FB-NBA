from __future__ import annotations

import argparse
import re
from pathlib import Path
import pandas as pd

from data.hoopr_source import filter_q1_events, load_hoopr_pbp

_JUMP_PATTERN = re.compile(
    r"jump ball\s+([A-Za-zÀ-ÿ'.\- ]+?)\s+vs\.?\s+([A-Za-zÀ-ÿ'.\- ]+?)(?:\s*:\s*tip to\s+([A-Za-zÀ-ÿ'.\- ]+))?",
    re.IGNORECASE,
)


def parse_jump_ball_text(text: str) -> tuple[str | None, str | None, str | None]:
    match = _JUMP_PATTERN.search(text or "")
    if not match:
        return None, None, None
    jumper_a = match.group(1).strip()
    jumper_b = match.group(2).strip()
    tip_to = match.group(3).strip() if match.group(3) else None
    return jumper_a, jumper_b, tip_to


def extract_opening_jump_balls(df_q1: pd.DataFrame) -> pd.DataFrame:
    game_col = next((c for c in ("game_id", "id") if c in df_q1.columns), None)
    if game_col is None:
        return pd.DataFrame()

    records: list[dict[str, object]] = []
    for game_id, sub in df_q1.groupby(game_col):
        ordered = sub.sort_values("sequence_number") if "sequence_number" in sub.columns else sub
        for row in ordered.itertuples(index=False):
            text = str(getattr(row, "text", "") or getattr(row, "play_text", "") or "")
            if "jump ball" not in text.lower():
                continue
            jumper_a, jumper_b, tip_to = parse_jump_ball_text(text)
            winner_team = str(getattr(row, "team_abbreviation", "") or "") or None
            records.append({
                "game_id": str(game_id),
                "jumper_a": jumper_a,
                "jumper_b": jumper_b,
                "tip_to_player": tip_to,
                "winner_team": winner_team,
                "raw_text": text,
            })
            break

    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrae saltos iniciales y contendientes desde hoopR.")
    parser.add_argument("--input", required=True, type=Path, help="Ruta a Parquet/CSV de hoopR")
    parser.add_argument("--output", default=Path("datos/opening_jump_balls.parquet"), type=Path)
    args = parser.parse_args()

    df_q1 = filter_q1_events(load_hoopr_pbp(args.input))
    jump_df = extract_opening_jump_balls(df_q1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        jump_df.to_csv(args.output, index=False)
    else:
        jump_df.to_parquet(args.output, index=False)

    print(f"Saltos extraídos: {len(jump_df)} en {args.output}")


if __name__ == "__main__":
    main()
