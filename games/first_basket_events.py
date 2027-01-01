from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import pandas as pd


@dataclass(frozen=True)
class FirstBasketEvent:
    game_id: str
    tip_winner_team: str | None
    first_scorer_name: str | None
    first_scorer_team: str | None
    is_free_throw: bool
    turnover_before_first_shot: bool


def extract_first_basket(
    events: pd.DataFrame,
    game_id: str,
    include_free_throws: bool = True,
) -> FirstBasketEvent:
    ordered = events.sort_values("event_seq").reset_index(drop=True)

    tip_rows = ordered[ordered["event_kind"] == "jump_ball"]
    tip_winner = (
        str(tip_rows.iloc[0]["team_abbr"])
        if not tip_rows.empty and pd.notna(tip_rows.iloc[0].get("team_abbr"))
        else None
    )

    turnover_seen = False
    for _, row in ordered.iterrows():
        kind = row.get("event_kind")
        if kind == "turnover":
            turnover_seen = True
            continue
        if kind == "made_fg" or (include_free_throws and kind == "made_ft"):
            return FirstBasketEvent(
                game_id=game_id,
                tip_winner_team=tip_winner,
                first_scorer_name=row.get("player_name") or None,
                first_scorer_team=row.get("team_abbr") or None,
                is_free_throw=(kind == "made_ft"),
                turnover_before_first_shot=turnover_seen,
            )

    return FirstBasketEvent(
        game_id=game_id,
        tip_winner_team=tip_winner,
        first_scorer_name=None,
        first_scorer_team=None,
        is_free_throw=False,
        turnover_before_first_shot=turnover_seen,
    )


def build_first_basket_table(
    games: Iterable[tuple[str, pd.DataFrame]],
    include_free_throws: bool = True,
) -> pd.DataFrame:
    rows = [
        extract_first_basket(df, gid, include_free_throws=include_free_throws).__dict__
        for gid, df in games
    ]
    return pd.DataFrame.from_records(rows)
