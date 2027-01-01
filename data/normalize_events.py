from __future__ import annotations

from typing import Any
import pandas as pd


def normalize_cdn_pbp(payload: dict[str, Any], game_id: str) -> pd.DataFrame:
    actions = payload.get("game", {}).get("actions", [])
    rows: list[dict[str, Any]] = []

    for idx, act in enumerate(actions):
        if int(act.get("period", 0)) != 1:
            continue
        action_type = str(act.get("actionType", "")).lower()
        sub_type = str(act.get("subType", "")).lower()
        shot_result = str(act.get("shotResult", "")).lower()

        if "jumpball" in action_type or "jump ball" in action_type:
            kind = "jump_ball"
        elif action_type in {"2pt", "3pt", "made shot"} and shot_result == "made":
            kind = "made_fg"
        elif action_type == "freethrow" and shot_result == "made":
            kind = "made_ft"
        elif action_type == "turnover":
            kind = "turnover"
        else:
            kind = "other"

        rows.append({
            "game_id": game_id,
            "source": "cdn",
            "event_seq": int(act.get("actionNumber", idx)),
            "period": int(act.get("period", 1)),
            "clock": str(act.get("clock", "")),
            "event_kind": kind,
            "team_abbr": str(act.get("teamTricode") or ""),
            "player_name": str(act.get("playerNameI") or act.get("playerName") or ""),
            "detail": sub_type,
        })

    return pd.DataFrame(rows)


def normalize_espn_pbp(payload: dict[str, Any], game_id: str) -> pd.DataFrame:
    plays = payload.get("plays", [])
    rows: list[dict[str, Any]] = []

    for idx, play in enumerate(plays):
        period = int(play.get("period", {}).get("number", 0))
        if period != 1:
            continue

        text = str(play.get("text", "")).lower()
        play_type = str(play.get("type", {}).get("text", "")).lower()
        scoring = bool(play.get("scoringPlay", False))

        if "jump ball" in play_type or "jump ball" in text:
            kind = "jump_ball"
        elif scoring and "free throw" in text:
            kind = "made_ft"
        elif scoring:
            kind = "made_fg"
        elif "turnover" in play_type or "turnover" in text:
            kind = "turnover"
        else:
            kind = "other"

        team = play.get("team", {}) or {}
        rows.append({
            "game_id": game_id,
            "source": "espn",
            "event_seq": int(play.get("sequenceNumber", idx)),
            "period": period,
            "clock": str(play.get("clock", {}).get("displayValue", "")),
            "event_kind": kind,
            "team_abbr": str(team.get("abbreviation") or ""),
            "player_name": "",
            "detail": play_type,
        })

    return pd.DataFrame(rows)
