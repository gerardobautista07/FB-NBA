from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
import requests


ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"


def _fetch_json(url: str, params: dict[str, Any] | None = None, timeout: int = 20) -> dict[str, Any]:
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _extract_center_from_summary(event_id: str, team_abbrev: str) -> tuple[str, list[str]]:
    """Intenta extraer el centro titular/probable y el roster inicial desde el summary de ESPN."""
    if not event_id:
        return "", []
    try:
        summary = _fetch_json(ESPN_SUMMARY_URL, params={"event": event_id}, timeout=15)
    except Exception:
        return "", []

    rosters = summary.get("rosters") or []
    for roster in rosters:
        team_info = roster.get("team") or {}
        abbrev = str(team_info.get("abbreviation") or "").strip().upper()
        if abbrev != team_abbrev.upper():
            continue

        athletes = roster.get("roster") or []
        starters: list[str] = []
        center_name = ""

        for entry in athletes:
            athlete = entry.get("athlete") or {}
            name = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            pos = str((athlete.get("position") or {}).get("abbreviation") or "").strip().upper()
            is_starter = bool(entry.get("starter"))
            if is_starter and name:
                starters.append(name)
            if pos in ("C", "FC", "CF") and (is_starter or not center_name) and name:
                center_name = name

        if not center_name and starters:
            center_name = starters[0]
        return center_name, starters[:5]

    return "", []


def build_espn_slate(date_str: str, include_summary: bool = True) -> pd.DataFrame:
    payload = _fetch_json(ESPN_SCOREBOARD_URL, params={"dates": date_str})
    events = payload.get("events") or []

    rows: list[dict[str, Any]] = []
    for event in events:
        event_id = str(event.get("id") or "").strip()
        competitions = event.get("competitions") or []
        if not competitions:
            continue
        comp = competitions[0]
        competitors = comp.
