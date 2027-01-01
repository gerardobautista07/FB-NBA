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
        competitors = comp.get("competitors") or []

        home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_comp or not away_comp:
            continue

        home_team = str((home_comp.get("team") or {}).get("abbreviation") or "").strip().upper()
        away_team = str((away_comp.get("team") or {}).get("abbreviation") or "").strip().upper()

        home_center, home_starters = (
            _extract_center_from_summary(event_id, home_team) if include_summary else ("", [])
        )
        away_center, away_starters = (
            _extract_center_from_summary(event_id, away_team) if include_summary else ("", [])
        )

        status_type = ((comp.get("status") or {}).get("type") or {})
        game_status = str(status_type.get("name") or status_type.get("state") or "STATUS_SCHEDULED")

        rows.append({
            "game_id": event_id,
            "game_date": date_str,
            "start_time_utc": str(event.get("date") or ""),
            "status": game_status,
            "home_team": home_team,
            "away_team": away_team,
            "home_center": home_center,
            "away_center": away_center,
            "home_starters": "|".join(home_starters),
            "away_starters": "|".join(away_starters),
            "team_off_rating_diff": 0.0,
            "pace_avg": 99.0,
        })

    columns = [
        "game_id",
        "game_date",
        "start_time_utc",
        "status",
        "home_team",
        "away_team",
        "home_center",
        "away_center",
        "home_starters",
        "away_starters",
        "team_off_rating_diff",
        "pace_avg",
    ]
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    default_date = datetime.now(timezone.utc).strftime("%Y%m%d")
    parser = argparse.ArgumentParser(description="Descarga calendario y alineaciones de NBA desde ESPN.")
    parser.add_argument("--date", default=default_date, help="Fecha en formato YYYYMMDD (UTC).")
    parser.add_argument("--no-summary", action="store_true", help="Omite consulta a endpoint summary para ir más rápido.")
    parser.add_argument("--output", default=Path("datos/tmp/espn_slate.parquet"), type=Path)
    args = parser.parse_args()

    df = build_espn_slate(args.date, include_summary=not args.no_summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        df.to_csv(args.output, index=False)
    else:
        df.to_parquet(args.output, index=False)

    summary = {
        "date": args.date,
        "games_found": int(len(df)),
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
