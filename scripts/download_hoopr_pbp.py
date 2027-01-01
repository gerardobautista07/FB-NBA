from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests


HOOPR_PBP_RELEASE_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "espn_nba_pbp/play_by_play_{season}.parquet"
)

TEAM_ALIAS_MAP = {
    "SA": "SAS",
    "NO": "NOP",
    "NY": "NYK",
    "GS": "GSW",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
    "BKN": "BKN",
    "BRK": "BKN",
    "CHO": "CHA",
}

OUTPUT_COLUMNS = [
    "game_id",
    "season",
    "game_date",
    "team_home",
    "team_away",
    "opponent_team",
    "is_home",
    "home_starters",
    "away_starters",
    "jump_ball_player_1",
    "jump_ball_player_2",
    "tip_winner_team",
    "first_poss_team",
    "first_shooter_name",
    "first_shooter_team",
    "first_scorer_name",
    "first_scorer_team",
    "tip_winner_scored_first",
    "seconds_to_first_basket",
    "missed_shots_before_first_basket",
    "turnovers_before_first_shot",
    "first_basket_shot_type",
    "shot_x",
    "shot_y",
    "is_free_throw_first_basket",
]


def normalize_team(abbrev: Any) -> str:
    if abbrev is None or (isinstance(abbrev, float) and np.isnan(abbrev)):
        return ""
    raw = str(abbrev).strip().upper()
    return TEAM_ALIAS_MAP.get(raw, raw)


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _parse_clock_to_seconds_elapsed(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, float)):
        return float(np.clip(720.0 - float(val), 0.0, 720.0))
    txt = str(val).strip()
    m = re.match(r"^(\d+):(\d+(?:\.\d+)?)$", txt)
    if not m:
        return None
    mins = float(m.group(1))
    secs = float(m.group(2))
    return float(np.clip(720.0 - (mins * 60.0 + secs), 0.0, 720.0))


def _extract_jump_players(text: str) -> tuple[str | None, str | None]:
    m = re.search(
        r"Jump ball\s+([A-Z]\.\s*[A-Za-z'\-]+|[A-Za-z'\-]+\s+[A-Za-z'\-]+)\s+vs\.?\s+([A-Z]\.\s*[A-Za-z'\-]+|[A-Za-z'\-]+\s+[A-Za-z'\-]+)",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()


def _extract_player_from_text(text: str) -> str:
    m = re.match(
        r"^([A-Z]\.\s*[A-Za-z'\-]+|[A-Za-z'\-]+(?:\s+[A-Za-z'\-]+){1,2})\s+(?:makes|misses|bad pass|lost ball|turnover|foul)",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return m.group(1).strip() if m else ""


def _classify_shot_type(text: str, is_scoring: bool) -> str:
    low = text.lower()
    if "free throw" in low:
        return "free_throw"
    if "3-pt" in low or "three point" in low or "3pt" in low:
        return "3pt"
    if "dunk" in low:
        return "dunk"
    if "layup" in low:
        return "layup"
    if "hook" in low:
        return "hook"
    if "jump shot" in low or "jumper" in low:
        return "jump_shot"
    return "field_goal" if is_scoring else "unknown"


def download_season_parquet(season: int, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_file = raw_dir / f"play_by_play_{season}.parquet"
    if out_file.exists() and out_file.stat().st_size > 0:
        return out_file

    url = HOOPR_PBP_RELEASE_URL.format(season=season)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(out_file, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    return out_file


def extract_first_basket_features(pbp: pd.DataFrame, season: int) -> pd.DataFrame:
    col_game = _pick_col(pbp, ["game_id", "id"])
    if col_game is None:
        raise ValueError("El parquet de hoopR no contiene game_id.")

    col_period = _pick_col(pbp, ["period_number", "period", "qtr"])
    col_seq = _pick_col(pbp, ["sequence_number", "id", "play_id"])
    col_text = _pick_col(pbp, ["text", "description"])
    col_team = _pick_col(pbp, ["team_abbreviation", "team_abbrev", "team_tricode"])
    col_athlete = _pick_col(pbp, ["athlete_name_1", "athlete_name", "player_name"])
    col_scoring = _pick_col(pbp, ["scoring_play", "is_scoring"])
    col_clock = _pick_col(pbp, ["clock_display_value", "clock"])
    col_home = _pick_col(pbp, ["home_team_abbrev", "home_abbreviation", "home_team"])
    col_away = _pick_col(pbp, ["away_team_abbrev", "away_abbreviation", "away_team"])
    col_date = _pick_col(pbp, ["game_date", "date"])
    col_coord_x = _pick_col(pbp, ["coordinate_x", "coordinate_x_raw", "x"])
    col_coord_y = _pick_col(pbp, ["coordinate_y", "coordinate_y_raw", "y"])
    col_season_type = _pick_col(pbp, ["season_type"])

    work = pbp.copy()
    if col_season_type is not None:
        # 2 = Regular Season, 3 = Playoffs (excluye pretemporada/All-Star si aplica)
        st = pd.to_numeric(work[col_season_type], errors="coerce")
        if st.notna().any():
            work = work[st.isin([2, 3])].copy()

    if col_period is not None:
        work = work[pd.to_numeric(work[col_period], errors="coerce") == 1].copy()

    work["_game_id"] = work[col_game].astype(str)
    if col_seq is not None:
        work["_seq"] = pd.to_numeric(work[col_seq], errors="coerce").fillna(0)
        work = work.sort_values(["_game_id", "_seq"])

    records: list[dict[str, Any]] = []
    for gid, grp in work.groupby("_game_id", sort=False):
        texts = grp[col_text].fillna("").astype(str).tolist() if col_text else [""] * len(grp)
        teams = [normalize_team(v) for v in grp[col_team].tolist()] if col_team else [""] * len(grp)
        athletes = grp[col_athlete].fillna("").astype(str).str.strip().tolist() if col_athlete else [""] * len(grp)
        scoring = grp[col_scoring].fillna(False).astype(bool).tolist() if col_scoring else [False] * len(grp)
        clocks = grp[col_clock].tolist() if col_clock else [None] * len(grp)
        xs = pd.to_numeric(grp[col_coord_x], errors="coerce").tolist() if col_coord_x else [np.nan] * len(grp)
        ys = pd.to_numeric(grp[col_coord_y], errors="coerce").tolist() if col_coord_y else [np.nan] * len(grp)

        home_team = (
            normalize_team(grp[col_home].dropna().iloc[0])
            if col_home and grp[col_home].notna().any()
            else ""
        )
        away_team = (
            normalize_team(grp[col_away].dropna().iloc[0])
            if col_away and grp[col_away].notna().any()
            else ""
        )
        game_date = str(grp[col_date].dropna().iloc[0]).strip() if col_date and grp[col_date].notna().any() else ""

        # Primeros jugadores activos por equipo en el Q1 como proxy de quinteto titular cuando el PBP no trae columna starters
        home_seen_players: list[str] = []
        away_seen_players: list[str] = []

        jump_p1 = jump_p2 = None
        tip_winner_team = ""
        first_poss_team = ""
        first_shooter_name = ""
        first_shooter_team = ""
        first_scorer_name = ""
        first_scorer_team = ""
        seconds_to_fb = np.nan
        missed_before_fb = 0
        turnovers_before_fs = 0
        shot_type = "unknown"
        shot_x = np.nan
        shot_y = np.nan
        is_ft_fb = False

        seen_first_shot = False
        found_first_basket = False

        for idx, txt in enumerate(texts):
            low = txt.lower()
            tm = teams[idx]
            ath = athletes[idx] or _extract_player_from_text(txt)
            is_sc = scoring[idx]

            if ath and tm:
                if tm == home_team and ath not in home_seen_players and len(home_seen_players) < 5:
                    home_seen_players.append(ath)
                elif tm == away_team and ath not in away_seen_players and len(away_seen_players) < 5:
                    away_seen_players.append(ath)

            if not tip_winner_team and ("jump ball" in low or "tip" in low):
                p1, p2 = _extract_jump_players(txt)
                jump_p1 = jump_p1 or p1
                jump_p2 = jump_p2 or p2
                if tm:
                    tip_winner_team = tm

            if not first_poss_team and tm and ("jump ball" not in low):
                first_poss_team = tm

            is_turnover = "turnover" in low or "bad pass" in low or "lost ball" in low
            is_shot_attempt = is_sc or any(
                k in low for k in ("misses", "makes", "shot", "layup", "dunk", "free throw")
            )

            if not found_first_basket and is_turnover and not seen_first_shot:
                turnovers_before_fs += 1

            if not found_first_basket and is_shot_attempt:
                if not seen_first_shot:
                    seen_first_shot = True
                    first_shooter_name = ath
                    first_shooter_team = tm

                if is_sc:
                    found_first_basket = True
                    first_scorer_name = ath
                    first_scorer_team = tm
                    elapsed = _parse_clock_to_seconds_elapsed(clocks[idx])
                    seconds_to_fb = elapsed if elapsed is not None else np.nan
                    shot_type = _classify_shot_type(txt, True)
                    is_ft_fb = shot_type == "free_throw"
                    shot_x = xs[idx]
                    shot_y = ys[idx]
                else:
                    missed_before_fb += 1

            if found_first_basket and len(home_seen_players) >= 5 and len(away_seen_players) >= 5:
                break

        if not home_team or not away_team:
            distinct_teams = [t for t in dict.fromkeys(teams) if t]
            if len(distinct_teams) >= 2:
                home_team = home_team or distinct_teams[0]
                away_team = away_team or distinct_teams[1]

        is_home_scorer = (first_scorer_team == home_team) if (first_scorer_team and home_team) else False
        opponent_team = away_team if is_home_scorer else home_team
        tip_winner_scored = bool(tip_winner_team and first_scorer_team and tip_winner_team == first_scorer_team)

        records.append({
            "game_id": gid,
            "season": int(season),
            "game_date": game_date,
            "team_home": home_team,
            "team_away": away_team,
            "opponent_team": opponent_team,
            "is_home": is_home_scorer,
            "home_starters": "|".join(home_seen_players),
            "away_starters": "|".join(away_seen_players),
            "jump_ball_player_1": jump_p1 or "",
            "jump_ball_player_2": jump_p2 or "",
            "tip_winner_team": tip_winner_team,
            "first_poss_team": first_poss_team,
            "first_shooter_name": first_shooter_name,
            "first_shooter_team": first_shooter_team,
            "first_scorer_name": first_scorer_name,
            "first_scorer_team": first_scorer_team,
            "tip_winner_scored_first": tip_winner_scored,
            "seconds_to_first_basket": seconds_to_fb,
            "missed_shots_before_first_basket": missed_before_fb,
            "turnovers_before_first_shot": turnovers_before_fs,
            "first_basket_shot_type": shot_type,
            "shot_x": shot_x,
            "shot_y": shot_y,
            "is_free_throw_first_basket": is_ft_fb,
        })

    return pd.DataFrame(records, columns=OUTPUT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga masiva de PBP desde hoopR/SportsDataverse.")
    parser.add_argument("--seasons", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--raw-dir", type=Path, default=Path("datos/raw/hoopr"))
    parser.add_argument("--output", type=Path, default=Path("datos/first_basket_history.parquet"))
    parser.add_argument("--audit-out", type=Path, default=Path("datos/hoopr_coverage_audit.json"))
    args = parser.parse_args()

    all_seasons: list[pd.DataFrame] = []
    for season in args.seasons:
        pq_path = download_season_parquet(season, args.raw_dir)
        pbp_df = pd.read_parquet(pq_path)
        season_df = extract_first_basket_features(pbp_df, season)
        all_seasons.append(season_df)

    history = pd.concat(all_seasons, ignore_index=True) if all_seasons else pd.DataFrame(columns=OUTPUT_COLUMNS)
    history = history.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(args.output, index=False)

    total = max(len(history), 1)
    coverage = {
        col: round(
            float(
                (
                    history[col].notna()
                    if history[col].dtype != object
                    else (history[col].notna() & (history[col].astype(str).str.strip() != ""))
                ).sum()
                / total
            ),
            4,
        )
        for col in OUTPUT_COLUMNS
    }
    report = {
        "seasons": args.seasons,
        "total_games": int(len(history)),
        "coverage_ratio": coverage,
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
