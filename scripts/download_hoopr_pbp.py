from __future__ import annotations

import argparse
import json
import re
import unicodedata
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
    "SAN ANTONIO": "SAS",
    "SPURS": "SAS",
    "NO": "NOP",
    "NEW ORLEANS": "NOP",
    "PELICANS": "NOP",
    "NY": "NYK",
    "NEW YORK": "NYK",
    "KNICKS": "NYK",
    "GS": "GSW",
    "GOLDEN STATE": "GSW",
    "WARRIORS": "GSW",
    "UTAH": "UTA",
    "JAZZ": "UTA",
    "WSH": "WAS",
    "WASHINGTON": "WAS",
    "WIZARDS": "WAS",
    "PHO": "PHX",
    "PHOENIX": "PHX",
    "SUNS": "PHX",
    "BKN": "BKN",
    "BRK": "BKN",
    "BROOKLYN": "BKN",
    "NETS": "BKN",
    "CHO": "CHA",
    "CHARLOTTE": "CHA",
    "HORNETS": "CHA",
    "ATLANTA": "ATL",
    "HAWKS": "ATL",
    "BOSTON": "BOS",
    "CELTICS": "BOS",
    "CHICAGO": "CHI",
    "BULLS": "CHI",
    "CLEVELAND": "CLE",
    "CAVALIERS": "CLE",
    "DALLAS": "DAL",
    "MAVERICKS": "DAL",
    "DENVER": "DEN",
    "NUGGETS": "DEN",
    "DETROIT": "DET",
    "PISTONS": "DET",
    "HOUSTON": "HOU",
    "ROCKETS": "HOU",
    "INDIANA": "IND",
    "PACERS": "IND",
    "LA CLIPPERS": "LAC",
    "CLIPPERS": "LAC",
    "LOS ANGELES CLIPPERS": "LAC",
    "LA LAKERS": "LAL",
    "LAKERS": "LAL",
    "LOS ANGELES LAKERS": "LAL",
    "MEMPHIS": "MEM",
    "GRIZZLIES": "MEM",
    "MIAMI": "MIA",
    "HEAT": "MIA",
    "MILWAUKEE": "MIL",
    "BUCKS": "MIL",
    "MINNESOTA": "MIN",
    "TIMBERWOLVES": "MIN",
    "OKLAHOMA CITY": "OKC",
    "THUNDER": "OKC",
    "ORLANDO": "ORL",
    "MAGIC": "ORL",
    "PHILADELPHIA": "PHI",
    "76ERS": "PHI",
    "PORTLAND": "POR",
    "TRAIL BLAZERS": "POR",
    "SACRAMENTO": "SAC",
    "KINGS": "SAC",
    "TORONTO": "TOR",
    "RAPTORS": "TOR",
}

ESPN_TEAM_ID_MAP = {
    "1": "ATL",
    "2": "BOS",
    "3": "NOP",
    "4": "CHI",
    "5": "CLE",
    "6": "DAL",
    "7": "DEN",
    "8": "DET",
    "9": "GSW",
    "10": "HOU",
    "11": "IND",
    "12": "LAC",
    "13": "LAL",
    "14": "MIA",
    "15": "MIL",
    "16": "MIN",
    "17": "BKN",
    "18": "NYK",
    "19": "ORL",
    "20": "PHI",
    "21": "PHX",
    "22": "POR",
    "23": "SAC",
    "24": "SAS",
    "25": "OKC",
    "26": "UTA",
    "27": "WAS",
    "28": "TOR",
    "29": "MEM",
    "30": "CHA",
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
    "tip_winner_player",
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


def _clean_id_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.upper() in ("NAN", "NONE", "NULL") else s


def normalize_team(abbrev: Any) -> str:
    raw = _clean_str(abbrev).upper()
    if not raw:
        return ""
    cleaned_num = _clean_id_str(raw)
    if cleaned_num in ESPN_TEAM_ID_MAP:
        return ESPN_TEAM_ID_MAP[cleaned_num]
    return TEAM_ALIAS_MAP.get(raw, raw)


def _strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _norm_player_key(name: str) -> str:
    cleaned = _strip_accents(name.lower())
    cleaned = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", cleaned)
    return re.sub(r"[^a-z0-9]", "", cleaned)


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


def _extract_jump_details(text: str) -> tuple[str, str, str]:
    p1 = ""
    p2 = ""
    poss_player = ""

    m_vs = re.search(
        r"(?:Jump\s*ball:?\s+)?(.+?)\s+vs\.?\s+(.+?)(?:\s*\(|$|:)",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if m_vs:
        p1 = m_vs.group(1).strip()
        p2 = m_vs.group(2).strip()

    m_poss = re.search(
        r"\(([^()]+?)\s+(?:gains possession|tips to[^)]*)\)",
        text,
        flags=re.IGNORECASE,
    )
    if m_poss:
        poss_player = m_poss.group(1).strip()

    return p1, p2, poss_player


def _extract_player_from_text(text: str) -> str:
    m = re.match(
        r"^([A-Z]\.\s*[A-Za-z'\-]+|[A-Za-z'\-]+(?:\s+[A-Za-z'\-]+){1,3})\s+(?:makes|misses|bad pass|lost ball|turnover|foul|blocks|steals|rebound)",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return m.group(1).strip() if m else ""


def _classify_shot_type(text: str, is_scoring: bool, is_ft_flag: bool = False) -> str:
    if is_ft_flag:
        return "free_throw"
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


def _lookup_team(player_to_team: dict[str, str], name: str) -> str:
    if not name:
        return ""
    as_team = normalize_team(name)
    if len(as_team) == 3 and as_team in ESPN_TEAM_ID_MAP.values():
        return as_team

    key = _norm_player_key(name)
    if key in player_to_team:
        return player_to_team[key]
    parts = _strip_accents(name.lower()).split()
    if len(parts) >= 2:
        last = re.sub(r"[^a-z0-9]", "", parts[-1])
        first_init = re.sub(r"[^a-z0-9]", "", parts[0][:1])
        matches = {
            tm
            for k, tm in player_to_team.items()
            if k.endswith(last) and (not first_init or k.startswith(first_init))
        }
        if len(matches) == 1:
            return next(iter(matches))
    return ""


def extract_first_basket_features(
    pbp: pd.DataFrame,
    season: int,
    log_schema: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if log_schema:
        print(f"Columnas hoopR ({season}): {list(pbp.columns)}")

    col_game = _pick_col(pbp, ["game_id", "id"])
    if col_game is None:
        raise ValueError("El parquet de hoopR no contiene game_id.")

    col_period = _pick_col(pbp, ["period_number", "period", "qtr"])
    col_seq = _pick_col(pbp, ["sequence_number", "order_index", "id", "play_id"])
    col_text = _pick_col(pbp, ["text", "description"])
    col_type = _pick_col(pbp, ["type_text", "play_type", "event_type"])
    col_team = _pick_col(
        pbp,
        ["team_abbreviation", "team_abbrev", "team_tricode", "team_id", "offense_team_id"],
    )
    col_team_id = _pick_col(pbp, ["team_id"])
    col_offense_team_id = _pick_col(pbp, ["offense_team_id"])
    col_athlete_1 = _pick_col(pbp, ["athlete_name_1", "athlete_name", "player_name"])
    col_shooter_name = _pick_col(pbp, ["shooter_player_name"])
    col_scoring = _pick_col(pbp, ["scoring_play", "is_scoring"])
    col_is_ft = _pick_col(pbp, ["is_free_throw"])
    col_is_jump = _pick_col(pbp, ["is_jump_ball"])
    col_jb_winner = _pick_col(pbp, ["jump_ball_winner_player_name"])
    col_jb_loser = _pick_col(pbp, ["jump_ball_loser_player_name"])
    col_jb_recoverer = _pick_col(pbp, ["jump_ball_recoverer_player_name"])
    col_clock = _pick_col(pbp, ["clock_display_value", "clock"])
    col_home = _pick_col(
        pbp,
        ["home_team_abbrev", "home_abbreviation", "home_team", "home_team_name", "home_team_id"],
    )
    col_away = _pick_col(
        pbp,
        ["away_team_abbrev", "away_abbreviation", "away_team", "away_team_name", "away_team_id"],
    )
    col_home_id = _pick_col(pbp, ["home_team_id"])
    col_away_id = _pick_col(pbp, ["away_team_id"])
    col_date = _pick_col(pbp, ["game_date", "date"])
    col_coord_x = _pick_col(pbp, ["coordinate_x", "coordinate_x_raw", "x"])
    col_coord_y = _pick_col(pbp, ["coordinate_y", "coordinate_y_raw", "y"])
    col_season_type = _pick_col(pbp, ["season_type"])

    work = pbp.copy()
    if col_season_type is not None:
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
    jump_records: list[dict[str, Any]] = []

    for gid, grp in work.groupby("_game_id", sort=False):
        n = len(grp)
        texts = grp[col_text].fillna("").astype(str).tolist() if col_text else [""] * n
        types = grp[col_type].fillna("").astype(str).tolist() if col_type else [""] * n
        ath1 = [_clean_str(v) for v in grp[col_athlete_1].tolist()] if col_athlete_1 else [""] * n
        shooters = [_clean_str(v) for v in grp[col_shooter_name].tolist()] if col_shooter_name else [""] * n
        scoring = grp[col_scoring].fillna(False).astype(bool).tolist() if col_scoring else [False] * n
        is_ft_flags = grp[col_is_ft].fillna(False).astype(bool).tolist() if col_is_ft else [False] * n
        is_jump_flags = grp[col_is_jump].fillna(False).astype(bool).tolist() if col_is_jump else [False] * n
        jb_winners = [_clean_str(v) for v in grp[col_jb_winner].tolist()] if col_jb_winner else [""] * n
        jb_losers = [_clean_str(v) for v in grp[col_jb_loser].tolist()] if col_jb_loser else [""] * n
        jb_recoverers = [_clean_str(v) for v in grp[col_jb_recoverer].tolist()] if col_jb_recoverer else [""] * n
        clocks = grp[col_clock].tolist() if col_clock else [None] * n
        xs = pd.to_numeric(grp[col_coord_x], errors="coerce").tolist() if col_coord_x else [np.nan] * n
        ys = pd.to_numeric(grp[col_coord_y], errors="coerce").tolist() if col_coord_y else [np.nan] * n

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
        game_date = _clean_str(grp[col_date].dropna().iloc[0]) if col_date and grp[col_date].notna().any() else ""

        id_to_team = dict(ESPN_TEAM_ID_MAP)
        if col_home_id and grp[col_home_id].notna().any() and home_team:
            id_to_team[_clean_id_str(grp[col_home_id].dropna().iloc[0])] = home_team
        if col_away_id and grp[col_away_id].notna().any() and away_team:
            id_to_team[_clean_id_str(grp[col_away_id].dropna().iloc[0])] = away_team

        raw_teams = grp[col_team].tolist() if col_team else [""] * n
        raw_team_ids = grp[col_team_id].tolist() if col_team_id else [""] * n
        raw_off_ids = grp[col_offense_team_id].tolist() if col_offense_team_id else [""] * n
        teams: list[str] = []
        for idx_t in range(n):
            tid_clean = _clean_id_str(raw_team_ids[idx_t]) if col_team_id else ""
            if tid_clean and tid_clean in id_to_team:
                teams.append(id_to_team[tid_clean])
            else:
                val_t = _clean_id_str(raw_teams[idx_t])
                teams.append(id_to_team.get(val_t, normalize_team(val_t)))

        player_to_team: dict[str, str] = {}
        home_seen_players: list[str] = []
        away_seen_players: list[str] = []

        for idx, txt in enumerate(texts):
            tm = teams[idx]
            a1 = ath1[idx] or shooters[idx] or _extract_player_from_text(txt)
            if not is_jump_flags[idx] and a1 and tm:
                player_to_team[_norm_player_key(a1)] = tm
                if tm == home_team and a1 not in home_seen_players and len(home_seen_players) < 5:
                    home_seen_players.append(a1)
                elif tm == away_team and a1 not in away_seen_players and len(away_seen_players) < 5:
                    away_seen_players.append(a1)

        if not home_team or not away_team:
            distinct_teams = [t for t in dict.fromkeys(teams) if t]
            if len(distinct_teams) >= 2:
                home_team = home_team or distinct_teams[0]
                away_team = away_team or distinct_teams[1]

        jump_p1 = ""
        jump_p2 = ""
        poss_player = ""
        tip_winner_team = ""
        tip_winner_player = ""
        loser_player = ""
        loser_team = ""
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

        seen_jump_event = False
        seen_first_shot = False
        found_first_basket = False

        for idx, txt in enumerate(texts):
            low = txt.lower()
            t_low = types[idx].lower()
            tm = teams[idx]
            a1 = ath1[idx] or shooters[idx] or _extract_player_from_text(txt)
            is_sc = scoring[idx]

            is_jump_row = bool(
                is_jump_flags[idx]
                or "jump ball" in t_low
                or "jumpball" in t_low
                or "opening tip" in t_low
                or "jump ball" in low
                or ("vs." in low and idx <= 5)
            )

            if is_jump_row and not seen_jump_event:
                seen_jump_event = True
                p1_txt, p2_txt, poss_txt = _extract_jump_details(txt)
                jump_p1 = jb_winners[idx] or p1_txt or a1
                jump_p2 = jb_losers[idx] or p2_txt
                poss_player = jb_recoverers[idx] or poss_txt
                if tm:
                    tip_winner_team = tm

            if seen_jump_event and not is_jump_row and not first_poss_team:
                off_tm = normalize_team(raw_off_ids[idx]) if col_offense_team_id else ""
                first_poss_team = off_tm or tm

            is_turnover = "turnover" in low or "bad pass" in low or "lost ball" in low
            is_shot_attempt = is_sc or any(
                k in low for k in ("misses", "makes", "shot", "layup", "dunk", "free throw")
            )

            if not found_first_basket and is_turnover and not seen_first_shot:
                turnovers_before_fs += 1

            if not found_first_basket and is_shot_attempt:
                off_tm = normalize_team(raw_off_ids[idx]) if col_offense_team_id else ""
                resolved_team = tm or off_tm or _lookup_team(player_to_team, a1)
                shooter_label = shooters[idx] or a1
                if not seen_first_shot:
                    seen_first_shot = True
                    first_shooter_name = shooter_label
                    first_shooter_team = resolved_team

                if is_sc:
                    found_first_basket = True
                    first_scorer_name = shooter_label
                    first_scorer_team = resolved_team
                    elapsed = _parse_clock_to_seconds_elapsed(clocks[idx])
                    seconds_to_fb = elapsed if elapsed is not None else np.nan
                    shot_type = _classify_shot_type(txt, True, is_ft_flags[idx])
                    is_ft_fb = shot_type == "free_throw"
                    shot_x = xs[idx]
                    shot_y = ys[idx]
                    break
                else:
                    missed_before_fb += 1

        if poss_player:
            mapped_team = _lookup_team(player_to_team, poss_player)
            if mapped_team:
                tip_winner_team = mapped_team

        if not tip_winner_team and first_poss_team:
            tip_winner_team = first_poss_team

        if not first_poss_team and tip_winner_team:
            first_poss_team = tip_winner_team

        p1_team = _lookup_team(player_to_team, jump_p1) if jump_p1 else ""
        p2_team = _lookup_team(player_to_team, jump_p2) if jump_p2 else ""

        if tip_winner_team and p1_team == tip_winner_team and p2_team != tip_winner_team:
            tip_winner_player = jump_p1
            loser_player = jump_p2
            loser_team = p2_team or (away_team if tip_winner_team == home_team else home_team)
        elif tip_winner_team and p2_team == tip_winner_team and p1_team != tip_winner_team:
            tip_winner_player = jump_p2
            loser_player = jump_p1
            loser_team = p1_team or (away_team if tip_winner_team == home_team else home_team)
        else:
            tip_winner_player = jump_p1 or poss_player
            loser_player = jump_p2
            loser_team = away_team if tip_winner_team == home_team else home_team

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
            "jump_ball_player_1": jump_p1,
            "jump_ball_player_2": jump_p2,
            "tip_winner_player": tip_winner_player,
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

        if tip_winner_player and loser_player and tip_winner_player != loser_player:
            jump_records.append({
                "game_id": gid,
                "game_date": game_date,
                "winner_player": tip_winner_player,
                "loser_player": loser_player,
                "winner_team": tip_winner_team,
                "loser_team": loser_team,
            })

    return pd.DataFrame(records, columns=OUTPUT_COLUMNS), pd.DataFrame(jump_records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga masiva de PBP desde hoopR/SportsDataverse.")
    parser.add_argument("--seasons", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    parser.add_argument("--raw-dir", type=Path, default=Path("datos/raw/hoopr"))
    parser.add_argument("--output", type=Path, default=Path("datos/first_basket_history.parquet"))
    parser.add_argument("--jumps-out", type=Path, default=Path("datos/processed/jumps.parquet"))
    parser.add_argument("--audit-out", type=Path, default=Path("datos/hoopr_coverage_audit.json"))
    args = parser.parse_args()

    all_seasons: list[pd.DataFrame] = []
    all_jumps: list[pd.DataFrame] = []
    for idx_s, season in enumerate(args.seasons):
        pq_path = download_season_parquet(season, args.raw_dir)
        pbp_df = pd.read_parquet(pq_path)
        season_df, jumps_df = extract_first_basket_features(pbp_df, season, log_schema=(idx_s == 0))
        all_seasons.append(season_df)
        if not jumps_df.empty:
            all_jumps.append(jumps_df)

    history = pd.concat(all_seasons, ignore_index=True) if all_seasons else pd.DataFrame(columns=OUTPUT_COLUMNS)
    history = history.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)

    jumps = pd.concat(all_jumps, ignore_index=True) if all_jumps else pd.DataFrame()
    if not jumps.empty:
        jumps = jumps.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(args.output, index=False)

    args.jumps_out.parent.mkdir(parents=True, exist_ok=True)
    jumps.to_parquet(args.jumps_out, index=False)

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
    tip_scored_rate = round(float(history["tip_winner_scored_first"].mean()), 4) if len(history) else 0.0
    tip_team_non_empty = round(float((history["tip_winner_team"].astype(str).str.strip() != "").mean()), 4) if len(history) else 0.0
    scorer_team_non_empty = round(float((history["first_scorer_team"].astype(str).str.strip() != "").mean()), 4) if len(history) else 0.0
    report = {
        "seasons": args.seasons,
        "total_games": int(len(history)),
        "jumps_extracted": int(len(jumps)),
        "tip_winner_scored_first_rate": tip_scored_rate,
        "tip_winner_team_non_empty_rate": tip_team_non_empty,
        "first_scorer_team_non_empty_rate": scorer_team_non_empty,
        "coverage_ratio": coverage,
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
