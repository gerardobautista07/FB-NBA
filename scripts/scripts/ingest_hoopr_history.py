from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "game_id",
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


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _parse_clock_to_seconds_elapsed(val) -> float | None:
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
    remaining = mins * 60.0 + secs
    return float(np.clip(720.0 - remaining, 0.0, 720.0))


def _extract_jump_players(text: str) -> tuple[str | None, str | None]:
    m = re.search(
        r"Jump ball\s+([A-Z]\.[A-Za-z'\-]+|[A-Za-z'\-]+\s+[A-Za-z'\-]+)\s+vs\.?\s+([A-Z]\.[A-Za-z'\-]+|[A-Za-z'\-]+\s+[A-Za-z'\-]+)",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()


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


def _load_inputs(input_paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in input_paths:
        if p.is_dir():
            files = sorted(list(p.glob("*.parquet")) + list(p.glob("*.csv")))
        else:
            files = [p]
        for f in files:
            if not f.exists():
                continue
            df = pd.read_csv(f) if f.suffix.lower() == ".csv" else pd.read_parquet(f)
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No se encontraron archivos Parquet/CSV de entrada.")
    return pd.concat(frames, ignore_index=True)


def process_pbp(pbp: pd.DataFrame) -> pd.DataFrame:
    col_game = _pick_col(pbp, ["game_id", "id", "event_game_id"])
    if col_game is None:
        raise ValueError("El PBP no contiene columna game_id.")

    col_period = _pick_col(pbp, ["period", "period_number", "qtr"])
    col_seq = _pick_col(pbp, ["sequence_number", "event_num", "play_id", "id"])
    col_text = _pick_col(pbp, ["text", "description", "play_text"])
    col_team = _pick_col(pbp, ["team_abbreviation", "team_abbrev", "team_tricode", "team"])
    col_athlete = _pick_col(pbp, ["athlete_name", "player_name", "scorer_name"])
    col_scoring = _pick_col(pbp, ["scoring_play", "is_scoring", "score_play"])
    col_clock = _pick_col(pbp, ["clock_display_value", "clock", "time_remaining"])
    col_home = _pick_col(pbp, ["home_team_abbrev", "home_abbreviation", "home_team"])
    col_away = _pick_col(pbp, ["away_team_abbrev", "away_abbreviation", "away_team"])
    col_date = _pick_col(pbp, ["game_date", "date"])
    col_coord_x = _pick_col(pbp, ["coordinate_x", "x", "shot_x"])
    col_coord_y = _pick_col(pbp, ["coordinate_y", "y", "shot_y"])
    col_starters_home = _pick_col(pbp, ["home_starters", "starters_home"])
    col_starters_away = _pick_col(pbp, ["away_starters", "starters_away"])

    work = pbp.copy()
    work["_game_id"] = work[col_game].astype(str)
    if col_period is not None:
        work = work[pd.to_numeric(work[col_period], errors="coerce") == 1].copy()
    if col_seq is not None:
        work["_seq"] = pd.to_numeric(work[col_seq], errors="coerce").fillna(0)
        work = work.sort_values(["_game_id", "_seq"])

    records: list[dict] = []
    for gid, grp in work.groupby("_game_id", sort=False):
        texts = grp[col_text].fillna("").astype(str).tolist() if col_text else [""] * len(grp)
        teams = grp[col_team].fillna("").astype(str).str.strip().tolist() if col_team else [""] * len(grp)
        athletes = grp[col_athlete].fillna("").astype(str).str.strip().tolist() if col_athlete else [""] * len(grp)
        scoring = (
            grp[col_scoring].fillna(False).astype(bool).tolist()
            if col_scoring
            else [False] * len(grp)
        )
        clocks = grp[col_clock].tolist() if col_clock else [None] * len(grp)
        xs = pd.to_numeric(grp[col_coord_x], errors="coerce").tolist() if col_coord_x else [np.nan] * len(grp)
        ys = pd.to_numeric(grp[col_coord_y], errors="coerce").tolist() if col_coord_y else [np.nan] * len(grp)

        home_team = str(grp[col_home].dropna().iloc[0]).strip() if col_home and grp[col_home].notna().any() else ""
        away_team = str(grp[col_away].dropna().iloc[0]).strip() if col_away and grp[col_away].notna().any() else ""
        game_date = str(grp[col_date].dropna().iloc[0]).strip() if col_date and grp[col_date].notna().any() else ""

        home_starters = (
            str(grp[col_starters_home].dropna().iloc[0]).strip()
            if col_starters_home and grp[col_starters_home].notna().any()
            else ""
        )
        away_starters = (
            str(grp[col_starters_away].dropna().iloc[0]).strip()
            if col_starters_away and grp[col_starters_away].notna().any()
            else ""
        )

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
            ath = athletes[idx]
            is_sc = scoring[idx]

            if not tip_winner_team and ("jump ball" in low or "tip" in low):
                p1, p2 = _extract_jump_players(txt)
                jump_p1 = jump_p1 or p1
                jump_p2 = jump_p2 or p2
                if tm:
                    tip_winner_team = tm

            if not first_poss_team and tm and ("jump ball" not in low):
                first_poss_team = tm

            is_turnover = "turnover" in low or "bad pass" in low or "lost ball" in low
            is_shot_attempt = is_sc or any(k in low for k in ("misses", "makes", "shot", "layup", "dunk", "free throw"))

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
                    break
                else:
                    missed_before_fb += 1

        if not home_team or not away_team:
            distinct_teams = [t for t in dict.fromkeys(teams) if t]
            if len(distinct_teams) >= 2:
                home_team = home_team or distinct_teams[0]
                away_team = away_team or distinct_teams[1]

        is_home_scorer = (first_scorer_team == home_team) if (first_scorer_team and home_team) else False
        opponent_team = away_team if is_home_scorer else home_team
        tip_winner_scored = (
            bool(tip_winner_team and first_scorer_team and tip_winner_team == first_scorer_team)
        )

        records.append({
            "game_id": gid,
            "game_date": game_date,
            "team_home": home_team,
            "team_away": away_team,
            "opponent_team": opponent_team,
            "is_home": is_home_scorer,
            "home_starters": home_starters,
            "away_starters": away_starters,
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

    out = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    return out


def build_coverage_report(df: pd.DataFrame) -> dict:
    total = max(len(df), 1)
    coverage = {}
    for col in OUTPUT_COLUMNS:
        non_empty = df[col].notna() if df[col].dtype != object else (df[col].notna() & (df[col].astype(str).str.strip() != ""))
        coverage[col] = round(float(non_empty.sum() / total), 4)
    return {"total_games": int(len(df)), "coverage_ratio": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta masiva de PBP hoopR/SportsDataverse para First Basket.")
    parser.add_argument("--inputs", nargs="+", required=True, type=Path, help="Archivos o carpetas Parquet/CSV de PBP.")
    parser.add_argument("--output", default=Path("datos/history_enriched.parquet"), type=Path)
    parser.add_argument("--audit-out", default=Path("datos/history_coverage.json"), type=Path)
    args = parser.parse_args()

    pbp = _load_inputs(args.inputs)
    enriched = process_pbp(pbp)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".csv":
        enriched.to_csv(args.output, index=False)
    else:
        enriched.to_parquet(args.output, index=False)

    report = build_coverage_report(enriched)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
