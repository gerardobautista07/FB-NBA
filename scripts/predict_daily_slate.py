from __future__ import annotations

import argparse
import gzip
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import requests


TEAM_ALIAS_MAP = {
    "SA": "SAS",
    "NO": "NOP",
    "NY": "NYK",
    "GS": "GSW",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
    "BRK": "BKN",
    "CHO": "CHA",
}


def normalize_team(abbrev: Any) -> str:
    if abbrev is None:
        return ""
    raw = str(abbrev).strip().upper()
    return TEAM_ALIAS_MAP.get(raw, raw)


def _load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _build_team_elo_map(elo_df: pd.DataFrame) -> dict[str, float]:
    if elo_df.empty:
        return {}
    lower_cols = {c.lower(): c for c in elo_df.columns}
    team_col = next((lower_cols[k] for k in ("team", "team_abbr", "abbrev") if k in lower_cols), None)
    elo_col = next((lower_cols[k] for k in ("elo", "rating", "tipoff_elo") if k in lower_cols), None)
    if not team_col or not elo_col:
        return {}

    work = elo_df.copy()
    work["_team"] = work[team_col].map(normalize_team)
    work["_elo"] = pd.to_numeric(work[elo_col], errors="coerce")
    work = work[(work["_team"] != "") & work["_elo"].notna()]
    if work.empty:
        return {}

    grouped = work.groupby("_team")["_elo"].mean()
    return {str(k): float(v) for k, v in grouped.items()}


def _build_shares_map(shares_df: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    if shares_df.empty:
        return {}
    lower_cols = {c.lower(): c for c in shares_df.columns}
    team_col = next((lower_cols[k] for k in ("team", "team_abbr", "first_scorer_team") if k in lower_cols), None)
    player_col = next((lower_cols[k] for k in ("player", "player_name", "first_scorer_name") if k in lower_cols), None)
    share_col = next(
        (lower_cols[k] for k in ("share", "first_basket_share", "prob", "rate") if k in lower_cols),
        None,
    )
    if not team_col or not player_col or not share_col:
        return {}

    work = shares_df.copy()
    work["_team"] = work[team_col].map(normalize_team)
    work["_player"] = work[player_col].astype(str).str.strip()
    work["_share"] = pd.to_numeric(work[share_col], errors="coerce").fillna(0.0)
    work = work[(work["_team"] != "") & (work["_player"] != "")]

    result: dict[str, list[tuple[str, float]]] = {}
    for team, grp in work.groupby("_team"):
        ordered = grp.sort_values("_share", ascending=False)
        total = float(ordered["_share"].sum())
        pairs: list[tuple[str, float]] = []
        for _, row in ordered.head(5).iterrows():
            val = float(row["_share"]) / total if total > 0 else 0.0
            pairs.append((str(row["_player"]), round(val, 4)))
        result[str(team)] = pairs
    return result


def _tip_prob_from_elo(home_elo: float, away_elo: float, home_court_bonus: float = 15.0) -> float:
    diff = (away_elo - (home_elo + home_court_bonus)) / 400.0
    return float(np.clip(1.0 / (1.0 + 10.0 ** diff), 0.05, 0.95))


def _extract_games_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("games", "events", "slate"):
            val = payload.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
    return []


def _load_games_from_slate(slate_path: Path) -> list[dict[str, Any]]:
    if not slate_path.exists():
        return []

    raw_bytes = slate_path.read_bytes()
    if not raw_bytes:
        return []

    if raw_bytes.startswith(b"PAR1"):
        df = pd.read_parquet(slate_path)
        return df.to_dict(orient="records")

    if raw_bytes.startswith(b"\x1f\x8b"):
        try:
            raw_bytes = gzip.decompress(raw_bytes)
        except Exception as exc:
            print(f"Aviso: no se pudo descomprimir gzip en {slate_path}: {exc}")
            return []

    text: str | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        return []

    text = text.strip()
    if not text:
        return []

    try:
        payload = json.loads(text)
        return _extract_games_from_payload(payload)
    except json.JSONDecodeError as exc:
        print(f"Aviso: JSON inválido en {slate_path} ({exc}). Snippet: {text[:120]!r}")
        return []


def _extract_tip_scored_rate(model_bundle: Any) -> float:
    default_rate = 0.6535
    if isinstance(model_bundle, dict):
        for key in ("tip_winner_scored_first_rate", "tip_scored_rate", "base_tip_score_rate"):
            if key in model_bundle and model_bundle[key] is not None:
                return float(np.clip(float(model_bundle[key]), 0.50, 0.80))
    return default_rate


def predict_slate(
    games: list[dict[str, Any]],
    team_elo: dict[str, float],
    team_shares: dict[str, list[tuple[str, float]]],
    model_bundle: Any,
) -> list[dict[str, Any]]:
    tip_scored_rate = _extract_tip_scored_rate(model_bundle)

    rows: list[dict[str, Any]] = []
    for g in games:
        game_id = str(g.get("game_id") or g.get("id") or "")
        home_raw = str(g.get("home_team") or g.get("home") or "").strip().upper()
        away_raw = str(g.get("away_team") or g.get("away") or "").strip().upper()

        matchup = str(g.get("matchup") or "")
        if (not home_raw or not away_raw) and "@" in matchup:
            parts = [p.strip().upper() for p in matchup.split("@", 1)]
            away_raw, home_raw = parts[0], parts[1]

        home_norm = normalize_team(home_raw)
        away_norm = normalize_team(away_raw)
        display_matchup = matchup or f"{away_raw or away_norm} @ {home_raw or home_norm}"

        home_elo = team_elo.get(home_norm, 1500.0)
        away_elo = team_elo.get(away_norm, 1500.0)
        home_tip_prob = round(_tip_prob_from_elo(home_elo, away_elo), 4)
        away_tip_prob = round(1.0 - home_tip_prob, 4)

        home_fb_prob = home_tip_prob * tip_scored_rate + away_tip_prob * (1.0 - tip_scored_rate)
        away_fb_prob = 1.0 - home_fb_prob

        home_list = team_shares.get(home_norm, [("N/A", 0.0)])
        away_list = team_shares.get(away_norm, [("N/A", 0.0)])
        home_top = home_list[0]
        away_top = away_list[0]

        candidates: list[dict[str, Any]] = []
        for player_name, share in home_list:
            if player_name != "N/A" and share > 0:
                candidates.append({
                    "player": player_name,
                    "team": home_norm,
                    "prob": round(float(home_fb_prob * share), 4),
                })
        for player_name, share in away_list:
            if player_name != "N/A" and share > 0:
                candidates.append({
                    "player": player_name,
                    "team": away_norm,
                    "prob": round(float(away_fb_prob * share), 4),
                })
        candidates.sort(key=lambda x: x["prob"], reverse=True)

        rows.append({
            "game_id": game_id,
            "matchup": display_matchup,
            "home_tip_prob": home_tip_prob,
            "home_first_basket_prob": round(float(home_fb_prob), 4),
            "away_first_basket_prob": round(float(away_fb_prob), 4),
            "top_home_scorer": home_top[0],
            "top_home_scorer_prob": round(float(home_fb_prob * home_top[1]), 4),
            "top_away_scorer": away_top[0],
            "top_away_scorer_prob": round(float(away_fb_prob * away_top[1]), 4),
            "top_3_overall": candidates[:3],
        })
    return rows


def log_predictions_to_sqlite(db_path: Path, predictions: list[dict[str, Any]]) -> None:
    if not predictions:
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prospective_predictions (
                run_timestamp_utc TEXT NOT NULL,
                game_id TEXT NOT NULL,
                matchup TEXT NOT NULL,
                home_tip_prob REAL,
                home_first_basket_prob REAL,
                away_first_basket_prob REAL,
                top_home_scorer TEXT,
                top_home_scorer_prob REAL,
                top_away_scorer TEXT,
                top_away_scorer_prob REAL,
                payload_json TEXT,
                PRIMARY KEY (run_timestamp_utc, game_id)
            )
            """
        )
        for row in predictions:
            conn.execute(
                """
                INSERT OR REPLACE INTO prospective_predictions (
                    run_timestamp_utc, game_id, matchup,
                    home_tip_prob, home_first_basket_prob, away_first_basket_prob,
                    top_home_scorer, top_home_scorer_prob,
                    top_away_scorer, top_away_scorer_prob, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc,
                    row["game_id"],
                    row["matchup"],
                    row["home_tip_prob"],
                    row["home_first_basket_prob"],
                    row["away_first_basket_prob"],
                    row["top_home_scorer"],
                    row["top_home_scorer_prob"],
                    row["top_away_scorer"],
                    row["top_away_scorer_prob"],
                    json.dumps(row, ensure_ascii=False),
                ),
            )


def send_telegram_summary(predictions: list[dict[str, Any]]) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id or not predictions:
        return

    lines = ["🏀 *NBA First Basket — Proyección Diaria*"]
    for p in predictions:
        top_pick = p["top_3_overall"][0] if p.get("top_3_overall") else None
        pick_str = (
            f"{top_pick['player']} ({top_pick['team']}) — {top_pick['prob'] * 100:.1f}%"
            if top_pick
            else f"{p['top_home_scorer']} / {p['top_away_scorer']}"
        )
        lines.append(
            f"• *{p['matchup']}* | Tip Local: `{p['home_tip_prob'] * 100:.1f}%`\n"
            f"  Top 1: *{pick_str}*"
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        requests.post(
            url,
            json={"chat_id": chat_id, "text": "\n".join(lines), "parse_mode": "Markdown"},
            timeout=15,
        ).raise_for_status()
    except Exception as exc:
        print(f"Aviso: no se pudo enviar resumen Telegram ({exc}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera predicciones diarias de First Basket.")
    parser.add_argument("--slate", type=Path, default=Path("datos/daily/slate.json"))
    parser.add_argument(
        "--elo",
        type=Path,
        default=Path(os.environ.get("ELO_PATH", "datos/processed/tipoff_elo_ratings.parquet")),
    )
    parser.add_argument(
        "--shares",
        type=Path,
        default=Path(os.environ.get("SHARES_PATH", "datos/processed/player_first_basket_shares.parquet")),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(os.environ.get("MODEL_PATH", "modelos/first_basket_v1/model_bundle.joblib")),
    )
    parser.add_argument("--output", type=Path, default=Path("datos/daily/predictions.json"))
    parser.add_argument("--ledger-db", type=Path, default=Path("datos/daily/first_basket_ledger.sqlite"))
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()

    games = _load_games_from_slate(args.slate)
    elo_df = _load_table(args.elo)
    shares_df = _load_table(args.shares)

    model_bundle: Any = None
    if args.model.exists():
        try:
            model_bundle = joblib.load(args.model)
        except Exception as exc:
            print(f"Aviso: no se pudo cargar model_bundle ({exc}); usando tasa base.")

    team_elo = _build_team_elo_map(elo_df)
    team_shares = _build_shares_map(shares_df)
    predictions = predict_slate(games, team_elo, team_shares, model_bundle)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    log_predictions_to_sqlite(args.ledger_db, predictions)

    if args.notify_telegram:
        send_telegram_summary(predictions)

    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
