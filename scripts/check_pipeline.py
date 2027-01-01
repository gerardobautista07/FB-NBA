from __future__ import annotations

from pathlib import Path
import pandas as pd

from data.normalize_events import normalize_cdn_pbp, normalize_espn_pbp
from games.first_basket_events import extract_first_basket
from games.tipoff_elo import TipoffElo


def run_smoke_check() -> dict[str, object]:
    sample_cdn = {
        "game": {
            "actions": [
                {"actionNumber": 1, "period": 1, "clock": "PT12M00.0S", "actionType": "jumpball", "teamTricode": "BOS", "playerNameI": "A. Horford"},
                {"actionNumber": 2, "period": 1, "clock": "PT11M42.0S", "actionType": "2pt", "subType": "Pullup Jump Shot", "shotResult": "Made", "teamTricode": "BOS", "playerNameI": "J. Tatum"},
            ]
        }
    }
    cdn_df = normalize_cdn_pbp(sample_cdn, "0022600001")
    fb = extract_first_basket(cdn_df, "0022600001")

    elo = TipoffElo()
    elo.update("A. Horford", "A. Davis")

    sample_espn = {"plays": [{"sequenceNumber": 1, "period": {"number": 1}, "clock": {"displayValue": "12:00"}, "type": {"text": "Jump Ball"}, "text": "Jump ball", "team": {"abbreviation": "BOS"}}]}
    espn_df = normalize_espn_pbp(sample_espn, "0022600001")

    return {
        "cdn_rows": int(len(cdn_df)),
        "espn_rows": int(len(espn_df)),
        "tip_winner": fb.tip_winner_team,
        "first_scorer": fb.first_scorer_name,
        "elo_horford": round(elo.get("A. Horford"), 2),
        "repo_root": str(Path.cwd()),
    }


def main() -> None:
    summary = run_smoke_check()
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
