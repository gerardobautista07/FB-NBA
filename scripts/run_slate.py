from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pandas as pd

from data.cdn_source import fetch_scoreboard_today
from data.espn_source import fetch_scoreboard
from games.predict_slate import combine_first_basket_probs, edge_and_kelly


def build_slate_table(
    rows: list[dict[str, float | str]],
    kelly_fraction: float = 0.25,
) -> pd.DataFrame:
    """Construye una tabla de predicciones con edge y stake sugerido."""
    records: list[dict[str, float | str]] = []
    for row in rows:
        prob = float(row["prob"])
        odds = float(row["decimal_odds"])
        edge, kelly = edge_and_kelly(prob, odds, fraction=kelly_fraction)
        records.append({
            "game_id": row["game_id"],
            "player": row["player"],
            "team": row["team"],
            "prob": round(prob, 4),
            "decimal_odds": odds,
            "edge": round(edge, 4),
            "kelly_stake": round(kelly, 4),
        })
    return pd.DataFrame.from_records(records).sort_values("edge", ascending=False)


def main() -> None:
    fecha = datetime.now().strftime("%Y%m%d")
    cache_dir = Path("datos/cache")

    try:
        fetch_scoreboard_today(cache_dir / f"cdn_scoreboard_{fecha}.json")
        fuente = "cdn"
    except Exception:
        fetch_scoreboard(fecha, cache_dir / f"espn_scoreboard_{fecha}.json")
        fuente = "espn"

    # Ejemplo mínimo de uso para verificar el pipeline
    probs = combine_first_basket_probs(
        tip_prob_home=0.55,
        home_shares={"Player A": 0.30, "Player B": 0.22},
        away_shares={"Player C": 0.28, "Player D": 0.20},
    )
    ejemplo = [
        {"game_id": fecha, "player": "Player A", "team": "HOME", "prob": probs["Player A"], "decimal_odds": 5.5},
        {"game_id": fecha, "player": "Player C", "team": "AWAY", "prob": probs["Player C"], "decimal_odds": 6.0},
    ]

    tabla = build_slate_table(ejemplo)
    out_path = Path("resultados") / f"slate_{fecha}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(out_path, index=False)

    print(f"Fuente: {fuente} | Guardado en: {out_path}")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
