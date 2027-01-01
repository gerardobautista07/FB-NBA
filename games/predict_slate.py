from __future__ import annotations

import math


def combine_first_basket_probs(
    tip_prob_home: float,
    home_shares: dict[str, float],
    away_shares: dict[str, float],
) -> dict[str, float]:
    """Combina probabilidad de salto con el reparto de primer tiro de cada quinteto."""
    tip_prob_away = 1.0 - tip_prob_home
    raw: dict[str, float] = {}

    for player, share in home_shares.items():
        raw[player] = tip_prob_home * max(share, 0.0)
    for player, share in away_shares.items():
        raw[player] = raw.get(player, 0.0) + tip_prob_away * max(share, 0.0)

    total = sum(raw.values())
    if total <= 0:
        return {k: 0.0 for k in raw}
    return {k: v / total for k, v in raw.items()}


def implied_prob_from_decimal_odds(odds: float) -> float:
    return 1.0 / odds if odds > 1.0 else 0.0


def edge_and_kelly(
    prob: float,
    decimal_odds: float,
    fraction: float = 0.25,
) -> tuple[float, float]:
    implied = implied_prob_from_decimal_odds(decimal_odds)
    edge = prob - implied
    b = decimal_odds - 1.0
    if b <= 0:
        return edge, 0.0
    kelly_full = (b * prob - (1.0 - prob)) / b
    return edge, max(0.0, kelly_full * fraction)


def softmax_shares(logits: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    t = max(temperature, 1e-6)
    scaled = {k: v / t for k, v in logits.items()}
    m = max(scaled.values())
    exps = {k: math.exp(v - m) for k, v in scaled.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}
