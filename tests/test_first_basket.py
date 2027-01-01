from __future__ import annotations

import numpy as np
import pandas as pd

from games.first_basket_events import extract_first_basket
from games.predict_slate import combine_first_basket_probs, edge_and_kelly
from games.tipoff_elo import TipoffElo
from models.calibration import ProbabilityCalibrator
from models.metrics import brier_score, expected_calibration_error, log_loss_score


def test_extract_first_basket_with_turnover() -> None:
    events = pd.DataFrame([
        {"event_seq": 1, "event_kind": "jump_ball", "team_abbr": "BOS", "player_name": "Horford"},
        {"event_seq": 2, "event_kind": "turnover", "team_abbr": "BOS", "player_name": "Tatum"},
        {"event_seq": 3, "event_kind": "made_fg", "team_abbr": "LAL", "player_name": "Davis"},
    ])
    res = extract_first_basket(events, "0022600001")
    assert res.tip_winner_team == "BOS"
    assert res.turnover_before_first_shot is True
    assert res.first_scorer_team == "LAL"
    assert res.first_scorer_name == "Davis"


def test_tipoff_elo_updates() -> None:
    elo = TipoffElo()
    p_before = elo.expected_win_prob("A", "B")
    elo.update("A", "B")
    assert elo.get("A") > 1500.0
    assert elo.get("B") < 1500.0
    assert elo.expected_win_prob("A", "B") > p_before


def test_combine_probs_and_kelly() -> None:
    probs = combine_first_basket_probs(
        tip_prob_home=0.6,
        home_shares={"H1": 0.5, "H2": 0.5},
        away_shares={"A1": 0.5, "A2": 0.5},
    )
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    edge, stake = edge_and_kelly(0.25, 5.0, fraction=0.25)
    assert edge > 0
    assert stake > 0


def test_calibration_and_metrics() -> None:
    raw = np.array([0.1, 0.2, 0.4, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 1, 1, 1])
    cal = ProbabilityCalibrator(method="platt").fit(raw, y)
    preds = cal.predict(raw)
    assert preds.shape == raw.shape
    assert brier_score(preds, y) >= 0.0
    assert log_loss_score(preds, y) >= 0.0
    assert expected_calibration_error(preds, y) >= 0.0
