import math
import unittest
from datetime import date

from first_basket_v2.labels import CertifiedEvent, extract_labels
from first_basket_v2.evaluation import EvaluatedGame, evaluate_games, temperature_scale, validate_distribution
from first_basket_v2.temporal import GameDay, chronological_split


class LabelTests(unittest.TestCase):
    def test_free_throw_differs_from_first_basket(self):
        events = [
            CertifiedEvent(1, 3, "made_fg_3", "B", "T2"),
            CertifiedEvent(1, 1, "non_scoring"),
            CertifiedEvent(1, 2, "made_ft", "A", "T1"),
        ]
        labels = extract_labels("g1", events, is_final=True)
        self.assertEqual(labels.first_scorer.player_id, "A")
        self.assertEqual(labels.first_basket.player_id, "B")
        self.assertEqual(labels.first_basket.kind, "made_fg_3")

    def test_field_goal_is_both_labels(self):
        labels = extract_labels("g", [CertifiedEvent(1, 8, "made_fg_2", "A", "T")], is_final=True)
        self.assertEqual(labels.first_scorer, labels.first_basket)

    def test_unfinalized_rejected(self):
        with self.assertRaises(ValueError):
            extract_labels("g", [CertifiedEvent(1, 1, "made_fg_2", "A", "T")], is_final=False)

    def test_ambiguous_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            extract_labels("g", [
                CertifiedEvent(1, 1, "made_fg_2", "A", "T"),
                CertifiedEvent(1, 1, "made_fg_2", "B", "U"),
            ], is_final=True)

    def test_missing_identity_rejected(self):
        with self.assertRaises(ValueError):
            extract_labels("g", [CertifiedEvent(1, 1, "made_fg_2", "", "T")], is_final=True)

    def test_missing_field_goal_rejected(self):
        with self.assertRaises(ValueError):
            extract_labels("g", [CertifiedEvent(1, 1, "made_ft", "A", "T")], is_final=True)

    def test_uncertified_event_kind_rejected(self):
        with self.assertRaises(ValueError):
            extract_labels("g", [CertifiedEvent(1, 1, "unknown")], is_final=True)


class EvaluationTests(unittest.TestCase):
    def test_uniform_ten_baseline(self):
        probs = {str(i): 0.1 for i in range(10)}
        out = evaluate_games([EvaluatedGame("g", probs, "0")])
        self.assertAlmostEqual(out["multiclass_log_loss"], math.log(10))
        self.assertAlmostEqual(out["multiclass_brier"], 0.9)
        self.assertAlmostEqual(out["top_1_accuracy"], 0.1)
        self.assertAlmostEqual(out["top_3_accuracy"], 0.3)

    def test_per_game_weight_and_unique_result(self):
        rows = [
            EvaluatedGame("g1", {"A": 0.9, "B": 0.1}, "A"),
            EvaluatedGame("g2", {"A": 0.1, "B": 0.2, "C": 0.7}, "B"),
        ]
        out = evaluate_games(rows)
        self.assertAlmostEqual(out["multiclass_log_loss"], (-math.log(.9) - math.log(.2))/2)
        self.assertAlmostEqual(out["top_1_accuracy"], .5)
        self.assertAlmostEqual(out["top_3_accuracy"], 1.0)

    def test_invalid_probability_vectors(self):
        for values in ({}, {"A": .7}, {"A": -1, "B": 2}, {"A": float("nan")}, {"A": float("inf")}, {"A": True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_distribution(values)

    def test_missing_winner_rejected(self):
        with self.assertRaises(ValueError):
            EvaluatedGame("g", {"A": 1.0}, "B")

    def test_duplicate_game_rejected(self):
        row = EvaluatedGame("g", {"A": 1.0}, "A")
        with self.assertRaises(ValueError):
            evaluate_games([row, row])

    def test_zero_winner_is_visible(self):
        out = evaluate_games([EvaluatedGame("g", {"A": 0.0, "B": 1.0}, "A")])
        self.assertTrue(math.isinf(out["multiclass_log_loss"]))
        self.assertEqual(out["zero_probability_winners"], 1)

    def test_temperature_joint_and_identity(self):
        probs = {"A": .7, "B": .2, "C": .1}
        same = temperature_scale(probs, 1.0)
        self.assertAlmostEqual(same["A"], .7)
        softer = temperature_scale(probs, 2.0)
        self.assertLess(softer["A"], .7)
        self.assertAlmostEqual(sum(softer.values()), 1.0)
        self.assertGreater(softer["A"], softer["B"])
        self.assertGreater(softer["A"], softer["C"])

    def test_temperature_extremes_and_invalid(self):
        p = {"A": .8, "B": .2, "C": 0}
        scaled = temperature_scale(p, 1e-100)
        self.assertEqual(scaled, {"A": 1.0, "B": 0.0, "C": 0.0})
        self.assertEqual(temperature_scale(p, 2.0)["C"], 0.0)
        for t in (0, -1, math.nan, math.inf):
            with self.subTest(t=t), self.assertRaises(ValueError):
                temperature_scale(p, t)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.d1, self.d2, self.d3 = date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)
        self.rows = [GameDay("3", self.d3), GameDay("2b", self.d2), GameDay("1", self.d1), GameDay("2a", self.d2)]

    def test_chronological_windows_keep_days_together(self):
        split = chronological_split(self.rows, calibration_start=self.d2, evaluation_start=self.d3)
        self.assertEqual([g.game_id for g in split.train], ["1"])
        self.assertEqual([g.game_id for g in split.calibration], ["2a", "2b"])
        self.assertEqual([g.game_id for g in split.evaluation], ["3"])

    def test_duplicate_game_rejected(self):
        with self.assertRaises(ValueError):
            chronological_split(self.rows + [GameDay("1", self.d3)], calibration_start=self.d2, evaluation_start=self.d3)

    def test_empty_window_rejected(self):
        with self.assertRaises(ValueError):
            chronological_split(self.rows[:2], calibration_start=self.d2, evaluation_start=self.d3)

    def test_reversed_cutoffs_rejected(self):
        with self.assertRaises(ValueError):
            chronological_split(self.rows, calibration_start=self.d3, evaluation_start=self.d2)


if __name__ == "__main__":
    unittest.main()
