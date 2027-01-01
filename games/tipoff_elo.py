from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TipoffElo:
    k_factor: float = 24.0
    base_rating: float = 1500.0
    ratings: dict[str, float] = field(default_factory=dict)

    def get(self, player: str) -> float:
        return self.ratings.setdefault(player, self.base_rating)

    def expected_win_prob(self, player_a: str, player_b: str) -> float:
        ra = self.get(player_a)
        rb = self.get(player_b)
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def update(self, winner: str, loser: str) -> None:
        p_win = self.expected_win_prob(winner, loser)
        ra = self.get(winner)
        rb = self.get(loser)
        delta = self.k_factor * (1.0 - p_win)
        self.ratings[winner] = ra + delta
        self.ratings[loser] = rb - delta
