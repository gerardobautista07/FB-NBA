"""Evaluación multiclase por partido y transformación de temperatura conjunta."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Iterable, Mapping


def validate_distribution(probabilities: Mapping[str, float]) -> dict[str, float]:
    """Rechaza probabilidades no finitas, negativas o normalizadas incorrectamente."""
    if not probabilities:
        raise ValueError("Distribución vacía.")
    result = {}
    for player, probability in probabilities.items():
        if not isinstance(player, str) or not player or player != player.strip():
            raise ValueError("Identificador de candidato inválido.")
        if isinstance(probability, (bool, str, bytes)):
            raise ValueError("Probabilidad inválida.")
        p = float(probability)
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError("Probabilidad inválida.")
        result[player] = p
    if not math.isclose(math.fsum(result.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Las probabilidades por partido deben sumar 1.")
    return result


@dataclass(frozen=True)
class EvaluatedGame:
    game_id: str
    probabilities: Mapping[str, float]
    actual_player_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.game_id, str) or not self.game_id.strip():
            raise ValueError("game_id inválido.")
        checked = validate_distribution(self.probabilities)
        if not isinstance(self.actual_player_id, str) or self.actual_player_id not in checked:
            raise ValueError("El ganador no está representado en la distribución.")
        object.__setattr__(self, "probabilities", MappingProxyType(checked))


def temperature_scale(probabilities: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Transformación conjunta p^(1/T); conserva masa cero y suma unitaria.

    La temperatura debe ajustarse exclusivamente en una ventana de calibración
    independiente. Esta función no ajusta parámetros ni selecciona calibradores.
    """
    probs = validate_distribution(probabilities)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperatura debe ser finita y positiva.")
    # Restar el máximo antes de dividir evita overflow para T muy pequeña.
    log_max = math.log(max(probs.values()))
    weights = {
        p: math.exp((math.log(v) - log_max) / temperature) if v > 0 else 0.0
        for p, v in probs.items()
    }
    total = math.fsum(weights.values())
    return {player: value / total for player, value in weights.items()}


def _top_k_hit(game: EvaluatedGame, k: int) -> float:
    """Empates en frontera: crédito fraccional, sin favorecer nombres/IDs."""
    probs = game.probabilities
    winner_p = probs[game.actual_player_id]
    higher = sum(p > winner_p for p in probs.values())
    tied = sum(p == winner_p for p in probs.values())
    return min(1.0, max(0.0, (k - higher) / tied))


def evaluate_games(games: Iterable[EvaluatedGame]) -> dict[str, float | int]:
    """Promedios con peso igual por partido; Brier multiclase es suma de errores.

    Log Loss infinito si se asignó cero al resultado real: no ocultar el fallo
    mediante clipping. La calibración por subgrupos se evaluará por separado.
    """
    rows = tuple(games)
    if not rows:
        raise ValueError("No hay partidos evaluables.")
    if len({g.game_id for g in rows}) != len(rows):
        raise ValueError("Partido duplicado en evaluación.")
    n = len(rows)
    winner_probs = [g.probabilities[g.actual_player_id] for g in rows]
    zero_winners = sum(p == 0.0 for p in winner_probs)
    loss = math.inf if zero_winners else -math.fsum(math.log(p) for p in winner_probs) / n
    brier = math.fsum(
        math.fsum((p - float(player == g.actual_player_id)) ** 2 for player, p in g.probabilities.items())
        for g in rows
    ) / n
    return {
        "games": n,
        "multiclass_log_loss": loss,
        "multiclass_brier": brier,
        "top_1_accuracy": math.fsum(_top_k_hit(g, 1) for g in rows) / n,
        "top_3_accuracy": math.fsum(_top_k_hit(g, 3) for g in rows) / n,
        "zero_probability_winners": zero_winners,
    }
