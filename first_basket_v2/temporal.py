"""Divisiones cronológicas por jornadas completas con cortes explícitos."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable


@dataclass(frozen=True)
class GameDay:
    game_id: str
    league_day: date


@dataclass(frozen=True)
class TemporalSplit:
    train: tuple[GameDay, ...]
    calibration: tuple[GameDay, ...]
    evaluation: tuple[GameDay, ...]


def chronological_split(
    games: Iterable[GameDay], *, calibration_start: date, evaluation_start: date
) -> TemporalSplit:
    """Cortes inclusivos de inicio; nunca divide una jornada entre ventanas.

    Los días deben provenir del calendario de liga certificado. Este contrato
    no sustituye la comprobación point-in-time de cada variable.
    """
    if type(calibration_start) is not date or type(evaluation_start) is not date:
        raise ValueError("Los cortes deben ser fechas de jornada.")
    if not calibration_start < evaluation_start:
        raise ValueError("Cortes temporales fuera de orden.")
    seen: set[str] = set()
    train, calibration, evaluation = [], [], []
    for game in games:
        if not isinstance(game.game_id, str) or not game.game_id.strip() or type(game.league_day) is not date:
            raise ValueError("Partido sin identidad o jornada certificada.")
        if game.game_id in seen:
            raise ValueError("Partido duplicado.")
        seen.add(game.game_id)
        day = game.league_day
        if day < calibration_start:
            train.append(game)
        elif day < evaluation_start:
            calibration.append(game)
        else:
            evaluation.append(game)
    if not all((train, calibration, evaluation)):
        raise ValueError("Las tres ventanas deben contener partidos.")
    def ordered(rows: list[GameDay]) -> tuple[GameDay, ...]:
        return tuple(sorted(rows, key=lambda g: (g.league_day, g.game_id)))
    return TemporalSplit(ordered(train), ordered(calibration), ordered(evaluation))
