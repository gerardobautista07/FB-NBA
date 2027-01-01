"""Contratos de etiquetas; únicamente para PBP finalizado y certificado.

No adapta ni certifica por sí mismo las fuentes crudas. Los identificadores
deben ser canónicos, no nombres de jugadores.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

EventKind = Literal["made_fg_2", "made_fg_3", "made_ft", "non_scoring"]
SCORING_KINDS = frozenset({"made_fg_2", "made_fg_3", "made_ft"})


@dataclass(frozen=True)
class CertifiedEvent:
    period: int
    sequence: int
    kind: EventKind
    player_id: str | None = None
    team_id: str | None = None


@dataclass(frozen=True)
class ScoringLabels:
    game_id: str
    first_basket: CertifiedEvent
    first_scorer: CertifiedEvent


def extract_labels(
    game_id: str, events: Iterable[CertifiedEvent], *, is_final: bool
) -> ScoringLabels:
    """Separa primera canasta de campo (2/3 pts) y primeros puntos (incluye TL).

    Un partido incompleto, orden ambiguo o una anotación sin identidad no se
    convierte en una etiqueta válida. No infiere autores, equipos ni eventos.
    """
    if not isinstance(game_id, str) or not game_id.strip() or is_final is not True:
        raise ValueError("Se requiere game_id y partido finalizado certificado.")
    ordered = list(events)
    seen: set[tuple[int, int]] = set()
    for event in ordered:
        if type(event.period) is not int or event.period < 1:
            raise ValueError("Periodo inválido.")
        if type(event.sequence) is not int or event.sequence < 0:
            raise ValueError("Secuencia inválida.")
        key = (event.period, event.sequence)
        if key in seen:
            raise ValueError("Orden ambiguo: eventos duplicados.")
        seen.add(key)
        if event.kind not in SCORING_KINDS and event.kind != "non_scoring":
            raise ValueError("Clasificación de evento no certificada.")
        if event.kind in SCORING_KINDS:
            if not all(isinstance(x, str) and x.strip() for x in (event.player_id, event.team_id)):
                raise ValueError("Anotación sin identidad canónica.")
    ordered.sort(key=lambda e: (e.period, e.sequence))
    first_scorer = next((e for e in ordered if e.kind in SCORING_KINDS), None)
    first_basket = next((e for e in ordered if e.kind in {"made_fg_2", "made_fg_3"}), None)
    if first_scorer is None or first_basket is None:
        raise ValueError("Etiquetas incompletas: partido a cuarentena.")
    return ScoringLabels(game_id, first_basket, first_scorer)
