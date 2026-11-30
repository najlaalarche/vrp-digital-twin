"""Journal d'événements du jumeau numérique.

Tout événement issu d'une perturbation porte `simulated=True` : les perturbations
sont SIMULÉES (aucune donnée de trafic réelle n'est utilisée).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable


@dataclass
class Event:
    t_s: float                  # temps simulé (s depuis le départ)
    kind: str                   # depart | livraison | retour_depot | perturbation | reoptimisation
    label: str                  # texte lisible (français)
    details: dict = field(default_factory=dict)
    simulated: bool = False     # True pour toute perturbation (simulée)

    def to_dict(self) -> dict:
        return asdict(self)


class EventLog:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.listeners: list[Callable[[Event], None]] = []

    def add(self, ev: Event) -> Event:
        self.events.append(ev)
        for cb in self.listeners:
            cb(ev)
        return ev

    def last(self, n: int = 50) -> list[dict]:
        return [e.to_dict() for e in self.events[-n:]]
