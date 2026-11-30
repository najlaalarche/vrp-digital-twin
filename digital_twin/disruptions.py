"""Perturbations SIMULÉES (V3 simple) : congestion et client urgent.

- Congestion : multiplicateur de durée sur des arcs (i, j) donnés, ou sur tous les arcs
  dont une extrémité est dans une zone (centre lat/lon, rayon km). Durée limitée ou non.
  Elle s'applique aussi au tronçon en cours (la vitesse sur le reste du tronçon baisse).
- Client urgent : un client non livré passe en tête de tournée du véhicule qui peut
  l'atteindre le plus tôt avec la marchandise encore à bord.
Aucune donnée de trafic réelle : `simulated` vaut toujours True.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Disruption:
    label: str = ""
    simulated: bool = field(default=True, init=False)   # toujours simulée


@dataclass
class Congestion(Disruption):
    multiplier: float = 2.0                               # durée × multiplicateur
    arcs: list[tuple[int, int]] | None = None            # arcs orientés (i, j)
    zone: tuple[float, float, float] | None = None       # (lat, lon, rayon_km)
    duration_s: float | None = None                       # None = jusqu'à la fin
    both_directions: bool = True

    def __post_init__(self) -> None:
        if self.multiplier < 1.0:
            raise ValueError("Le multiplicateur de congestion doit être ≥ 1.")
        if not self.arcs and not self.zone:
            raise ValueError("Congestion : indiquez des arcs ou une zone.")
        if not self.label:
            self.label = f"Congestion ×{self.multiplier:g} (simulée)"


@dataclass
class UrgentCustomer(Disruption):
    customer: int = 0

    def __post_init__(self) -> None:
        if self.customer < 1:
            raise ValueError("Client urgent : numéro de client invalide.")
        if not self.label:
            self.label = f"Client {self.customer} urgent (simulé)"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


class CongestionField:
    """Multiplicateur de durée par arc, à l'instant t (produit des congestions actives)."""

    def __init__(self, n_nodes: int) -> None:
        self.n = n_nodes
        self.items: list[tuple[np.ndarray, float, float, float | None]] = []  # masque, mult, t0, t1

    def add(self, c: Congestion, t_now: float, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        mask = np.zeros((self.n, self.n), dtype=bool)
        for i, j in c.arcs or []:
            mask[i, j] = True
            if c.both_directions:
                mask[j, i] = True
        if c.zone:
            zlat, zlon, r = c.zone
            inside = haversine_km(lat, lon, zlat, zlon) <= r
            mask |= inside[:, None] | inside[None, :]
        np.fill_diagonal(mask, False)
        t1 = None if c.duration_s is None else t_now + c.duration_s
        self.items.append((mask, c.multiplier, t_now, t1))
        return mask

    def active(self, t: float) -> int:
        return sum(1 for _, _, t0, t1 in self.items if t0 <= t and (t1 is None or t < t1))

    def factor(self, i: int, j: int, t: float) -> float:
        f = 1.0
        for mask, m, t0, t1 in self.items:
            if mask[i, j] and t0 <= t and (t1 is None or t < t1):
                f *= m
        return f
