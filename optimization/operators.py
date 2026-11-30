"""Opérateurs génétiques sur permutations (repris de TSP_40, PMX ajouté)."""
from __future__ import annotations

import threading

import numpy as np


class RunControl:
    """Arrêt coopératif demandé par l'interface."""

    def __init__(self) -> None:
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()


# ---------- Sélection (fit : plus grand = meilleur) ----------
def tournament_selection(fit: np.ndarray, rng: np.random.Generator, k: int = 3) -> int:
    c = rng.choice(len(fit), size=min(k, len(fit)), replace=False)
    return int(c[np.argmax(fit[c])])


def roulette_selection(fit: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(fit), p=fit / fit.sum()))


# ---------- Croisement ----------
def order_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """OX : segment de p1 conservé, le reste dans l'ordre de p2."""
    n = len(p1)
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=p1.dtype)
    child[a:b + 1] = p1[a:b + 1]
    taken = set(child[a:b + 1].tolist())
    fill = [g for g in np.roll(p2, -(b + 1)).tolist() if g not in taken]
    child[[(b + 1 + i) % n for i in range(len(fill))]] = fill
    return child


def pmx_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """PMX : segment de p1, le reste de p2 avec résolution des conflits par la correspondance."""
    n = len(p1)
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = p2.copy()
    child[a:b + 1] = p1[a:b + 1]
    mapping = {int(p1[i]): int(p2[i]) for i in range(a, b + 1)}
    seg = set(mapping)
    for i in list(range(0, a)) + list(range(b + 1, n)):
        g = int(p2[i])
        while g in seg:
            g = mapping[g]
        child[i] = g
    return child


# ---------- Mutation ----------
def inversion_mutation(ind: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a, b = sorted(rng.choice(len(ind), size=2, replace=False))
    out = ind.copy()
    out[a:b + 1] = out[a:b + 1][::-1]
    return out


def swap_mutation(ind: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a, b = rng.choice(len(ind), size=2, replace=False)
    out = ind.copy()
    out[a], out[b] = out[b], out[a]
    return out


CROSSOVERS = {"OX": order_crossover, "PMX": pmx_crossover}
MUTATIONS = {"inversion": inversion_mutation, "swap": swap_mutation}
SELECTIONS = {"tournoi": tournament_selection, "roulette": roulette_selection}
