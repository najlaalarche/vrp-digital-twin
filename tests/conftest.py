"""Petites instances synthétiques (aucun appel OSRM)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.models import CVRPInstance, Node  # noqa: E402


def make_instance(coords, demands, capacity, k, capacities=None, asym=0.0, seed=0):
    nodes = [Node(idx=i, demand=int(d), bench_x=float(x), bench_y=float(y))
             for i, ((x, y), d) in enumerate(zip(coords, demands))]
    inst = CVRPInstance(name="test", nodes=nodes, capacity=capacity, n_vehicles=k,
                        capacities=list(capacities) if capacities else [])
    c = np.asarray(coords, dtype=float)
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    if asym:  # matrice asymétrique, comme OSRM
        d = d * (1 + asym * np.random.default_rng(seed).random(d.shape))
        np.fill_diagonal(d, 0.0)
    inst.dist_km, inst.dur_s = d, d * 120.0
    return inst


SMALL_COORDS = [(0, 0), (1, 5), (2, 6), (6, 1), (7, 2), (-4, -3), (-5, -1), (3, -6), (1, -7)]
SMALL_DEMANDS = [0, 3, 4, 2, 5, 3, 3, 2, 2]


@pytest.fixture
def small():
    """Dépôt + 8 clients, Q = 10, K = 3 (demande totale 24)."""
    return make_instance(SMALL_COORDS, SMALL_DEMANDS, 10, 3, asym=0.2)


@pytest.fixture
def random_inst():
    """Dépôt + 25 clients, Q = 40, K = 4."""
    rng = np.random.default_rng(7)
    coords = [(50, 50)] + [tuple(p) for p in rng.uniform(0, 100, (25, 2))]
    demands = [0] + rng.integers(1, 10, 25).tolist()
    return make_instance(coords, demands, 40, 4, asym=0.1)
