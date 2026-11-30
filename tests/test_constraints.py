"""Contraintes CVRP et fonction objectif commune."""
import itertools

import numpy as np
import pytest

from core.constraints import validate
from core.objective_function import assign_vehicles, evaluate, penalty_weight

ROUTES = [[0, 1, 2, 0], [0, 3, 4, 7, 0], [0, 5, 6, 8, 0]]


def test_valid_solution(small):
    sol = evaluate(small, ROUTES)
    assert sol.feasible and validate(small, sol) == []
    expected = sum(small.dist_km[np.array(r[:-1]), np.array(r[1:])].sum() for r in ROUTES)
    assert np.isclose(sol.distance_km, expected) and np.isclose(sol.objective, expected)


def test_missing_and_duplicate_customer(small):
    sol = evaluate(small, [[0, 1, 2, 0], [0, 3, 4, 7, 0], [0, 5, 6, 1, 0]])
    assert any("manquants" in e for e in validate(small, sol))


def test_route_must_start_and_end_at_depot(small):
    sol = evaluate(small, ROUTES)
    sol.routes[1] = [3, 4, 7, 0]
    assert any("dépôt" in e for e in validate(small, sol))


def test_capacity_violation_is_penalised(small):
    sol = evaluate(small, [[0, 1, 2, 3, 4, 0], [0, 5, 6, 0], [0, 7, 8, 0]])  # charge 14 > 10
    assert sol.excess == 4
    assert np.isclose(sol.objective, sol.distance_km + penalty_weight(small) * 4)
    assert any("capacité" in e for e in validate(small, sol))


def test_too_many_routes_rejected(small):
    with pytest.raises(ValueError):
        evaluate(small, [[0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 5, 6, 7, 8, 0]])


def test_sorted_assignment_is_optimal():
    rng = np.random.default_rng(1)
    for _ in range(50):
        caps = rng.integers(5, 20, 4).tolist()
        loads = rng.integers(0, 25, 3).astype(float).tolist()
        veh, ex = assign_vehicles(loads, caps)
        assert len(set(veh)) == 3
        brute = min(sum(max(0, ld - caps[v]) for ld, v in zip(loads, perm))
                    for perm in itertools.permutations(range(4), 3))
        assert np.isclose(ex, brute)
