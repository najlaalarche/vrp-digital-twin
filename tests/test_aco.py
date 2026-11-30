"""Colonie de fourmis CVRP : construction capacitaire et runs."""
import numpy as np
import pytest

from core.constraints import validate
from optimization.ant_colony import ACOParams, AntColonyCVRP, _routes_from_seq, run_aco
from tests.conftest import SMALL_COORDS, SMALL_DEMANDS, make_instance


def test_construction_respects_capacity_and_covers_all(random_inst):
    aco = AntColonyCVRP(random_inst, ACOParams(n_ants=15, seed=0))
    for seq in aco.construct():
        routes = _routes_from_seq(seq)
        assert sorted(c for r in routes for c in r[1:-1]) == list(range(1, 26))
        loads = [random_inst.demands[r[1:-1]].sum() for r in routes]
        assert all(ld <= 40 for ld in loads[:-1])     # seul le dernier véhicule peut déborder


def test_aco_returns_valid_feasible_solution(random_inst):
    sol, hist = run_aco(random_inst, ACOParams(n_ants=15, iterations=40, seed=1))
    assert validate(random_inst, sol) == [] and sol.feasible
    assert all(b2 <= b1 + 1e-9 for b1, b2 in zip(hist["best"], hist["best"][1:]))


def test_aco_is_reproducible(small):
    p = ACOParams(n_ants=10, iterations=15, seed=4)
    assert run_aco(small, p)[0].routes == run_aco(small, ACOParams(**vars(p)))[0].routes


def test_aco_heterogeneous_fleet():
    inst = make_instance(SMALL_COORDS, SMALL_DEMANDS, 10, 3, capacities=[14, 8, 8])
    sol, _ = run_aco(inst, ACOParams(n_ants=10, iterations=30, seed=0))
    assert validate(inst, sol) == []
    assert all(ld <= inst.capacities[v] for ld, v in zip(sol.loads, sol.vehicle_of_route))


@pytest.mark.parametrize("bad", [dict(rho=0.0), dict(rho=1.0), dict(alpha=0), dict(n_ants=0)])
def test_invalid_parameters_rejected(bad):
    with pytest.raises(ValueError):
        ACOParams(**bad).validate()


def test_tau0_auto_is_finite(small):
    assert np.isfinite(AntColonyCVRP(small, ACOParams()).tau0)
