"""Procédure Split (Prins, 2004) à flotte limitée."""
import itertools

import numpy as np

from core.objective_function import evaluate, penalty_weight
from optimization.genetic_algorithm import PopulationSplit
from tests.conftest import SMALL_COORDS, SMALL_DEMANDS, make_instance


def brute_force_split(inst, perm, K):
    """Meilleur découpage de perm en au plus K segments consécutifs (énumération)."""
    n, best = len(perm), np.inf
    lam, Q, D, q = penalty_weight(inst), max(inst.capacities), inst.dist_km, inst.demands
    for r in range(1, K + 1):
        for cuts in itertools.combinations(range(1, n), r - 1):
            b = (0,) + cuts + (n,)
            cost = 0.0
            for i, j in zip(b[:-1], b[1:]):
                seg = np.array([0] + list(perm[i:j]) + [0])
                cost += D[seg[:-1], seg[1:]].sum() + lam * max(0.0, q[perm[i:j]].sum() - Q)
            best = min(best, cost)
    return best


def test_split_matches_brute_force(small):
    rng = np.random.default_rng(0)
    split = PopulationSplit(small)
    split.W = small.n_customers            # aucune limite de longueur pour la comparaison
    pop = np.array([rng.permutation(np.arange(1, 9)) for _ in range(12)])
    vals, _, _ = split.run(pop)
    for p, v in zip(pop, vals):
        assert np.isclose(v, brute_force_split(small, p, 3))


def test_split_routes_cover_permutation_in_order(random_inst):
    split = PopulationSplit(random_inst)
    perm = np.random.default_rng(3).permutation(np.arange(1, 26))
    routes = split.routes_of(perm)
    assert len(routes) <= 4 and all(r[0] == 0 and r[-1] == 0 for r in routes)
    assert [c for r in routes for c in r[1:-1]] == perm.tolist()
    val, _, _ = split.run(perm[None, :])
    assert np.isclose(val[0], evaluate(random_inst, routes).objective)


def test_split_vectorised_equals_individual(random_inst):
    split = PopulationSplit(random_inst)
    pop = np.array([np.random.default_rng(s).permutation(np.arange(1, 26)) for s in range(8)])
    vals, _, _ = split.run(pop)
    for p, v in zip(pop, vals):
        assert np.isclose(split.run(p[None, :])[0][0], v)


def test_heterogeneous_fitness_is_common_objective():
    inst = make_instance(SMALL_COORDS, SMALL_DEMANDS, 10, 3, capacities=[14, 6, 6])
    split = PopulationSplit(inst)
    assert not split.homogeneous
    pop = np.array([np.random.default_rng(s).permutation(np.arange(1, 9)) for s in range(6)])
    vals, routes = split.evaluate_population(pop)
    for v, r in zip(vals, routes):
        assert np.isclose(v, evaluate(inst, r).objective)
