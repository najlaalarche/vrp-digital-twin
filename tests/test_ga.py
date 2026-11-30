"""Algorithme génétique : opérateurs et runs sur petites instances."""
import numpy as np

from core.constraints import validate
from optimization.genetic_algorithm import GAParams, run_ga
from optimization.operators import (inversion_mutation, order_crossover, pmx_crossover,
                                    swap_mutation)


def test_operators_preserve_permutations():
    rng = np.random.default_rng(0)
    genes = np.arange(1, 21)
    for _ in range(200):
        a, b = rng.permutation(genes), rng.permutation(genes)
        for child in (order_crossover(a, b, rng), pmx_crossover(a, b, rng),
                      swap_mutation(a, rng), inversion_mutation(a, rng)):
            assert sorted(child.tolist()) == genes.tolist()


def test_ga_returns_valid_feasible_solution(random_inst):
    sol, hist = run_ga(random_inst, GAParams(population=30, generations=40, seed=1))
    assert validate(random_inst, sol) == [] and sol.feasible
    assert all(b2 <= b1 + 1e-9 for b1, b2 in zip(hist["best"], hist["best"][1:]))
    assert np.isclose(hist["best"][-1], sol.objective)


def test_ga_is_reproducible(small):
    p = GAParams(population=20, generations=20, seed=5)
    assert run_ga(small, p)[0].routes == run_ga(small, GAParams(**vars(p)))[0].routes


def test_ga_patience_stop_reason(small):
    sol, hist = run_ga(small, GAParams(population=20, generations=500, patience=5, seed=2))
    assert len(hist["best"]) < 500
    assert "pas d'amélioration" in hist["stop_reason"]


def test_ga_pmx_roulette_swap(random_inst):
    p = GAParams(population=24, generations=15, crossover="PMX", selection="roulette",
                 mutation="swap", seed=3)
    sol, _ = run_ga(random_inst, p)
    assert [e for e in validate(random_inst, sol) if "capacité" not in e] == []
