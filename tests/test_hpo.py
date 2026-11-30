"""HPO : espace de recherche, Optuna, KerasTuner et get_config (petite instance synthétique)."""
import pytest

from hpo.hpo_manager import get_config, normalize_mode
from hpo.search_space import ACO, GA, evaluate, make_params
from optimization.ant_colony import ACOParams
from optimization.genetic_algorithm import GAParams, run_ga

GA_SPACE = {"population": ("int", 6, 12, 2), "p_mutation": ("float", 0.05, 0.4),
            "crossover": ("cat", ("OX", "PMX"))}
ACO_SPACE = {"n_ants": ("int", 3, 6, 1), "beta": ("float", 1.0, 5.0), "rho": ("float", 0.05, 0.5)}
GA_FIXED, ACO_FIXED = {"generations": 6}, {"iterations": 5}


def test_make_params_and_evaluate(small):
    p = make_params("GA", {"population": 8, "generations": 4, "elitism": 20, "inconnu": 1}, seed=3)
    assert isinstance(p, GAParams) and p.seed == 3 and p.elitism == 7
    rec = evaluate(small, GA, {"population": 8, "generations": 4}, [1, 2])
    assert len(rec.objectives) == 2 and rec.objective > 0
    with pytest.raises(ValueError):
        make_params(ACO, {"rho": 1.5})
    with pytest.raises(ValueError):
        make_params("XYZ", {})


def test_optuna_ga_history_and_importance(small):
    cfg = get_config("Optuna", "AG", small, n_trials=5, space=GA_SPACE, fixed=GA_FIXED, seed=7)
    res = cfg.report
    assert isinstance(cfg.params, GAParams) and cfg.params.seed == 7 and cfg.params.generations == 6
    assert len(res.records) == 5 and all(r.seeds == [11, 23] for r in res.records)
    hist = cfg.details["history"]
    assert [h["trial"] for h in hist] == list(range(5))
    assert all(b2 <= b1 for b1, b2 in zip([h["best_so_far"] for h in hist], [h["best_so_far"] for h in hist][1:]))
    assert res.best.objective == min(r.objective for r in res.records)
    assert set(res.importance) <= set(GA_SPACE) and res.importance
    run_ga(small, cfg.params)          # la configuration est directement utilisable


def test_optuna_aco(small):
    cfg = get_config("optuna", "ACO", small, n_trials=3, space=ACO_SPACE, fixed=ACO_FIXED)
    assert isinstance(cfg.params, ACOParams) and 3 <= cfg.params.n_ants <= 6 and cfg.params.iterations == 5


@pytest.mark.parametrize("algo,space,fixed", [(GA, GA_SPACE, GA_FIXED), (ACO, ACO_SPACE, ACO_FIXED)])
def test_kerastuner_runs_real_algorithms(small, tmp_path, algo, space, fixed):
    cfg = get_config("KerasTuner", algo, small, n_trials=3, space=space, fixed=fixed, workdir=tmp_path)
    res = cfg.report
    assert len(res.records) == 3 and res.info["keras_backend"]
    assert all("keras_trial_id" in r.extra for r in res.records)
    assert cfg.params.seed == 42


def test_manual_mode_and_errors(small):
    cfg = get_config("Manuel", "ACO", manual=ACOParams(n_ants=7, seed=5))
    assert cfg.params.n_ants == 7 and cfg.params.seed == 5 and not cfg.requires_human_validation
    with pytest.raises(ValueError):
        normalize_mode("magie")
    with pytest.raises(ValueError):
        get_config("Optuna", "AG", None)
