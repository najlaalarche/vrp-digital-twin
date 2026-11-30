"""Réglage de l'AG ou de l'ACO du CVRP avec Optuna (TPESampler, objectif unique minimisé).

Chaque trial exécute l'algorithme réel sur 2 graines (par défaut) et renvoie l'objectif moyen
(distance OSRM + pénalité de capacité, fonction commune AG / ACO). Résultat : historique des trials
et importance des paramètres (fANOVA, ou PED-ANOVA si scikit-learn est absent).
"""
from __future__ import annotations

import logging
from typing import Callable

from core.models import CVRPInstance
from hpo.search_space import (DEFAULT_EVAL_SEEDS, HPOResult, Stopped, TrialRecord, check_algorithm,
                              evaluate, get_space, summarize)
from optimization.operators import RunControl

log = logging.getLogger(__name__)
DEFAULT_TRIALS = 20
MAX_TRIALS = 200


class OptunaUnavailable(RuntimeError):
    pass


def _import_optuna():
    try:
        import optuna
    except ImportError as e:
        raise OptunaUnavailable("Optuna n'est pas installé dans ce .venv "
                                "(.venv\\Scripts\\python.exe -m pip install optuna).") from e
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


def suggest(trial, space: dict) -> dict:
    values = {}
    for k, d in space.items():
        if d[0] == "int":
            values[k] = trial.suggest_int(k, d[1], d[2], step=d[3] if len(d) > 3 else 1)
        elif d[0] == "float":
            values[k] = round(trial.suggest_float(k, d[1], d[2]), 4)
        else:
            values[k] = trial.suggest_categorical(k, list(d[1]))
    return values


def param_importance(study, optuna) -> dict[str, float]:
    """Importance des paramètres ; {} si moins de 2 trials ou calcul impossible."""
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(done) < 2:
        return {}
    evaluators = []
    try:
        import sklearn  # noqa: F401
        evaluators.append(None)                       # fANOVA (défaut d'Optuna)
    except ImportError:
        pass
    if hasattr(optuna.importance, "PedAnovaImportanceEvaluator"):
        evaluators.append(optuna.importance.PedAnovaImportanceEvaluator())
    for ev in evaluators:
        try:
            imp = optuna.importance.get_param_importances(study, evaluator=ev)
            return {k: round(float(v), 4) for k, v in imp.items()}
        except Exception as e:  # noqa: BLE001  (paramètre constant, trop peu de trials…)
            log.info("Importance non calculable (%s) : %s", type(ev).__name__, e)
    return {}


class OptunaOptimizer:
    method = "Optuna (TPE)"

    def __init__(self, inst: CVRPInstance, algorithm: str, n_trials: int = DEFAULT_TRIALS,
                 seeds=DEFAULT_EVAL_SEEDS, sampler_seed: int = 42, space: dict | None = None,
                 fixed: dict | None = None, timeout_s: float | None = None):
        if not 1 <= n_trials <= MAX_TRIALS:
            raise ValueError(f"Le nombre de trials doit être compris entre 1 et {MAX_TRIALS}.")
        if not seeds:
            raise ValueError("Il faut au moins une graine d'évaluation par trial.")
        self.optuna = _import_optuna()
        self.inst, self.algorithm = inst, check_algorithm(algorithm)
        self.space = get_space(self.algorithm, space)
        self.fixed = dict(fixed or {})                # paramètres non réglés (ex. budget d'itérations)
        self.n_trials, self.seeds = n_trials, [int(s) for s in seeds]
        self.sampler_seed, self.timeout_s = sampler_seed, timeout_s
        self.control = RunControl()
        self.records: list[TrialRecord] = []

    def stop(self) -> None:
        self.control.stop()

    def run(self, on_trial: Callable[[TrialRecord, list[TrialRecord]], None] | None = None) -> HPOResult:
        optuna, outer = self.optuna, self

        def objective(trial):
            values = {**suggest(trial, outer.space), **outer.fixed}
            try:
                rec = evaluate(outer.inst, outer.algorithm, values, outer.seeds, trial.number,
                               outer.control)
            except Stopped:
                trial.study.stop()
                raise optuna.TrialPruned("arrêt demandé")
            trial.set_user_attr("distance_km", rec.distance_km)
            trial.set_user_attr("std", rec.std)
            outer.records.append(rec)
            if on_trial:
                on_trial(rec, list(outer.records))
            return rec.objective

        sampler = optuna.samplers.TPESampler(seed=self.sampler_seed,
                                             n_startup_trials=min(10, max(2, self.n_trials // 3)))
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout_s,
                       catch=(ValueError,))
        best = min(self.records, key=lambda r: r.objective) if self.records else None
        return HPOResult(self.method, self.algorithm,
                         {**best.params} if best else None, best, self.records,
                         param_importance(study, optuna), self.seeds, summarize(self.method, best),
                         stopped=self.control.stopped,
                         info={"sampler": "TPESampler", "sampler_seed": self.sampler_seed,
                               "fixed": self.fixed, "optuna": optuna.__version__})


def run_optuna(inst: CVRPInstance, algorithm: str, **kw) -> HPOResult:
    on_trial = kw.pop("on_trial", None)
    return OptunaOptimizer(inst, algorithm, **kw).run(on_trial)
