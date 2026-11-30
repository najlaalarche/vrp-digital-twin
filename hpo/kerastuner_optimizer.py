"""Réglage de l'AG ou de l'ACO du CVRP avec le moteur de recherche de KerasTuner (RandomSearch).

Aucun réseau de neurones : un Tuner personnalisé surcharge run_trial, qui lit les hyperparamètres
proposés par l'oracle, lance l'AG ou l'ACO réel sur plusieurs graines et renvoie l'objectif moyen
(objectif unique, minimisé).

Gestion du backend reprise de TSP_40 : Keras 3 exige un backend à l'import. KERAS_BACKEND est fixé
ICI, avant tout import de keras : valeur du .env si présente, sinon le premier installé parmi
torch (PyTorch CPU), jax, tensorflow. Le backend ne sert qu'à importer KerasTuner.
"""
from __future__ import annotations

import importlib.util
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

import config.settings  # noqa: F401  (charge .env, dont un éventuel KERAS_BACKEND)
from config.settings import CACHE_DIR
from core.models import CVRPInstance
from hpo.search_space import (DEFAULT_EVAL_SEEDS, HPOResult, Stopped, TrialRecord, check_algorithm,
                              evaluate, get_space, summarize)
from optimization.operators import RunControl

DEFAULT_TRIALS = 15
MAX_TRIALS = 100
ORACLES = ("RandomSearch",)
BACKENDS = ("torch", "jax", "tensorflow")   # ordre de préférence
WORK_DIR = CACHE_DIR / "kerastuner"


def choose_backend() -> str | None:
    """Fixe KERAS_BACKEND avant l'import de keras : .env, sinon torch → jax → tensorflow installé."""
    current = os.environ.get("KERAS_BACKEND", "").strip()
    if current:
        return current
    for b in BACKENDS:
        if importlib.util.find_spec(b) is not None:
            os.environ["KERAS_BACKEND"] = b
            return b
    return None


class KerasTunerUnavailable(RuntimeError):
    pass


def _import_kt():
    backend = choose_backend()
    try:
        import keras_tuner as kt
    except Exception as e:  # noqa: BLE001  (bibliothèque ou backend Keras absent)
        raise KerasTunerUnavailable(
            "KerasTuner n'est pas utilisable dans ce .venv.\n\n"
            f"Détail : {type(e).__name__} : {e}\n\n"
            f"Backend Keras essayé : {backend or 'aucun installé'}. Keras 3 a besoin de PyTorch, JAX ou "
            "TensorFlow. Installation conseillée :\n"
            ".venv\\Scripts\\python.exe -m pip install keras-tuner torch "
            "--extra-index-url https://download.pytorch.org/whl/cpu") from e
    return kt


def check_available() -> str:
    return _import_kt().__version__


def _declare(hp, space: dict) -> dict:
    values = {}
    for k, d in space.items():
        if d[0] == "int":
            values[k] = hp.Int(k, d[1], d[2], step=d[3] if len(d) > 3 else 1)
        elif d[0] == "float":
            values[k] = round(hp.Float(k, d[1], d[2]), 4)
        else:
            values[k] = hp.Choice(k, list(d[1]))
    return values


class KerasTunerOptimizer:
    method = "KerasTuner (RandomSearch)"

    def __init__(self, inst: CVRPInstance, algorithm: str, n_trials: int = DEFAULT_TRIALS,
                 seeds=DEFAULT_EVAL_SEEDS, oracle_seed: int = 42, space: dict | None = None,
                 fixed: dict | None = None, oracle: str = "RandomSearch",
                 workdir: str | Path | None = None):
        if not 1 <= n_trials <= MAX_TRIALS:
            raise ValueError(f"Le nombre de trials doit être compris entre 1 et {MAX_TRIALS}.")
        if not seeds:
            raise ValueError("Il faut au moins une graine d'évaluation par trial.")
        if oracle not in ORACLES:
            raise ValueError(f"Oracle inconnu : {oracle}.")
        self.kt = _import_kt()
        self.inst, self.algorithm = inst, check_algorithm(algorithm)
        self.space = get_space(self.algorithm, space)
        self.fixed = dict(fixed or {})
        self.n_trials, self.seeds, self.oracle_seed = n_trials, [int(s) for s in seeds], oracle_seed
        self.workdir = Path(workdir) if workdir else WORK_DIR
        self.control = RunControl()
        self._stop = threading.Event()
        self.records: list[TrialRecord] = []

    def stop(self) -> None:
        self._stop.set()
        self.control.stop()

    def run(self, on_trial: Callable[[TrialRecord, list[TrialRecord]], None] | None = None) -> HPOResult:
        kt, outer = self.kt, self

        class CVRPTuner(kt.Tuner):
            def run_trial(self, trial, *args, **kwargs):
                if outer._stop.is_set():
                    raise kt.errors.FatalError("Recherche arrêtée par l'utilisateur.")
                values = {**_declare(trial.hyperparameters, outer.space), **outer.fixed}
                try:
                    rec = evaluate(outer.inst, outer.algorithm, values, outer.seeds,
                                   len(outer.records), outer.control)
                except Stopped:
                    raise kt.errors.FatalError("Recherche arrêtée par l'utilisateur.")
                rec.extra = {"keras_trial_id": trial.trial_id}
                outer.records.append(rec)
                if on_trial:
                    on_trial(rec, list(outer.records))
                return {"objective": rec.objective, "distance_km": rec.distance_km}

        oracle = kt.oracles.RandomSearchOracle(objective=kt.Objective("objective", direction="min"),
                                               max_trials=self.n_trials, seed=self.oracle_seed)
        tuner = CVRPTuner(oracle=oracle, directory=str(self.workdir),
                          project_name=f"{self.algorithm.lower()}_{datetime.now():%Y%m%d_%H%M%S_%f}",
                          overwrite=True)
        try:
            tuner.search(verbose=0)
        except kt.errors.FatalError:
            if not self._stop.is_set():
                raise
        best = min(self.records, key=lambda r: r.objective) if self.records else None
        return HPOResult(self.method, self.algorithm, {**best.params} if best else None, best,
                         self.records, {}, self.seeds, summarize(self.method, best),
                         stopped=self._stop.is_set(),
                         info={"oracle": "RandomSearchOracle", "oracle_seed": self.oracle_seed,
                               "objective": "objectif moyen (min)", "fixed": self.fixed,
                               "keras_backend": os.environ.get("KERAS_BACKEND"),
                               "note": "KerasTuner ne calcule pas d'importance des paramètres."})


def run_kerastuner(inst: CVRPInstance, algorithm: str, **kw) -> HPOResult:
    on_trial = kw.pop("on_trial", None)
    return KerasTunerOptimizer(inst, algorithm, **kw).run(on_trial)
