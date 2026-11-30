"""Espaces de recherche communs (Optuna, KerasTuner, agents) et évaluation multi-graines.

Chaque trial lance l'AG ou l'ACO RÉELS du projet sur l'instance chargée, avec la même fonction
objectif (core/objective_function.py) : la valeur minimisée est l'objectif moyen (distance + pénalité
de capacité) sur plusieurs graines. Aucun appel OSRM : la matrice est déjà dans l'instance.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from core.models import CVRPInstance
from optimization.ant_colony import ACOParams, run_aco
from optimization.genetic_algorithm import GAParams, run_ga
from optimization.operators import RunControl

GA, ACO = "AG", "ACO"
ALGORITHMS = (GA, ACO)
DEFAULT_EVAL_SEEDS = (11, 23)          # 2 graines par trial

# Domaine : ("int", lo, hi, step) | ("float", lo, hi) | ("cat", (choix…))
SPACES: dict[str, dict[str, tuple]] = {
    GA: {
        "population": ("int", 20, 200, 10),
        "generations": ("int", 50, 500, 50),
        "crossover": ("cat", ("OX", "PMX")),
        "p_crossover": ("float", 0.6, 1.0),
        "mutation": ("cat", ("inversion", "swap")),
        "p_mutation": ("float", 0.01, 0.5),
        "selection": ("cat", ("tournoi", "roulette")),
        "tournament_k": ("int", 2, 7, 1),
        "elitism": ("int", 0, 10, 1),
    },
    ACO: {
        "n_ants": ("int", 10, 100, 5),
        "iterations": ("int", 50, 500, 50),
        "alpha": ("float", 0.5, 3.0),
        "beta": ("float", 1.0, 6.0),
        "rho": ("float", 0.05, 0.9),
        "elitist": ("float", 0.0, 5.0),
    },
}

DESCRIPTIONS = {
    "population": "taille de la population", "generations": "nombre de générations",
    "crossover": "croisement (OX ou PMX)", "p_crossover": "probabilité de croisement",
    "mutation": "mutation (inversion ou swap)", "p_mutation": "probabilité de mutation",
    "selection": "sélection (tournoi ou roulette)", "tournament_k": "taille du tournoi",
    "elitism": "nombre d'élites conservées", "n_ants": "nombre de fourmis",
    "iterations": "nombre d'itérations", "alpha": "α, poids de la phéromone",
    "beta": "β, poids de la visibilité 1/d", "rho": "ρ, évaporation",
    "elitist": "e, poids du renfort élitiste",
}


class Stopped(RuntimeError):
    """Recherche interrompue par l'utilisateur."""


def check_algorithm(algorithm: str) -> str:
    a = str(algorithm).strip().upper()
    a = {"GA": GA, "AG": GA, "ACO": ACO}.get(a, a)
    if a not in ALGORITHMS:
        raise ValueError(f"Algorithme inconnu : {algorithm!r} (attendu AG ou ACO).")
    return a


def get_space(algorithm: str, space: dict | None = None) -> dict:
    return dict(space) if space is not None else dict(SPACES[check_algorithm(algorithm)])


def space_text(algorithm: str, space: dict | None = None) -> str:
    """Domaine lisible (prompts des agents, interface)."""
    out = []
    for k, d in get_space(algorithm, space).items():
        if d[0] == "cat":
            out.append(f"- {k} ({DESCRIPTIONS.get(k, k)}) : un de {list(d[1])}")
        elif d[0] == "int":
            out.append(f"- {k} ({DESCRIPTIONS.get(k, k)}) : entier entre {d[1]} et {d[2]}")
        else:
            out.append(f"- {k} ({DESCRIPTIONS.get(k, k)}) : réel entre {d[1]} et {d[2]}")
    return "\n".join(out)


def snap(dom: tuple, value):
    """Ramène une valeur numérique dans le domaine (secours Python uniquement, jamais pour un agent)."""
    if dom[0] == "cat":
        return value if value in dom[1] else dom[1][0]
    lo, hi = dom[1], dom[2]
    v = float(np.clip(float(value), lo, hi))
    if dom[0] == "int":
        step = dom[3] if len(dom) > 3 else 1
        return int(min(hi, lo + round((v - lo) / step) * step))
    return round(v, 3)


def make_params(algorithm: str, values: dict, seed: int = 42) -> GAParams | ACOParams:
    """Construit et valide GAParams / ACOParams à partir d'un dictionnaire (clés inconnues ignorées)."""
    cls = GAParams if check_algorithm(algorithm) == GA else ACOParams
    names = {f.name for f in fields(cls)}
    p = cls(**{k: v for k, v in values.items() if k in names and k != "seed"}, seed=int(seed))
    if isinstance(p, GAParams) and p.elitism >= p.population:
        p.elitism = max(0, p.population - 1)
    p.validate()
    return p


def params_dict(p) -> dict:
    return asdict(p)


@dataclass
class TrialRecord:
    number: int
    params: dict
    seeds: list[int]
    objectives: list[float]
    distances_km: list[float]
    feasible: list[bool]
    time_s: float
    extra: dict = field(default_factory=dict)

    @property
    def objective(self) -> float:
        return float(np.mean(self.objectives))

    @property
    def std(self) -> float:
        return float(np.std(self.objectives))

    @property
    def distance_km(self) -> float:
        return float(np.mean(self.distances_km))

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(objective=self.objective, std=self.std, distance_km=self.distance_km)
        return d


def evaluate(inst: CVRPInstance, algorithm: str, values: dict, seeds, number: int = 0,
             control: RunControl | None = None) -> TrialRecord:
    """Lance l'algorithme une fois par graine et agrège les résultats."""
    algorithm = check_algorithm(algorithm)
    runner = run_ga if algorithm == GA else run_aco
    objs, dists, feas = [], [], []
    t0 = time.perf_counter()
    for s in seeds:
        if control is not None and control.stopped:
            raise Stopped("Recherche arrêtée par l'utilisateur.")
        sol, _ = runner(inst, make_params(algorithm, values, s), None, control)
        objs.append(float(sol.objective))
        dists.append(float(sol.distance_km))
        feas.append(bool(sol.feasible))
    if control is not None and control.stopped:
        raise Stopped("Recherche arrêtée par l'utilisateur.")
    return TrialRecord(number, dict(values), list(seeds), objs, dists, feas,
                       (time.perf_counter() - t0) / max(1, len(seeds)))


@dataclass
class HPOResult:
    method: str
    algorithm: str
    best_params: dict | None            # dictionnaire complet pour make_params
    best: TrialRecord | None
    records: list[TrialRecord]
    importance: dict[str, float]
    seeds: list[int]
    summary: str
    stopped: bool = False
    info: dict = field(default_factory=dict)

    def history(self) -> list[dict]:
        """Historique : n° de trial, objectif, meilleur courant (pour la courbe)."""
        out, best = [], float("inf")
        for r in self.records:
            best = min(best, r.objective)
            out.append({"trial": r.number, "objective": r.objective, "best_so_far": best,
                        "distance_km": r.distance_km, "time_s": r.time_s, "params": r.params})
        return out


def summarize(method: str, best: TrialRecord | None) -> str:
    if best is None:
        return "Aucun trial terminé."
    ps = ", ".join(f"{k}={v}" for k, v in best.params.items())
    return (f"{method} — meilleur trial #{best.number} : {ps}.\n"
            f"Objectif moyen sur {len(best.seeds)} graine(s) {best.seeds} : {best.objective:.2f} "
            f"(écart-type {best.std:.2f}), distance moyenne {best.distance_km:.2f} km, "
            f"{sum(best.feasible)}/{len(best.feasible)} solution(s) réalisable(s), "
            f"{best.time_s:.2f} s par run.")
