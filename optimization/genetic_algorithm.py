"""Algorithme génétique pour le CVRP : giant tour + Split (Prins, 2004).

Chromosome : permutation des n clients (« giant tour »). La procédure Split découpe
optimalement cette séquence en au plus K tournées consécutives (programmation dynamique
par couches k = 1..K), avec la même pénalité de capacité que la fonction objectif.
Split est vectorisé sur TOUTE la population (tableaux NumPy P × n).

Flotte hétérogène : la fitness de chaque individu est TOUJOURS la fonction objectif
commune (core/objective_function.py), identique à l'ACO. Pour une flotte homogène, la valeur
du Split lui est exactement égale. Pour une flotte hétérogène, Split est lancé avec plusieurs
profils de capacité par couche (plus grande capacité partout, capacités triées décroissantes,
croissantes) ; chaque découpage obtenu est réévalué par la fonction objectif commune
(affectation optimale des tournées aux véhicules) et le meilleur est retenu. Le découpage
est donc heuristique, mais la valeur de fitness est exacte.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from core.constraints import validate
from core.models import CVRPInstance, Solution
from core.objective_function import evaluate, penalty_weight
from optimization.operators import CROSSOVERS, MUTATIONS, SELECTIONS, RunControl

GenCallback = Callable[[int, dict], None]


@dataclass
class GAParams:
    population: int = 100
    generations: int = 300
    crossover: str = "OX"            # OX | PMX
    p_crossover: float = 0.9
    mutation: str = "inversion"      # inversion | swap
    p_mutation: float = 0.2
    selection: str = "tournoi"       # tournoi | roulette
    tournament_k: int = 3
    elitism: int = 2
    patience: int = 0                # arrêt si aucune amélioration pendant N générations (0 = off)
    seed: int = 42

    def validate(self) -> None:
        if self.population < 4:
            raise ValueError("La population doit compter au moins 4 individus.")
        if self.generations < 1:
            raise ValueError("Il faut au moins 1 génération.")
        if not 0 <= self.p_crossover <= 1 or not 0 <= self.p_mutation <= 1:
            raise ValueError("Les probabilités doivent être comprises entre 0 et 1.")
        if not 0 <= self.elitism < self.population:
            raise ValueError("L'élitisme doit être inférieur à la taille de la population.")
        if self.crossover not in CROSSOVERS or self.mutation not in MUTATIONS \
                or self.selection not in SELECTIONS:
            raise ValueError("Opérateur génétique inconnu.")


class PopulationSplit:
    """Split de Prins à flotte limitée (K couches), vectorisé sur la population."""

    def __init__(self, inst: CVRPInstance):
        self.D = inst.dist_km
        self.dem = inst.demands
        self.inst = inst
        caps = np.array(inst.capacities, dtype=float)
        self.K = len(caps)
        self.Q = float(caps.max())
        self.lam = penalty_weight(inst)
        self.homogeneous = bool(np.all(caps == caps[0]))
        desc = np.sort(caps)[::-1]
        self.profiles = [np.full(self.K, self.Q)] if self.homogeneous else             [np.full(self.K, self.Q), desc, desc[::-1]]
        n = inst.n_customers
        small = np.sort(self.dem[1:])
        fit = int(np.searchsorted(np.cumsum(small), 1.5 * self.Q, side="right"))
        self.W = int(min(n, max(fit, -(-n // self.K) + 1)))   # longueur max d'une tournée testée

    def run(self, S: np.ndarray, want_pred: bool = False, caps: np.ndarray | None = None):
        """DP par couches ; la couche k pénalise le dépassement de caps[k]."""
        caps = np.full(self.K, self.Q) if caps is None else caps
        P, n = S.shape
        D = self.D
        d0, db = D[0, S], D[S, 0]
        Pf = np.zeros((P, n))
        Pf[:, 1:] = np.cumsum(D[S[:, :-1], S[:, 1:]], axis=1)
        Cq = np.zeros((P, n + 1))
        Cq[:, 1:] = np.cumsum(self.dem[S], axis=1)
        V = np.full((P, n + 1), np.inf)
        V[:, 0] = 0.0
        ends = np.empty((self.K, P))
        preds = np.zeros((self.K, P, n + 1), dtype=np.int32) if want_pred else None
        for k in range(self.K):
            Vn = np.full((P, n + 1), np.inf)
            pk = preds[k] if want_pred else None
            for w in range(1, self.W + 1):
                i = np.arange(0, n - w + 1)
                j = i + w
                c = (V[:, i] + d0[:, i] + Pf[:, j - 1] - Pf[:, i] + db[:, j - 1]
                     + self.lam * np.maximum(0.0, Cq[:, j] - Cq[:, i] - caps[k]))
                cur = Vn[:, j]
                better = c < cur
                Vn[:, j] = np.where(better, c, cur)
                if want_pred:
                    pk[:, j] = np.where(better, i, pk[:, j])
            V = Vn
            ends[k] = V[:, n]
        return ends.min(axis=0), ends.argmin(axis=0), preds

    @staticmethod
    def _backtrack(perm: np.ndarray, preds: np.ndarray, p: int, kbest: int) -> list[list[int]]:
        j, routes = len(perm), []
        for k in range(kbest, -1, -1):
            i = int(preds[k, p, j])
            routes.append([0] + perm[i:j].tolist() + [0])
            j = i
        return routes[::-1]

    def evaluate_population(self, S: np.ndarray) -> tuple[np.ndarray, list[list[list[int]]] | None]:
        """Fitness exacte (fonction objectif commune) et, si hétérogène, tournées retenues."""
        if self.homogeneous:
            val, _, _ = self.run(S)
            return val, None
        best_val = np.full(len(S), np.inf)
        best_routes: list = [None] * len(S)
        for caps in self.profiles:
            _, kbest, preds = self.run(S, want_pred=True, caps=caps)
            for p in range(len(S)):
                routes = self._backtrack(S[p], preds, p, int(kbest[p]))
                f = evaluate(self.inst, routes).objective
                if f < best_val[p]:
                    best_val[p], best_routes[p] = f, routes
        return best_val, best_routes

    def routes_of(self, perm: np.ndarray) -> list[list[int]]:
        if self.homogeneous:
            _, kbest, preds = self.run(perm[None, :], want_pred=True)
            return self._backtrack(perm, preds, 0, int(kbest[0]))
        return self.evaluate_population(perm[None, :])[1][0]


def _nearest_neighbour_perm(D: np.ndarray, n: int) -> np.ndarray:
    seq, left, cur = [], set(range(1, n + 1)), 0
    while left:
        cand = list(left)
        cur = cand[int(np.argmin(D[cur, cand]))]
        seq.append(cur)
        left.remove(cur)
    return np.array(seq, dtype=np.int64)


def run_ga(inst: CVRPInstance, p: GAParams, on_gen: GenCallback | None = None,
           control: RunControl | None = None) -> tuple[Solution, dict]:
    p.validate()
    t0 = time.perf_counter()
    rng = np.random.default_rng(p.seed)
    n = inst.n_customers
    split = PopulationSplit(inst)
    genes = np.arange(1, n + 1, dtype=np.int64)
    pop = np.array([rng.permutation(genes) for _ in range(p.population)])
    pop[0] = _nearest_neighbour_perm(inst.dist_km, n)     # une graine heuristique
    obj, _ = split.evaluate_population(pop)
    cx, mut, sel = CROSSOVERS[p.crossover], MUTATIONS[p.mutation], SELECTIONS[p.selection]
    hist = {"best": [], "mean": [], "iter_best": [], "planned": p.generations,
            "stop_reason": None}
    best_val, best_perm, since = np.inf, pop[0], 0

    for g in range(1, p.generations + 1):
        if control and control.stopped:
            hist["stop_reason"] = "arrêt demandé par l'utilisateur"
            break
        fit = 1.0 / obj
        order = np.argsort(obj)
        children = [pop[i].copy() for i in order[:p.elitism]]
        while len(children) < p.population:
            if p.selection == "tournoi":
                a, b = sel(fit, rng, p.tournament_k), sel(fit, rng, p.tournament_k)
            else:
                a, b = sel(fit, rng), sel(fit, rng)
            child = cx(pop[a], pop[b], rng) if rng.random() < p.p_crossover else pop[a].copy()
            if rng.random() < p.p_mutation:
                child = mut(child, rng)
            children.append(child)
        pop = np.array(children)
        obj, _ = split.evaluate_population(pop)
        k = int(np.argmin(obj))
        if obj[k] < best_val - 1e-9:
            best_val, best_perm, since = float(obj[k]), pop[k].copy(), 0
        else:
            since += 1
        hist["best"].append(best_val)
        hist["iter_best"].append(float(obj[k]))
        hist["mean"].append(float(obj[np.isfinite(obj)].mean()))
        if on_gen:
            on_gen(g, {"best": best_val, "mean": hist["mean"][-1], "total": p.generations,
                       "routes": split.routes_of(best_perm) if since == 0 else None})
        if p.patience and since >= p.patience:
            hist["stop_reason"] = f"arrêt : pas d'amélioration depuis {since} générations"
            break

    sol = evaluate(inst, split.routes_of(best_perm), "AG", asdict(p), time.perf_counter() - t0)
    errors = [e for e in validate(inst, sol) if "capacité" not in e]
    if errors:
        raise RuntimeError("Solution AG invalide : " + " ; ".join(errors))
    return sol, hist
