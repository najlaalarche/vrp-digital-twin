"""Ant System pour le CVRP (moteur vectorisé repris de TSP_40 et adapté).

Construction (toutes les fourmis en parallèle) : chaque fourmi part du dépôt avec le
véhicule 1 (flotte triée par capacité décroissante). Depuis i, elle choisit un client j
non visité DONT LA DEMANDE TIENT dans la capacité restante, avec
    p_ij = τ_ij^α · η_ij^β / Σ_l τ_il^α · η_il^β,   η_ij = 1 / d_ij.
Si aucun client ne tient, elle revient au dépôt et prend le véhicule suivant. Le dernier
véhicule accepte tous les clients restants (dépassement pénalisé par la fonction objectif
commune). Mise à jour : τ ← (1−ρ)·τ puis dépôt Q / f_k sur les arcs de chaque fourmi,
plus un renfort élitiste e·Q / f* sur la meilleure solution (Dorigo, 1996).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from core.constraints import validate
from core.models import CVRPInstance, Solution
from core.objective_function import evaluate
from optimization.operators import RunControl

IterCallback = Callable[[int, dict], None]


@dataclass
class ACOParams:
    n_ants: int = 30
    iterations: int = 200
    alpha: float = 1.0
    beta: float = 3.0
    rho: float = 0.1
    q: float = 1.0
    tau0: float = 0.0          # 0 = automatique : m / f(plus proche voisin)
    elitist: float = 1.0       # poids e du renfort élitiste (0 = Ant System pur)
    seed: int = 42

    def validate(self) -> None:
        if self.n_ants < 1 or self.iterations < 1:
            raise ValueError("Le nombre de fourmis et d'itérations doit être ≥ 1.")
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("α et β doivent être strictement positifs.")
        if not 0 < self.rho < 1:
            raise ValueError("ρ (évaporation) doit être strictement compris entre 0 et 1.")
        if self.q <= 0 or self.tau0 < 0 or self.elitist < 0:
            raise ValueError("Q doit être > 0, τ0 et e doivent être ≥ 0.")


def _routes_from_seq(seq: np.ndarray) -> list[list[int]]:
    routes, cur = [], [0]
    for v in seq[1:].tolist():
        if v == 0:
            if len(cur) > 1:
                routes.append(cur + [0])
            cur = [0]
        else:
            cur.append(v)
    return routes


class AntColonyCVRP:
    def __init__(self, inst: CVRPInstance, p: ACOParams):
        p.validate()
        self.inst, self.p = inst, p
        self.D = inst.dist_km
        self.N = inst.n_customers + 1
        self.dem = inst.demands
        self.caps = np.sort(np.array(inst.capacities, dtype=float))[::-1]
        self.rng = np.random.default_rng(p.seed)
        off = ~np.eye(self.N, dtype=bool)
        self.eta = np.where(off, 1.0 / np.maximum(self.D, 1e-3), 0.0)
        tau0 = p.tau0 or p.n_ants / evaluate(inst, self._greedy_routes()).objective
        self.tau0 = float(tau0)
        self.tau = np.full((self.N, self.N), self.tau0)
        np.fill_diagonal(self.tau, 0.0)

    def _greedy_routes(self) -> list[list[int]]:
        """Plus proche voisin capacitaire (pour τ0)."""
        left, routes, v = set(range(1, self.N)), [], 0
        while left:
            cap = self.caps[min(v, len(self.caps) - 1)]
            last = v >= len(self.caps) - 1
            r, cur = [0], 0
            while True:
                cand = [j for j in left if last or self.dem[j] <= cap]
                if not cand:
                    break
                cur = cand[int(np.argmin(self.D[cur, cand]))]
                r.append(cur)
                cap -= self.dem[cur]
                left.remove(cur)
            routes.append(r + [0])
            v += 1
        return routes

    def construct(self) -> np.ndarray:
        """Renvoie (m, L) : séquences de nœuds avec retours au dépôt (0), complétées par 0."""
        m, N, K = self.p.n_ants, self.N, len(self.caps)
        w_all = (self.tau ** self.p.alpha) * (self.eta ** self.p.beta)
        seq = np.zeros((m, N + K + 1), dtype=np.int64)
        pos = np.ones(m, dtype=np.int64)
        cur = np.zeros(m, dtype=np.int64)
        veh = np.zeros(m, dtype=np.int64)
        rem = np.full(m, self.caps[0])
        unv = np.ones((m, N), dtype=bool)
        unv[:, 0] = False
        rows = np.arange(m)
        while True:
            active = unv.any(axis=1)
            if not active.any():
                break
            last = veh >= K - 1
            feas = unv & ((self.dem[None, :] <= rem[:, None]) | last[:, None])
            has = feas.any(axis=1)
            back = active & ~has                      # retour au dépôt, véhicule suivant
            if back.any():
                rec = back & (cur != 0)
                seq[rows[rec], pos[rec]] = 0
                pos[rec] += 1
                veh[back] += 1
                rem[back] = self.caps[np.minimum(veh[back], K - 1)]
                cur[back] = 0
            mv = active & has
            if mv.any():
                a = rows[mv]
                w = w_all[cur[a]] * feas[a]
                tot = w.sum(axis=1)
                dead = ~(tot > 0)
                if dead.any():
                    w[dead] = feas[a][dead]
                cum = np.cumsum(w, axis=1)
                r = self.rng.random(len(a)) * cum[:, -1]
                nxt = np.argmax(cum > r[:, None], axis=1)
                seq[a, pos[a]] = nxt
                pos[a] += 1
                unv[a, nxt] = False
                rem[a] -= self.dem[nxt]
                cur[a] = nxt
        return seq

    def run(self, on_iter: IterCallback | None = None,
            control: RunControl | None = None) -> tuple[Solution, dict]:
        t0 = time.perf_counter()
        p, inst = self.p, self.inst
        best: Solution | None = None
        hist = {"best": [], "mean": [], "iter_best": [], "planned": p.iterations,
                "stop_reason": None}
        for it in range(1, p.iterations + 1):
            if control and control.stopped:
                hist["stop_reason"] = "arrêt demandé par l'utilisateur"
                break
            seqs = self.construct()
            sols = [evaluate(inst, _routes_from_seq(s)) for s in seqs]
            objs = np.array([s.objective for s in sols])
            self.tau *= (1.0 - p.rho)
            frm, to = seqs[:, :-1], seqs[:, 1:]
            mask = ~((frm == 0) & (to == 0))
            amount = np.repeat((p.q / objs)[:, None], frm.shape[1], axis=1)
            np.add.at(self.tau, (frm[mask], to[mask]), amount[mask])
            k = int(np.argmin(objs))
            improved = best is None or objs[k] < best.objective - 1e-9
            if improved:
                best = sols[k]
            if p.elitist > 0:
                for r in best.routes:
                    ra = np.asarray(r)
                    self.tau[ra[:-1], ra[1:]] += p.elitist * p.q / best.objective
            hist["best"].append(best.objective)
            hist["iter_best"].append(float(objs[k]))
            hist["mean"].append(float(objs.mean()))
            if on_iter:
                on_iter(it, {"best": best.objective, "mean": hist["mean"][-1],
                             "total": p.iterations, "routes": best.routes if improved else None})
        if best is None:
            best = evaluate(inst, self._greedy_routes())
        sol = evaluate(inst, best.routes, "ACO", {**asdict(p), "tau0_effectif": self.tau0},
                       time.perf_counter() - t0)
        errors = [e for e in validate(inst, sol) if "capacité" not in e]
        if errors:
            raise RuntimeError("Solution ACO invalide : " + " ; ".join(errors))
        return sol, hist


def run_aco(inst: CVRPInstance, p: ACOParams, on_iter: IterCallback | None = None,
            control: RunControl | None = None) -> tuple[Solution, dict]:
    return AntColonyCVRP(inst, p).run(on_iter, control)
