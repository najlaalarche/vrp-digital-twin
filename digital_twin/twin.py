"""API du jumeau numérique (à appeler depuis l'onglet 2) :

    twin = DigitalTwin(inst, solution)          # géométries lues dans le cache OSRM
    twin.start(); twin.tick(real_dt) / twin.step(); twin.pause(); twin.set_speed(120)
    twin.inject(Congestion(multiplier=2, zone=(lat, lon, 1.0)))  -> impact (dict)
    twin.inject(UrgentCustomer(customer=12))                    -> impact (dict)
    twin.reoptimize("AG" | "ACO", params=None)                  -> rapport (dict)
    twin.state()                                                -> état + KPI + événements

Ré-optimisation (heuristique documentée) : les clients non livrés et non engagés forment
un sous-problème CVRP (dépôt + ces clients, capacités = marchandise disponible de chaque
véhicule : charge à bord moins le client engagé, ou capacité pleine au dépôt). Il est
résolu par l'AG ou l'ACO existants (fonction objectif commune), puis chaque tournée est
affectée au véhicule qui la commence au moindre coût réel depuis sa position (glouton,
deux sens de parcours testés). Le plan n'est appliqué que s'il réduit la distance restante
projetée ou le nombre de clients non affectés.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from core.models import CVRPInstance, Node, Solution
from core.objective_function import evaluate
from digital_twin.disruptions import Congestion, Disruption, UrgentCustomer
from digital_twin.events import Event
from digital_twin.kpi_engine import EmissionModel, compute_kpis
from digital_twin.simulation_engine import (DONE, EN_ROUTE, IDLE, RETURNING, SERVICE, WAITING,
                                            SimConfig, SimulationEngine)

SIMULATED_BANNER = "Perturbations SIMULÉES — aucune donnée de trafic réelle"


class DigitalTwin:
    def __init__(self, inst: CVRPInstance, solution: Solution | list[list[int]],
                 geometries: list[dict | None] | None = None, config: SimConfig | None = None,
                 emissions: EmissionModel | None = None):
        self.eng = SimulationEngine(inst, solution, geometries, config)
        self.em = emissions or EmissionModel()
        self.disruptions: list[dict] = []
        self.lock = threading.RLock()

    # ------------------------------------------------------------- contrôle
    def start(self) -> None:
        with self.lock:
            self.eng.start()

    def pause(self) -> None:
        with self.lock:
            self.eng.pause()

    def set_speed(self, speed: float) -> None:
        with self.lock:
            self.eng.set_speed(speed)

    def set_time_step(self, dt_s: float) -> None:
        with self.lock:
            self.eng.set_time_step(dt_s)

    def step(self, dt_s: float | None = None) -> None:
        with self.lock:
            self.eng.step(dt_s)

    def tick(self, real_dt_s: float) -> None:
        with self.lock:
            self.eng.tick(real_dt_s)

    def run_to_end(self, max_s: float = 7 * 86400) -> None:
        with self.lock:
            while not self.eng.finished and self.eng.t < max_s:
                self.eng.advance(3600.0)

    def state(self, with_paths: bool = False) -> dict:
        with self.lock:
            s = self.eng.state(with_paths)
            s["kpi"] = compute_kpis(self.eng, self.em)
            s["events"] = self.eng.log.last(50)
            s["disruptions"] = list(self.disruptions)
            s["simulated_banner"] = SIMULATED_BANNER
            return s

    # ------------------------------------------------------------- perturbations
    def inject(self, d: Disruption) -> dict:
        with self.lock:
            eng = self.eng
            before = eng.projection()
            if isinstance(d, Congestion):
                mask = eng.congestion.add(d, eng.t, eng.geo.lat, eng.geo.lon)
                extra = {"arcs_touches": int(mask.sum())}
            elif isinstance(d, UrgentCustomer):
                extra = self._urgent(d.customer)
            else:
                raise ValueError(f"Perturbation non gérée dans cette version : {type(d).__name__}")
            after = eng.projection()
            impact = {**extra, **_impact(before, after)}
            if isinstance(d, UrgentCustomer):
                impact["eta_client_avant_s"] = _eta(before, d.customer)
                impact["eta_client_apres_s"] = _eta(after, d.customer)
            rec = {"t_s": eng.t, "type": type(d).__name__, "label": d.label, "simulated": True,
                   "impact": impact}
            self.disruptions.append(rec)
            eng.log.add(Event(eng.t, "perturbation", d.label, rec, simulated=True))
            eng.version += 1
            return rec

    def _urgent(self, c: int) -> dict:
        eng = self.eng
        if not 1 <= c <= eng.inst.n_customers:
            raise ValueError(f"Client {c} inexistant.")
        if c in eng.delivered_at:
            raise ValueError(f"Le client {c} est déjà livré.")
        eng.urgent.add(c)
        for v in eng.vehicles:
            if eng.committed(v) == c:
                return {"vehicule": v.vid + 1, "action": "déjà en cours de livraison"}
        origin = next((v for v in eng.vehicles if c in v.plan), None)
        if origin:
            origin.plan.remove(c)
        elif c in eng.unassigned:
            eng.unassigned.remove(c)
        f = lambda i, j: eng.congestion.factor(i, j, eng.t)  # noqa: E731
        best, best_eta = None, np.inf
        for v in eng.vehicles:
            if eng.spare_load(v) < eng.dem[c]:
                continue
            if v.status in (EN_ROUTE, RETURNING):
                free = (1 - v.leg_frac) * v.leg_dur_s * f(v.at_node, v.to_node)
                node = v.to_node
                free += eng.cfg.service_time_s if v.status == EN_ROUTE else 0.0
            elif v.status == SERVICE:
                free, node = v.service_left_s, v.at_node
            else:
                free, node = 0.0, v.at_node
            eta = free + eng.dur[node, c] * f(node, c)
            if eta < best_eta:
                best, best_eta = v, eta
        if best is None:
            if origin:
                origin.plan.insert(0, c)
                return {"vehicule": origin.vid + 1, "action": "avancé en tête (aucun autre véhicule n'a la "
                                                              "marchandise disponible)"}
            eng.unassigned.append(c)
            return {"vehicule": None, "action": "non affecté : marchandise disponible insuffisante"}
        best.plan.insert(0, c)
        return {"vehicule": best.vid + 1,
                "action": "inséré en prochain arrêt" + (" (réaffecté)" if best is not origin else "")}

    # ------------------------------------------------------------- ré-optimisation
    def reoptimize(self, algorithm: str = "AG", params=None, on_progress=None, control=None,
                   force: bool = False) -> dict:
        """Ré-optimise les clients non encore livrés. Bloquant : à lancer dans un QThread."""
        with self.lock:
            self.eng.pause()
            snap = self._snapshot()
        if not snap["pool"]:
            return {"applied": False, "message": "Aucun client restant à ré-optimiser."}
        t0 = time.perf_counter()
        routes = self._solve(snap, algorithm.upper(), params, on_progress, control)
        elapsed = time.perf_counter() - t0
        with self.lock:
            eng = self.eng
            if eng.version != snap["version"]:
                return {"applied": False, "message": "L'état a changé pendant le calcul : relancez."}
            plans, dropped = self._assign(snap, routes)
            before = eng.projection()
            old = ([list(v.plan) for v in eng.vehicles], list(eng.unassigned))
            for v in eng.vehicles:
                v.plan = plans.get(v.vid, [])
            eng.unassigned = dropped
            after = eng.projection()
            better = (after["unassigned"] < before["unassigned"]
                      or (after["unassigned"] == before["unassigned"]
                          and after["remaining_km"] < before["remaining_km"] - 1e-6))
            applied = better or force
            if not applied:
                for v, p in zip(eng.vehicles, old[0]):
                    v.plan = p
                eng.unassigned = old[1]
            rep = {"applied": applied, "algorithm": algorithm.upper(), "elapsed_s": elapsed,
                   "n_customers": len(snap["pool"]), "simulated_context": True,
                   "impact": _impact(before, after),
                   "message": ("Nouveau plan appliqué." if applied else
                               "Plan actuel conservé (la ré-optimisation ne l'améliore pas).")}
            eng.log.add(Event(eng.t, "reoptimisation", f"Ré-optimisation {algorithm.upper()} : "
                              + rep["message"], rep, simulated=True))
            eng.version += 1
            return rep

    def _snapshot(self) -> dict:
        eng = self.eng
        starts, caps, pool = {}, {}, list(eng.unassigned)
        for v in eng.vehicles:
            c = eng.committed(v)
            if c:
                starts[v.vid], caps[v.vid] = c, v.load - float(eng.dem[c])
            else:
                starts[v.vid], caps[v.vid] = 0, v.capacity
            pool += v.plan
        return {"version": eng.version, "starts": starts, "caps": caps, "pool": pool,
                "t": eng.t, "factor": eng.congestion.factor}

    def _solve(self, snap, algo, params, on_progress, control) -> list[list[int]]:
        from optimization.ant_colony import ACOParams, run_aco
        from optimization.genetic_algorithm import GAParams, run_ga
        eng, pool = self.eng, snap["pool"]
        idx = np.array([0] + pool)
        dem_min = float(eng.dem[pool].min())
        caps = sorted((int(c) for c in snap["caps"].values() if c >= dem_min), reverse=True)
        if not caps:
            return []
        nodes = [Node(idx=k, demand=int(eng.dem[g]), bench_x=eng.inst.nodes[g].bench_x,
                      bench_y=eng.inst.nodes[g].bench_y, lat=eng.inst.nodes[g].lat,
                      lon=eng.inst.nodes[g].lon) for k, g in enumerate(idx)]
        sub = CVRPInstance(name=f"{eng.inst.name}-reopt", nodes=nodes, capacity=caps[0],
                           n_vehicles=len(caps), capacities=caps)
        # objectif commun = distance OSRM (comme le plan initial) ; la congestion n'agit que sur les durées
        sub.dist_km = eng.dist[np.ix_(idx, idx)]
        sub.dur_s = eng.dur[np.ix_(idx, idx)]
        if len(pool) < 3:
            sub_routes = [[0, k, 0] for k in range(1, len(idx))]
        elif algo == "ACO":
            p = params or ACOParams(n_ants=20, iterations=80)
            sub_routes = run_aco(sub, p, on_progress, control)[0].routes
        elif algo == "AG":
            p = params or GAParams(population=60, generations=150, patience=40)
            sub_routes = run_ga(sub, p, on_progress, control)[0].routes
        else:
            raise ValueError("Algorithme inconnu : choisissez « AG » ou « ACO ».")
        return [[int(idx[k]) for k in r] for r in sub_routes]

    def _assign(self, snap, routes) -> tuple[dict[int, list[int]], list[int]]:
        """Affecte gloutonnement chaque tournée [0, …, 0] au véhicule le moins coûteux."""
        eng, D = self.eng, self.eng.dist
        cands = []
        for ri, r in enumerate(routes):
            cust = r[1:-1]
            load = float(eng.dem[cust].sum())
            for vid, s in snap["starts"].items():
                if load > snap["caps"][vid] + 1e-9:
                    continue
                for seq in (cust, cust[::-1]):
                    path = [s] + seq + [0]
                    cost = float(D[path[:-1], path[1:]].sum())
                    cands.append((cost, ri, vid, seq))
        cands.sort(key=lambda x: x[0])
        plans, used_r, used_v = {}, set(), set()
        for cost, ri, vid, seq in cands:
            if ri in used_r or vid in used_v:
                continue
            plans[vid] = list(seq)
            used_r.add(ri)
            used_v.add(vid)
        dropped = [c for ri, r in enumerate(routes) if ri not in used_r for c in r[1:-1]]
        served = {c for p in plans.values() for c in p}
        dropped += [c for c in snap["pool"] if c not in served and c not in dropped]
        for vid, p in plans.items():              # clients urgents en tête de tournée
            urg = [c for c in p if c in eng.urgent]
            plans[vid] = urg + [c for c in p if c not in eng.urgent]
        return plans, dropped


def _impact(before: dict, after: dict) -> dict:
    return {"fin_prevue_avant_s": before["makespan_s"], "fin_prevue_apres_s": after["makespan_s"],
            "delta_fin_s": after["makespan_s"] - before["makespan_s"],
            "km_total_avant": before["total_km"], "km_total_apres": after["total_km"],
            "delta_km": after["total_km"] - before["total_km"],
            "non_affectes_avant": before["unassigned"], "non_affectes_apres": after["unassigned"]}


def _eta(proj: dict, c: int) -> float | None:
    for p in proj["per_vehicle"]:
        if c in p["eta"]:
            return p["eta"][c]
    return None
