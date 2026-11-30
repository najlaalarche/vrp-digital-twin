"""Fonction objectif UNIQUE, partagée par l'AG et l'ACO.

    f(s) = Σ_tournées distance_OSRM (km) + λ · Σ_tournées max(0, charge − capacité du véhicule)

λ (km par unité de dépassement) = 2 × plus grande distance de la matrice : un seul
point de dépassement coûte plus qu'un aller-retour quelconque, ce qui pousse vers le faisable.
Les tournées sont affectées aux véhicules par appariement trié (plus grosse charge →
plus grande capacité), qui minimise le dépassement total pour une flotte hétérogène.
"""
from __future__ import annotations

import numpy as np

from core.models import CVRPInstance, Solution


def penalty_weight(inst: CVRPInstance) -> float:
    return 2.0 * float(np.max(inst.dist_km))


def assign_vehicles(loads: list[float], capacities: list[int]) -> tuple[list[int], float]:
    """Affecte chaque tournée à un véhicule distinct. Renvoie (véhicule par tournée, dépassement)."""
    if len(loads) > len(capacities):
        raise ValueError("Plus de tournées que de véhicules disponibles.")
    r_order = np.argsort(loads)[::-1]
    v_order = np.argsort(capacities, kind="stable")[::-1]
    veh = [0] * len(loads)
    excess = 0.0
    for r, v in zip(r_order, v_order):
        veh[int(r)] = int(v)
        excess += max(0.0, loads[int(r)] - capacities[int(v)])
    return veh, excess


def route_distance(d: np.ndarray, route: list[int]) -> float:
    r = np.asarray(route)
    return float(d[r[:-1], r[1:]].sum())


def evaluate(inst: CVRPInstance, routes: list[list[int]], algorithm: str = "",
             params: dict | None = None, elapsed_s: float = 0.0) -> Solution:
    """Évalue une liste de tournées [0, ..., 0] avec la fonction objectif commune."""
    routes = [r for r in routes if len(r) > 2]
    dem = inst.demands
    loads = [float(dem[r[1:-1]].sum()) for r in routes]
    veh, excess = assign_vehicles(loads, inst.capacities)
    dist = sum(route_distance(inst.dist_km, r) for r in routes)
    dur = sum(route_distance(inst.dur_s, r) for r in routes)
    return Solution(routes=routes, vehicle_of_route=veh, distance_km=dist, duration_s=dur,
                    excess=excess, objective=dist + penalty_weight(inst) * excess, loads=loads,
                    algorithm=algorithm, elapsed_s=elapsed_s, params=params or {})
