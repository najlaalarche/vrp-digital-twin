"""Validation systématique d'une solution CVRP."""
from __future__ import annotations

from core.models import CVRPInstance, Solution


def validate(inst: CVRPInstance, sol: Solution) -> list[str]:
    """Renvoie la liste des violations (vide = solution valide)."""
    errors: list[str] = []
    n = inst.n_customers
    seen: list[int] = []
    for k, r in enumerate(sol.routes):
        if len(r) < 3 or r[0] != 0 or r[-1] != 0:
            errors.append(f"Tournée {k + 1} : ne part pas / ne revient pas au dépôt.")
        if 0 in r[1:-1]:
            errors.append(f"Tournée {k + 1} : passage intermédiaire au dépôt.")
        seen.extend(r[1:-1])
    if sorted(seen) != list(range(1, n + 1)):
        missing = set(range(1, n + 1)) - set(seen)
        dup = {c for c in seen if seen.count(c) > 1}
        errors.append(f"Clients manquants {sorted(missing)} / en double {sorted(dup)}.")
    if len(sol.routes) > len(inst.capacities):
        errors.append(f"{len(sol.routes)} tournées pour {len(inst.capacities)} véhicules.")
    if len(set(sol.vehicle_of_route)) != len(sol.vehicle_of_route):
        errors.append("Un véhicule est affecté à plusieurs tournées.")
    for k, (load, v) in enumerate(zip(sol.loads, sol.vehicle_of_route)):
        if load > inst.capacities[v]:
            errors.append(f"Tournée {k + 1} : charge {load:.0f} > capacité {inst.capacities[v]} "
                          f"(véhicule {v + 1}).")
    return errors
