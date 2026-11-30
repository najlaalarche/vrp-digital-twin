"""Structures de données du CVRP."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    idx: int                 # 0 = dépôt, 1..n = clients
    demand: int
    bench_x: float           # coordonnées d'origine du benchmark (optimisation / plan cartésien)
    bench_y: float
    lat: float = 0.0         # coordonnées GPS projetées puis recalées sur la route
    lon: float = 0.0
    proj_lat: float = 0.0    # coordonnées projetées avant recalage OSRM
    proj_lon: float = 0.0


@dataclass
class CVRPInstance:
    name: str
    nodes: list[Node]
    capacity: int                       # capacité du benchmark
    n_vehicles: int                     # K
    source: str = ""                    # provenance des données
    optimum: float | None = None        # valeur de référence publiée (distance euclidienne benchmark)
    optimum_label: str = "optimum publié"   # ou « meilleure solution connue » (instances X)
    note: str = ""                      # choix d'instance (substitut CVRPLIB, génération…)
    capacities: list[int] = field(default_factory=list)   # flotte (hétérogène possible)
    dist_km: np.ndarray | None = None   # matrice routière (asymétrique)
    dur_s: np.ndarray | None = None
    matrix_source: str = ""             # "OSRM (cache)", "OSRM", "APPROXIMATION haversine"
    approximate: bool = False

    def __post_init__(self) -> None:
        if not self.capacities:
            self.capacities = [self.capacity] * self.n_vehicles

    @property
    def n_customers(self) -> int:
        return len(self.nodes) - 1

    @property
    def demands(self) -> np.ndarray:
        return np.array([n.demand for n in self.nodes], dtype=float)


@dataclass
class Solution:
    routes: list[list[int]]             # chaque tournée : [0, c1, ..., ck, 0]
    vehicle_of_route: list[int]         # index du véhicule affecté à chaque tournée
    distance_km: float
    duration_s: float
    excess: float                       # dépassement total de capacité (unités)
    objective: float
    loads: list[float]
    algorithm: str = ""
    elapsed_s: float = 0.0
    params: dict = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.excess <= 0
