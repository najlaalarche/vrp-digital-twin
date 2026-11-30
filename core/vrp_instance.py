"""Chargement d'une instance CVRPLIB, projection sur la zone d'étude et matrices routières.

Projection (géographie ≠ optimisation) :
  - zone d'étude = rectangle englobant les 40 points GPS réels du projet TSP_40
    (Aïn Chock / Sidi Maarouf / Bouskoura) ;
  - TOUS les nœuds (dépôt compris) subissent la même transformation affine
        p_geo = Oasis + diag(s_E, s_N) · M · (p_bench − p_dépôt)
    où M est l'une des 8 symétries du carré (rotations de 90° / réflexions). Le dépôt du
    benchmark tombe donc exactement sur la Gare Casa Oasis ;
  - la Gare Casa Oasis est sur le bord nord de la zone : on autorise une marge de
    PROJECTION_MARGIN (10 %) autour du rectangle. M et les échelles s_E, s_N sont choisies
    pour que tous les points restent dans le rectangle élargi en couvrant la plus grande
    surface possible (sans marge, l'axe nord-sud serait écrasé à zéro) ;
  - chaque point est ensuite recalé sur la route la plus proche (OSRM nearest).
Les coordonnées du benchmark ET les coordonnées GPS sont conservées.
"""
from __future__ import annotations

import csv
import logging
import math
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np

from config.settings import (DEPOT_LATLON, GEN_CAPACITY, GEN_DEMAND_RANGE, GEN_FILL_TARGET,
                             INSTANCES_DIR, OSRM_BASE_URL, OSRM_PROFILE, OSRM_PAUSE_S,
                             POINTS_FILE)
from core.models import CVRPInstance, Node
from routing import fallback_router, osrm_client

log = logging.getLogger(__name__)
Progress = Callable[[int, int, str], None]


def parse_vrp(path: Path) -> CVRPInstance:
    """Lit un fichier .vrp CVRPLIB (TSPLIB étendu, EUC_2D)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    head: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    depot: int | None = None
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        if line.endswith("SECTION"):
            section = line
            continue
        if ":" in line and section is None:
            k, v = line.split(":", 1)
            head[k.strip()] = v.strip().strip('"').strip()
            continue
        parts = line.split()
        if section == "NODE_COORD_SECTION":
            coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif section == "DEMAND_SECTION":
            demands[int(parts[0])] = int(parts[1])
        elif section == "DEPOT_SECTION" and int(parts[0]) > 0 and depot is None:
            depot = int(parts[0])
    if depot is None or not coords or len(coords) != len(demands):
        raise ValueError(f"Fichier d'instance invalide : {path.name}")
    order = [depot] + [i for i in sorted(coords) if i != depot]
    nodes = [Node(idx=k, demand=demands[i], bench_x=coords[i][0], bench_y=coords[i][1])
             for k, i in enumerate(order)]
    name = head.get("NAME", path.stem)
    m = re.search(r"k(\d+)", name)
    k_veh = int(m.group(1)) if m else 1
    opt = re.search(r"Optimal value:\s*(\d+)", head.get("COMMENT", ""))
    optimum, label = (float(opt.group(1)), "optimum publié") if opt else (None, "")
    sol = path.with_suffix(".sol")
    if optimum is None and sol.exists():
        cost = re.search(r"Cost\s+([\d.]+)", sol.read_text(encoding="utf-8", errors="replace"))
        if cost:
            optimum, label = float(cost.group(1)), "meilleure solution connue (fichier .sol)"
    return CVRPInstance(name=name, nodes=nodes, capacity=int(head["CAPACITY"]), n_vehicles=k_veh,
                        source=f"CVRPLIB, fichier officiel {path.name}",
                        optimum=optimum, optimum_label=label or "optimum publié")


def study_zone() -> tuple[float, float, float, float]:
    """(lat_min, lat_max, lon_min, lon_max) des 40 points GPS réels."""
    with open(POINTS_FILE, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    la = [float(r["lat"]) for r in rows]
    lo = [float(r["lon"]) for r in rows]
    return min(la), max(la), min(lo), max(lo)


PROJECTION_MARGIN = 0.10


def _axis_scale(v: np.ndarray, lo: float, hi: float) -> float:
    """Plus grande échelle s telle que s·v reste dans [lo, hi] (lo ≤ 0 ≤ hi)."""
    c = []
    if v.max() > 0:
        c.append(hi / v.max())
    if v.min() < 0:
        c.append(lo / v.min())
    return min(c) if c else 1.0


def projection_params(inst: CVRPInstance) -> dict:
    """Choisit la symétrie M et les échelles (km par unité benchmark) de la projection affine."""
    lat_min, lat_max, lon_min, lon_max = study_zone()
    lat_o, lon_o = DEPOT_LATLON
    kx = 111.32 * np.cos(np.radians(lat_o))            # km par degré de longitude
    E0, E1 = (lon_min - lon_o) * kx, (lon_max - lon_o) * kx
    N0, N1 = (lat_min - lat_o) * 111.32, (lat_max - lat_o) * 111.32
    mE, mN = PROJECTION_MARGIN * (E1 - E0), PROJECTION_MARGIN * (N1 - N0)
    R = np.array([[n.bench_x - inst.nodes[0].bench_x, n.bench_y - inst.nodes[0].bench_y]
                  for n in inst.nodes])
    best = None
    for swap in (False, True):
        for sx in (1, -1):
            for sy in (1, -1):
                Q = R[:, ::-1] if swap else R
                e, nn = sx * Q[:, 0], sy * Q[:, 1]
                s_e = _axis_scale(e, E0 - mE, E1 + mE)
                s_n = _axis_scale(nn, N0 - mN, N1 + mN)
                cover = (np.ptp(e) * s_e) * (np.ptp(nn) * s_n)
                if best is None or cover > best["cover"]:
                    best = {"cover": cover, "swap": swap, "sx": sx, "sy": sy,
                            "s_e": s_e, "s_n": s_n, "kx": kx}
    return best


def project(inst: CVRPInstance) -> None:
    p = projection_params(inst)
    lat_o, lon_o = DEPOT_LATLON
    d = inst.nodes[0]
    for n in inst.nodes:
        rx, ry = n.bench_x - d.bench_x, n.bench_y - d.bench_y
        if p["swap"]:
            rx, ry = ry, rx
        east_km, north_km = p["sx"] * rx * p["s_e"], p["sy"] * ry * p["s_n"]
        n.proj_lon = lon_o + east_km / p["kx"]
        n.proj_lat = lat_o + north_km / 111.32


def snap(inst: CVRPInstance, progress: Progress | None = None) -> bool:
    """Recalage OSRM nearest (cache par instance). Renvoie False si OSRM indisponible."""
    key = osrm_client.fingerprint(OSRM_BASE_URL, OSRM_PROFILE,
                                  [(n.proj_lat, n.proj_lon) for n in inst.nodes])
    name = f"snap_{inst.name}_{key}.json"
    cached = osrm_client.cache_load(name)
    if cached is None:
        pts = []
        try:
            for k, n in enumerate(inst.nodes):
                pts.append(osrm_client.nearest(n.proj_lat, n.proj_lon))
                time.sleep(OSRM_PAUSE_S / 4)          # serveur public : on espace les appels
                if progress:
                    progress(k + 1, len(inst.nodes), f"Recalage OSRM nearest {k + 1}/{len(inst.nodes)}")
        except osrm_client.OSRMError as e:
            log.error("Recalage impossible : %s", e)
            for n in inst.nodes:
                n.lat, n.lon = n.proj_lat, n.proj_lon
            return False
        cached = {"points": pts}
        osrm_client.cache_save(name, cached)
    for n, (la, lo) in zip(inst.nodes, cached["points"]):
        n.lat, n.lon = la, lo
    return True


def build_matrices(inst: CVRPInstance, progress: Progress | None = None) -> None:
    latlons = [(n.lat, n.lon) for n in inst.nodes]
    key = osrm_client.fingerprint(OSRM_BASE_URL, OSRM_PROFILE, latlons)
    name = f"matrix_{inst.name}_{key}.json"
    cached = osrm_client.cache_load(name)
    if cached:
        inst.dist_km = np.array(cached["dist_m"]) / 1000.0
        inst.dur_s = np.array(cached["dur_s"])
        inst.matrix_source, inst.approximate = "OSRM (cache disque)", False
        return
    try:
        dist, dur = osrm_client.table(latlons, progress)
        osrm_client.cache_save(name, {"server": OSRM_BASE_URL, "dist_m": dist.tolist(),
                                      "dur_s": dur.tolist()})
        inst.matrix_source, inst.approximate = "OSRM (réseau routier réel)", False
    except osrm_client.OSRMError as e:
        log.error("Matrice OSRM impossible, secours haversine : %s", e)
        dist, dur = fallback_router.matrices(latlons)
        inst.matrix_source, inst.approximate = fallback_router.LABEL, True
    inst.dist_km, inst.dur_s = dist / 1000.0, dur


def load_instance(filename: str, progress: Progress | None = None,
                  note: str = "") -> tuple[CVRPInstance, bool]:
    inst = parse_vrp(INSTANCES_DIR / filename)
    inst.note = note
    project(inst)
    snapped = snap(inst, progress)
    build_matrices(inst, progress)
    return inst, snapped


def make_random_instance(n: int, seed: int) -> CVRPInstance:
    """N clients tirés uniformément dans la zone d'étude (rectangle des 40 points réels).

    Coordonnées « benchmark » (plan cartésien Q2) = km est / nord par rapport au dépôt.
    Demandes entières uniformes dans GEN_DEMAND_RANGE, capacité GEN_CAPACITY,
    K = ceil(demande totale / (GEN_FILL_TARGET · Q)).
    """
    if n < 2:
        raise ValueError("Il faut au moins 2 clients.")
    rng = np.random.default_rng(seed)
    lat_min, lat_max, lon_min, lon_max = study_zone()
    lat_o, lon_o = DEPOT_LATLON
    kx = 111.32 * math.cos(math.radians(lat_o))
    lats = rng.uniform(lat_min, lat_max, n)
    lons = rng.uniform(lon_min, lon_max, n)
    lo, hi = GEN_DEMAND_RANGE
    dem = rng.integers(lo, hi + 1, n)
    nodes = [Node(idx=0, demand=0, bench_x=0.0, bench_y=0.0, proj_lat=lat_o, proj_lon=lon_o)]
    for k in range(n):
        nodes.append(Node(idx=k + 1, demand=int(dem[k]),
                          bench_x=round((lons[k] - lon_o) * kx, 3),
                          bench_y=round((lats[k] - lat_o) * 111.32, 3),
                          proj_lat=float(lats[k]), proj_lon=float(lons[k])))
    k_veh = max(1, math.ceil(dem.sum() / (GEN_FILL_TARGET * GEN_CAPACITY)))
    return CVRPInstance(
        name=f"GEN-n{n + 1}-k{k_veh}-s{seed}", nodes=nodes, capacity=GEN_CAPACITY,
        n_vehicles=k_veh, optimum_label="",
        source=f"générée aléatoirement (graine {seed}) — données NON réelles",
        note=(f"Clients uniformes dans la zone d'étude, demandes {lo}–{hi}, Q = {GEN_CAPACITY}, "
              f"K = ⌈demande / ({GEN_FILL_TARGET:.2f}·Q)⌉. Plan cartésien en km depuis le dépôt."))


def generate_instance(n: int, seed: int, progress: Progress | None = None
                      ) -> tuple[CVRPInstance, bool]:
    inst = make_random_instance(n, seed)
    snapped = snap(inst, progress)
    build_matrices(inst, progress)
    return inst, snapped
