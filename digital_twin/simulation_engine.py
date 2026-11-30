"""Moteur de simulation du jumeau numérique (temps accéléré, sans interface).

- Chaque véhicule suit sa tournée tronçon par tronçon. Durée et distance d'un tronçon
  i → j = matrices OSRM de l'instance (durée × multiplicateur de congestion simulée).
- La position affichée est interpolée le long de la géométrie OSRM (overview=full) lue
  dans le cache disque, découpée aux arrêts. Sans géométrie en cache : segment droit,
  signalé `approx_geometry=True` (aucun appel réseau ici).
- Livraisons séquentielles avec temps de service fixe (HYPOTHÈSE paramétrable).
- Les marchandises sont supposées homogènes : un véhicule en route peut servir tout
  client dont la demande tient dans sa charge à bord ; il recharge au dépôt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.models import CVRPInstance, Solution
from core.objective_function import assign_vehicles
from digital_twin.disruptions import CongestionField, haversine_km
from digital_twin.events import Event, EventLog

# statuts véhicule
WAITING, EN_ROUTE, SERVICE, RETURNING, DONE, IDLE = (
    "attente", "en_route", "livraison", "retour_depot", "termine", "inactif")
STATUS_LABELS = {WAITING: "Au dépôt (attente)", EN_ROUTE: "En route", SERVICE: "En livraison",
                 RETURNING: "Retour au dépôt", DONE: "Terminé", IDLE: "Inactif"}


@dataclass
class SimConfig:
    service_time_s: float = 300.0   # HYPOTHÈSE : 5 min par client (pas de donnée réelle)
    time_step_s: float = 10.0       # pas de temps simulé d'un step()
    speed: float = 60.0             # secondes simulées par seconde réelle (tick)


# ----------------------------------------------------------------- géométrie
class LegPath:
    """Polyligne (lat, lon) d'un tronçon, interpolée à l'abscisse curviligne."""

    def __init__(self, pts: np.ndarray, approximate: bool):
        self.pts = np.asarray(pts, dtype=float)
        if len(self.pts) == 1:
            self.pts = np.vstack([self.pts, self.pts])
        self.seg = haversine_km(self.pts[:-1, 0], self.pts[:-1, 1], self.pts[1:, 0], self.pts[1:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg)])
        self.approximate = approximate

    def point_at(self, frac: float) -> tuple[float, float]:
        L = self.cum[-1]
        if L <= 0:
            return float(self.pts[0, 0]), float(self.pts[0, 1])
        s = min(max(frac, 0.0), 1.0) * L
        k = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg) - 1))
        r = (s - self.cum[k]) / self.seg[k] if self.seg[k] > 0 else 0.0
        p = self.pts[k] + r * (self.pts[k + 1] - self.pts[k])
        return float(p[0]), float(p[1])

    def remaining(self, frac: float) -> list[list[float]]:
        s = min(max(frac, 0.0), 1.0) * self.cum[-1]
        k = int(np.searchsorted(self.cum, s, side="right"))
        return [list(self.point_at(frac))] + self.pts[k:].tolist()


class GeometryStore:
    """Tronçons (i, j) extraits des géométries de tournées ; segment droit sinon."""

    MATCH_TOL_KM = 0.3

    def __init__(self, inst: CVRPInstance):
        self.lat = np.array([n.lat for n in inst.nodes], dtype=float)
        self.lon = np.array([n.lon for n in inst.nodes], dtype=float)
        self.legs: dict[tuple[int, int], LegPath] = {}

    def add_tour(self, route: list[int], geometry_lonlat: list) -> bool:
        if not geometry_lonlat or len(route) < 3:
            return False
        pts = np.array([[la, lo] for lo, la in geometry_lonlat], dtype=float)
        cuts, start = [0], 0
        for c in route[1:-1]:
            d = haversine_km(pts[start:, 0], pts[start:, 1], self.lat[c], self.lon[c])
            mn = float(d.min())
            if mn > self.MATCH_TOL_KM:       # géométrie incohérente avec la tournée
                return False
            start += int(np.argmax(d <= mn + 0.02))
            cuts.append(start)
        cuts.append(len(pts) - 1)
        for a, (i, j) in enumerate(zip(route[:-1], route[1:])):
            seg = pts[cuts[a]:cuts[a + 1] + 1]
            seg = np.vstack([[self.lat[i], self.lon[i]], seg, [self.lat[j], self.lon[j]]])
            self.legs.setdefault((i, j), LegPath(seg, False))
        return True

    def leg(self, i: int, j: int) -> LegPath:
        if (i, j) not in self.legs:
            self.legs[(i, j)] = LegPath([[self.lat[i], self.lon[i]], [self.lat[j], self.lon[j]]], True)
        return self.legs[(i, j)]


def load_cached_geometries(inst: CVRPInstance, routes: list[list[int]]) -> list[dict | None]:
    """Lit les géométries OSRM des tournées dans le cache disque, SANS appel réseau."""
    from config.settings import OSRM_BASE_URL, OSRM_PROFILE
    from routing.osrm_client import cache_load, fingerprint
    out = []
    for r in routes:
        latlons = [(inst.nodes[k].lat, inst.nodes[k].lon) for k in r]
        out.append(cache_load("osrm_route_" + fingerprint(OSRM_BASE_URL, OSRM_PROFILE, latlons) + ".json"))
    return out


# ----------------------------------------------------------------- véhicules
@dataclass
class Vehicle:
    vid: int
    capacity: float
    plan: list[int] = field(default_factory=list)   # clients restants APRÈS la cible courante
    status: str = IDLE
    at_node: int = 0               # dernier nœud atteint (origine du tronçon courant)
    to_node: int | None = None
    leg_frac: float = 0.0
    leg_dist_km: float = 0.0
    leg_dur_s: float = 0.0
    leg_path: LegPath | None = None
    service_left_s: float = 0.0
    load: float = 0.0              # charge à bord
    initial_load: float = 0.0      # charge au départ de la dernière tournée
    distance_km: float = 0.0
    delivered: list[int] = field(default_factory=list)
    trips: int = 0


class SimulationEngine:
    def __init__(self, inst: CVRPInstance, solution: Solution | list[list[int]],
                 geometries: list[dict | None] | None = None, config: SimConfig | None = None):
        if inst.dist_km is None or inst.dur_s is None:
            raise ValueError("Matrices distance/durée absentes : chargez l'instance d'abord.")
        self.inst, self.cfg = inst, config or SimConfig()
        self.dist, self.dur = inst.dist_km, inst.dur_s
        self.dem = inst.demands
        routes = solution.routes if isinstance(solution, Solution) else [r for r in solution if len(r) > 2]
        if isinstance(solution, Solution):
            veh = solution.vehicle_of_route
        else:
            veh, _ = assign_vehicles([float(self.dem[r[1:-1]].sum()) for r in routes], inst.capacities)
        self.geo = GeometryStore(inst)
        if geometries is None:
            geometries = load_cached_geometries(inst, routes)
        self.geometry_ok = [bool(g) and self.geo.add_tour(r, g.get("geometry")) for r, g in
                            zip(routes, geometries + [None] * (len(routes) - len(geometries)))]
        self.vehicles = [Vehicle(v, float(c)) for v, c in enumerate(inst.capacities)]
        for r, v in zip(routes, veh):
            self.vehicles[v].plan = list(r[1:-1])
            self.vehicles[v].status = WAITING
        self.congestion = CongestionField(len(inst.nodes))
        self.log = EventLog()
        self.t = 0.0
        self.running = False
        self.unassigned: list[int] = []
        self.urgent: set[int] = set()
        self.delivered_at: dict[int, float] = {}
        self.version = 0          # incrémenté à chaque évolution d'état (contrôle de ré-optimisation)

    # ------------------------------------------------------------- contrôle
    def start(self) -> None:
        self.running = True

    def pause(self) -> None:
        self.running = False

    def set_speed(self, speed: float) -> None:
        if speed <= 0:
            raise ValueError("La vitesse doit être > 0.")
        self.cfg.speed = float(speed)

    def set_time_step(self, dt_s: float) -> None:
        if dt_s <= 0:
            raise ValueError("Le pas de temps doit être > 0.")
        self.cfg.time_step_s = float(dt_s)

    @property
    def finished(self) -> bool:
        return all(v.status in (DONE, IDLE) and not v.plan for v in self.vehicles)

    def tick(self, real_dt_s: float) -> None:
        """Appelé par un minuteur d'interface : avance de real_dt × vitesse si en marche."""
        if self.running:
            self.advance(real_dt_s * self.cfg.speed)

    def step(self, dt_s: float | None = None) -> None:
        """Avance d'un pas de temps simulé (même en pause : pas-à-pas manuel)."""
        self.advance(self.cfg.time_step_s if dt_s is None else dt_s)

    def advance(self, dt: float) -> None:
        if dt <= 0 or self.finished:
            if self.finished:
                self.running = False
            return
        sub = self.cfg.time_step_s
        while dt > 1e-9:          # sous-pas : la congestion est évaluée à chaque sous-pas
            h = min(dt, sub)
            for v in self.vehicles:
                self._move(v, h)
            self.t += h
            dt -= h
        self.version += 1
        if self.finished:
            self.running = False

    # ------------------------------------------------------------- dynamique
    def _start_leg(self, v: Vehicle, to: int, t: float) -> None:
        i = v.at_node
        if i == 0 and v.status in (WAITING, DONE, IDLE, RETURNING):   # chargement au dépôt
            v.load = float(self.dem[[to] + v.plan].sum())
            v.initial_load = v.load
            v.trips += 1
            self.log.add(Event(t, "depart", f"Véhicule {v.vid + 1} part du dépôt "
                               f"({v.load:.0f}/{v.capacity:.0f})", {"vehicle": v.vid}))
        v.to_node, v.leg_frac = to, 0.0
        v.leg_dist_km, v.leg_dur_s = float(self.dist[i, to]), float(self.dur[i, to])
        v.leg_path = self.geo.leg(i, to)
        v.status = RETURNING if to == 0 else EN_ROUTE

    def _move(self, v: Vehicle, dt: float) -> None:
        t = self.t
        while dt > 1e-9:
            if v.status in (WAITING, DONE, IDLE):
                if not v.plan:
                    return
                self._start_leg(v, v.plan.pop(0), t)
            elif v.status in (EN_ROUTE, RETURNING):
                dur = v.leg_dur_s * self.congestion.factor(v.at_node, v.to_node, t)
                need = (1.0 - v.leg_frac) * dur
                if dur <= 0 or dt >= need:
                    v.distance_km += (1.0 - v.leg_frac) * v.leg_dist_km
                    dt, t = dt - max(need, 0.0), t + max(need, 0.0)
                    v.at_node, v.leg_frac = v.to_node, 1.0
                    if v.at_node == 0:
                        v.to_node = None
                        if v.plan:
                            self._start_leg(v, v.plan.pop(0), t)   # rechargement, nouveau trajet
                        else:
                            v.status = DONE
                            self.log.add(Event(t, "retour_depot", f"Véhicule {v.vid + 1} rentré au dépôt",
                                               {"vehicle": v.vid}))
                    else:
                        v.status, v.service_left_s = SERVICE, self.cfg.service_time_s
                else:
                    v.leg_frac += dt / dur
                    v.distance_km += dt / dur * v.leg_dist_km
                    dt = 0.0
            elif v.status == SERVICE:
                if dt >= v.service_left_s:
                    dt, t = dt - v.service_left_s, t + v.service_left_s
                    c = v.at_node
                    v.load = max(0.0, v.load - float(self.dem[c]))
                    v.delivered.append(c)
                    self.delivered_at[c] = t
                    self.log.add(Event(t, "livraison", f"Client {c} livré par le véhicule {v.vid + 1}"
                                       + (" (urgent)" if c in self.urgent else ""),
                                       {"vehicle": v.vid, "customer": c}))
                    self._start_leg(v, v.plan.pop(0) if v.plan else 0, t)
                else:
                    v.service_left_s -= dt
                    dt = 0.0
            else:
                return

    # ------------------------------------------------------------- lecture
    def committed(self, v: Vehicle) -> int | None:
        """Client sur lequel le véhicule est engagé (cible en route ou en livraison)."""
        if v.status == EN_ROUTE:
            return v.to_node
        if v.status == SERVICE:
            return v.at_node
        return None

    def spare_load(self, v: Vehicle) -> float:
        """Marchandise à bord non réservée (capacité pleine si le véhicule passe au dépôt)."""
        if v.status in (WAITING, DONE, IDLE, RETURNING):
            return v.capacity - float(self.dem[v.plan].sum())
        c = self.committed(v)
        return v.load - float(self.dem[([c] if c else []) + v.plan].sum())

    def position(self, v: Vehicle) -> tuple[float, float]:
        if v.status in (EN_ROUTE, RETURNING) and v.leg_path is not None:
            return v.leg_path.point_at(v.leg_frac)
        return float(self.geo.lat[v.at_node]), float(self.geo.lon[v.at_node])

    def projection(self) -> dict:
        """Projection à conditions constantes (congestions actives figées à l'instant t)."""
        f = lambda i, j: self.congestion.factor(i, j, self.t)  # noqa: E731
        per, svc = [], self.cfg.service_time_s
        for v in self.vehicles:
            rem_t = rem_km = 0.0
            node = v.at_node
            if v.status in (EN_ROUTE, RETURNING):
                rem_t += (1 - v.leg_frac) * v.leg_dur_s * f(v.at_node, v.to_node)
                rem_km += (1 - v.leg_frac) * v.leg_dist_km
                node = v.to_node
                rem_t += svc if node != 0 else 0.0
            elif v.status == SERVICE:
                rem_t += v.service_left_s
            seq = v.plan + [0] if (v.plan or node != 0) else []
            etas = {}
            for nxt in seq:
                rem_t += self.dur[node, nxt] * f(node, nxt)
                rem_km += self.dist[node, nxt]
                if nxt != 0:
                    etas[nxt] = self.t + rem_t
                    rem_t += svc
                node = nxt
            c = self.committed(v)
            if c and v.status == EN_ROUTE:
                etas = {c: self.t + (1 - v.leg_frac) * v.leg_dur_s * f(v.at_node, c), **etas}
            per.append({"vehicle": v.vid, "end_s": self.t + rem_t, "remaining_km": rem_km, "eta": etas})
        return {"makespan_s": max(p["end_s"] for p in per), "remaining_km": sum(p["remaining_km"] for p in per),
                "total_km": sum(v.distance_km for v in self.vehicles) + sum(p["remaining_km"] for p in per),
                "unassigned": len(self.unassigned), "per_vehicle": per}

    def remaining_path(self, v: Vehicle) -> list[list[float]]:
        """Polyligne restante (lat, lon) du véhicule, pour l'affichage."""
        pts: list[list[float]] = []
        node = v.at_node
        if v.status in (EN_ROUTE, RETURNING) and v.leg_path is not None:
            pts += v.leg_path.remaining(v.leg_frac)
            node = v.to_node
        seq = v.plan + [0] if (v.plan or node != 0) else []
        for nxt in seq:
            pts += self.geo.leg(node, nxt).pts.tolist()
            node = nxt
        return pts

    def state(self, with_paths: bool = False) -> dict:
        vs = []
        for v in self.vehicles:
            lat, lon = self.position(v)
            d = {"id": v.vid, "status": v.status, "status_label": STATUS_LABELS[v.status],
                 "lat": lat, "lon": lon, "from": v.at_node, "to": v.to_node,
                 "leg_frac": round(v.leg_frac, 4), "load": v.load, "initial_load": v.initial_load,
                 "capacity": v.capacity, "delivered": list(v.delivered),
                 "committed": self.committed(v), "plan": list(v.plan),
                 "distance_km": v.distance_km,
                 "approx_geometry": bool(v.leg_path and v.leg_path.approximate)}
            if with_paths:
                d["remaining_path"] = self.remaining_path(v)
            vs.append(d)
        return {"t_s": self.t, "running": self.running, "finished": self.finished,
                "speed": self.cfg.speed, "time_step_s": self.cfg.time_step_s,
                "service_time_s": self.cfg.service_time_s, "vehicles": vs,
                "delivered": sorted(self.delivered_at), "unassigned": list(self.unassigned),
                "urgent": sorted(self.urgent), "n_customers": self.inst.n_customers,
                "geometry_from_cache": self.geometry_ok}
