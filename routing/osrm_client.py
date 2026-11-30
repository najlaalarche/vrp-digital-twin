"""Client OSRM (table par blocs, nearest, route). Repris de TSP_40 et adapté au CVRP."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import requests

from config.settings import (CACHE_DIR, OSRM_BASE_URL, OSRM_MAX_RETRIES, OSRM_PAUSE_S,
                             OSRM_PROFILE, OSRM_TABLE_BLOCK, OSRM_TIMEOUT_S)

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "cvrp-academic-app/1.0"}
Progress = Callable[[int, int, str], None]


class OSRMError(RuntimeError):
    pass


# ----------------------------------------------------------------- cache disque
def fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def cache_load(name: str) -> dict | None:
    p = CACHE_DIR / name
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def cache_save(name: str, data: dict) -> Path:
    p = CACHE_DIR / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(p)
    return p


# ----------------------------------------------------------------- HTTP
def _get(url: str, params: dict) -> dict:
    last: Exception | None = None
    for attempt in range(1, OSRM_MAX_RETRIES + 1):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=OSRM_TIMEOUT_S)
            if r.status_code == 429:
                raise OSRMError("serveur OSRM saturé (HTTP 429)")
            r.raise_for_status()
            data = r.json()
            if data.get("code") != "Ok":
                raise OSRMError(f"réponse OSRM {data.get('code')} : {data.get('message', '')}")
            return data
        except (requests.RequestException, OSRMError, ValueError) as e:
            last = e
            log.warning("OSRM tentative %d/%d échouée : %s", attempt, OSRM_MAX_RETRIES, e)
            if attempt < OSRM_MAX_RETRIES:
                time.sleep(1.5 * attempt)
    raise OSRMError(f"Service OSRM indisponible ({OSRM_BASE_URL}). "
                    f"Vérifiez la connexion Internet.\nDétail : {last}")


def _coords(latlons) -> str:
    return ";".join(f"{lon:.7f},{lat:.7f}" for lat, lon in latlons)


# ----------------------------------------------------------------- services
def nearest(lat: float, lon: float) -> tuple[float, float]:
    """Recale un point sur la route la plus proche. Renvoie (lat, lon)."""
    url = f"{OSRM_BASE_URL}/nearest/v1/{OSRM_PROFILE}/{lon:.7f},{lat:.7f}"
    data = _get(url, {"number": 1})
    lon2, lat2 = data["waypoints"][0]["location"]
    return float(lat2), float(lon2)


def table(latlons: list[tuple[float, float]], progress: Progress | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """Matrices complètes distance (m) et durée (s), découpées en blocs sources/destinations."""
    n = len(latlons)
    B = OSRM_TABLE_BLOCK
    blocks = [list(range(s, min(s + B, n))) for s in range(0, n, B)]
    dist = np.full((n, n), np.nan)
    dur = np.full((n, n), np.nan)
    total, done = len(blocks) ** 2, 0
    for src in blocks:
        for dst in blocks:
            idx = src + [j for j in dst if j not in src]
            pos = {g: k for k, g in enumerate(idx)}
            url = f"{OSRM_BASE_URL}/table/v1/{OSRM_PROFILE}/{_coords([latlons[i] for i in idx])}"
            data = _get(url, {"sources": ";".join(str(pos[i]) for i in src),
                              "destinations": ";".join(str(pos[j]) for j in dst),
                              "annotations": "distance,duration"})
            d = np.array(data["distances"], dtype=float)
            t = np.array(data["durations"], dtype=float)
            dist[np.ix_(src, dst)] = d
            dur[np.ix_(src, dst)] = t
            done += 1
            if progress:
                progress(done, total, f"Matrice OSRM : bloc {done}/{total}")
            if done < total:
                time.sleep(OSRM_PAUSE_S)
    if np.isnan(dist).any():
        raise OSRMError(f"{int(np.isnan(dist).sum())} liaisons routières introuvables.")
    return dist, dur


def route(latlons: list[tuple[float, float]]) -> dict:
    """Géométrie routière réelle (GeoJSON) d'une tournée, mise en cache."""
    name = "osrm_route_" + fingerprint(OSRM_BASE_URL, OSRM_PROFILE, latlons) + ".json"
    cached = cache_load(name)
    if cached:
        return cached
    url = f"{OSRM_BASE_URL}/route/v1/{OSRM_PROFILE}/{_coords(latlons)}"
    data = _get(url, {"overview": "full", "geometries": "geojson", "steps": "false",
                      "continue_straight": "false"})
    rt = data["routes"][0]
    out = {"geometry": rt["geometry"]["coordinates"],   # [[lon, lat], ...]
           "distance_m": rt["distance"], "duration_s": rt["duration"]}
    cache_save(name, out)
    time.sleep(OSRM_PAUSE_S)
    return out
