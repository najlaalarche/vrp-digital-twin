"""Distance de secours : haversine × coefficient de détour. TOUJOURS affichée comme approximation."""
from __future__ import annotations

import numpy as np

from config.settings import FALLBACK_DETOUR, FALLBACK_SPEED_KMH

LABEL = f"APPROXIMATION (haversine × {FALLBACK_DETOUR}, {FALLBACK_SPEED_KMH:.0f} km/h)"


def matrices(latlons) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(np.asarray(latlons, dtype=float))
    lat, lon = a[:, 0][:, None], a[:, 1][:, None]
    h = (np.sin((lat.T - lat) / 2) ** 2
         + np.cos(lat) * np.cos(lat.T) * np.sin((lon.T - lon) / 2) ** 2)
    km = 2 * 6371.0088 * np.arcsin(np.sqrt(h)) * FALLBACK_DETOUR
    return km * 1000.0, km / FALLBACK_SPEED_KMH * 3600.0
