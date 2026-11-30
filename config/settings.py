"""Paramètres globaux de la plateforme CVRP (brouillon V1)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
INSTANCES_DIR = DATA_DIR / "instances"
CACHE_DIR = DATA_DIR / "cache"
MAPS_DIR = CACHE_DIR / "maps"
POINTS_FILE = INPUT_DIR / "points_tsp40.csv"
LOG_FILE = DATA_DIR / "app.log"

for _d in (CACHE_DIR, MAPS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:  # pragma: no cover
    pass

# --- OSRM ---
OSRM_BASE_URL = os.getenv("OSRM_BASE_URL", "https://router.project-osrm.org").rstrip("/")
OSRM_PROFILE = os.getenv("OSRM_PROFILE", "driving")
OSRM_TIMEOUT_S = 30
OSRM_MAX_RETRIES = 3
OSRM_PAUSE_S = 0.4          # pause entre deux requêtes (serveur public)
OSRM_TABLE_BLOCK = 50        # taille des blocs sources / destinations

# --- Secours (approximation, affichée comme telle) ---
FALLBACK_DETOUR = 1.3        # coefficient de détour appliqué à la distance haversine
FALLBACK_SPEED_KMH = 30.0

# --- Ville / zone d'étude ---
CITY = "Casablanca – Sidi Maarouf"
DEPOT_NAME = "Gare Casa Oasis"
DEPOT_LATLON = (33.5547245, -7.6315443)

# --- Instances proposées dans l'interface ---
# (libellé, fichier .vrp, disponible ?, note affichée dans Q1)
# Aucune instance CVRPLIB n'a exactement 68 nœuds / 10 véhicules ni 300 nœuds / 13 véhicules
# (vérifié sur la liste complète du miroir vidalt/CVRPLIB) : on prend la plus proche.
INSTANCES = [
    ("N32K5 — A-n32-k5 (CVRPLIB)", "A-n32-k5.vrp", True,
     "Instance officielle exacte."),
    ("N68K10 ≈ B-n67-k10 (CVRPLIB, substitut)", "B-n67-k10.vrp", True,
     "Pas d'instance officielle n68-k10 : substitut le plus proche B-n67-k10 "
     "(même K = 10, 67 nœuds au lieu de 68). Alternative écartée : B-n68-k9 (K = 9)."),
    ("N300K13 ≈ X-n308-k13 (CVRPLIB, substitut)", "X-n308-k13.vrp", True,
     "Pas d'instance officielle n300-k13 : substitut le plus proche X-n308-k13 "
     "(même K = 13, 308 nœuds au lieu de 300)."),
]

# Génération aléatoire (bouton « Générer »)
GEN_CAPACITY = 100
GEN_DEMAND_RANGE = (1, 30)     # demandes entières tirées uniformément (bornes incluses)
GEN_FILL_TARGET = 0.85         # K = ceil(demande totale / (0.85 · Q))

VEHICLE_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
                  "#f032e6", "#9a6324", "#469990", "#800000", "#808000", "#000075", "#a9a9a9"]
