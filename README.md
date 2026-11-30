# Plateforme CVRP + Jumeau numérique — Casablanca, Sidi Maarouf (VERSION 1)

Version 1 : instances N32K5, N68K10, N300K13 (voir le choix des substituts ci-dessous) et
instances générées. AG et ACO pour le CVRP en mode manuel. Onglet 1 à 4 quadrants : plan
cartésien, convergence et charges, carte Folium avec tracés OSRM réels. Optuna, KerasTuner,
IA agentique et le jumeau numérique sont visibles mais grisés (« à venir », V2 / V3).

## Installation (Windows, PowerShell)

```powershell
cd C:\Users\HP\Downloads\vrp_digital_twin\vrp_digital_twin
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env    # puis renseigner GEMINI_API_KEY (utilisée en V2)
.\.venv\Scripts\python main.py
```

Python 3.11 est requis (PyQt5 5.15 + PyQtWebEngine 5.15 vérifiés). L'affichage ne dépend pas
de la mise à l'échelle Windows : pas de mise à l'échelle Qt, polices à 96 dpi, carte à
l'échelle 1.

Tests unitaires du cœur (contraintes, Split, AG, ACO ; sans appel réseau) :

```powershell
.\.venv\Scripts\python -m pytest -q tests
```

## Instances

Le site CVRPLIB (http://vrp.galgos.inf.puc-rio.br) était injoignable. Les fichiers officiels
ont été récupérés sur des miroirs : `vidalt/CVRPLIB` (T. Vidal, liste complète des jeux A, B,
E, F, M, P, X…), `PyVRP/VRPLIB` et `PyVRP/Instances`.

| Demandé | Instance utilisée | Pourquoi |
|---|---|---|
| N32K5 | **A-n32-k5** (Augerat et al., 1995) | instance officielle exacte ; optimum 784 |
| N68K10 | **B-n67-k10** (Augerat et al., 1995) | **aucune instance n68-k10 n'existe**. B-n67-k10 garde K = 10 avec 67 nœuds (−1,5 %). B-n68-k9 est écarté : il garde N mais perd un véhicule (−10 % de K). Optimum 1032 |
| N300K13 | **X-n308-k13** (Uchoa et al., 2017) | **aucune instance n300-k13 n'existe**. X-n308-k13 garde K = 13 avec 308 nœuds (+2,7 %). Meilleure solution connue : 25859 |

Le choix est affiché dans Q1 (« Choix : … »). Les valeurs de référence sont des distances
euclidiennes du benchmark : elles ne sont pas comparables aux km routiers OSRM.

## Projection sur la ville et routage

- Zone d'étude : rectangle englobant les 40 points GPS réels du projet TSP_40
  (`data/input/points_tsp40.csv`).
- Tous les nœuds, dépôt compris, subissent la même transformation affine : symétrie du
  carré, échelle par axe, translation. Le dépôt du benchmark tombe exactement sur la Gare
  Casa Oasis.
- L'Oasis est sur le bord nord de la zone : le rectangle est élargi de 10 % pour ne pas écraser
  l'axe nord-sud.
- Chaque point est ensuite recalé sur la route la plus proche (OSRM `nearest`, une requête par
  point, avec une pause entre les requêtes).
- Les demandes et capacités restent celles du benchmark. Formulation mathématique :
  `docs/modele_cvrp.md`.
- Distances et durées : OSRM `table` découpé en blocs de 50 × 50 (`sources` /
  `destinations`), avec une pause de 0,4 s entre les blocs, 3 tentatives et un cache disque
  par instance (`data/cache/`). Aucun appel OSRM pendant l'optimisation.
- Premier chargement mesuré : environ 30 s pour N32K5 et 95 s pour N68K10. N300K13 prend
  plusieurs minutes (308 recalages + 49 blocs). Les chargements suivants sont instantanés
  (cache).
- Si OSRM est indisponible, une distance haversine × 1,3 est utilisée et signalée
  « APPROXIMATION » partout.

## Bouton « Générer »

Génère N clients (2 à 400) tirés uniformément dans la zone d'étude, avec la graine choisie :
- demandes entières uniformes entre 1 et 30 ;
- Q = 100 ;
- K = ⌈demande totale / (0,85 · Q)⌉ ;
- dépôt sur la Gare Casa Oasis, recalage OSRM `nearest` puis matrices OSRM.

Le plan cartésien est en km depuis le dépôt. Ces données sont **aléatoires**, pas réelles.

## Architecture

- `core/` : modèle, fonction objectif commune AG/ACO, validation, instances et projection.
- `optimization/` : opérateurs, AG giant tour + Split de Prins vectorisé, ACO capacitaire
  vectorisé.
- `routing/` : client OSRM, secours haversine.
- `visualization/` : Matplotlib, Folium, serveur HTTP local pour les tuiles.
- `gui/` : PyQt5, workers QThread.
- `tests/` : tests unitaires du cœur.
