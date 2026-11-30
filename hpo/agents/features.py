"""Agent Maroc / Données locales — partie Python : caractéristiques de l'instance et règles de secours.

Toutes les valeurs sont CALCULÉES à partir de l'instance chargée (demandes, capacités, matrice
routière, coordonnées) : rien n'est demandé au modèle de langage. Les règles de recommandation
ci-dessous servent de décision de secours Python ; ce sont des heuristiques usuelles de la
littérature (AG : population ≈ 2n ; Ant System : m ≈ n, α = 1, β ∈ [2, 5], ρ ≈ 0,1), pas des
résultats mesurés.
"""
from __future__ import annotations

import math

import numpy as np

from core.models import CVRPInstance
from hpo.search_space import GA, SPACES, check_algorithm, snap


def _haversine_km(a, b) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def instance_features(inst: CVRPInstance) -> dict:
    n = inst.n_customers
    caps = np.asarray(inst.capacities, dtype=float)
    dem = inst.demands[1:]
    total = float(dem.sum())
    f = {
        "instance": inst.name, "n_clients": n, "n_vehicules": int(len(caps)),
        "capacite_min": float(caps.min()), "capacite_max": float(caps.max()),
        "flotte_homogene": bool(np.all(caps == caps[0])),
        "demande_totale": total, "demande_moyenne": round(float(dem.mean()), 2),
        "demande_ecart_type": round(float(dem.std()), 2),
        "demande_cv": round(float(dem.std() / dem.mean()), 3) if dem.mean() > 0 else 0.0,
        "demande_max": float(dem.max()),
        "demande_max_sur_capacite_min": round(float(dem.max() / caps.min()), 3),
        "taux_remplissage": round(total / float(caps.sum()), 3),
        "clients_par_vehicule": round(n / len(caps), 2),
        "vehicules_minimum": int(math.ceil(total / caps.max())),
        "source_matrice": inst.matrix_source or "inconnue",
        "matrice_approximative": bool(inst.approximate),
    }
    D = inst.dist_km
    if D is not None:
        D = np.asarray(D, dtype=float)
        dep = D[0, 1:]
        cc = D[1:, 1:].copy()
        np.fill_diagonal(cc, np.inf)
        nn = cc.min(axis=1)
        sym = (D + D.T) / 2
        off = ~np.eye(len(D), dtype=bool)
        f.update({
            "dist_depot_moyenne_km": round(float(dep.mean()), 3),
            "dist_depot_max_km": round(float(dep.max()), 3),
            "dispersion_cv_dist_depot": round(float(dep.std() / dep.mean()), 3) if dep.mean() > 0 else 0.0,
            "dist_plus_proche_voisin_moyenne_km": round(float(nn.mean()), 3),
            "dist_moyenne_entre_clients_km": round(float(cc[np.isfinite(cc)].mean()), 3) if n > 1 else 0.0,
            "asymetrie_moyenne": round(float((np.abs(D - D.T)[off] / np.maximum(sym[off], 1e-9)).mean()), 3),
        })
        f["indice_regroupement"] = (round(f["dist_plus_proche_voisin_moyenne_km"]
                                          / f["dist_moyenne_entre_clients_km"], 3)
                                    if f.get("dist_moyenne_entre_clients_km") else 0.0)
    has_gps = all(nd.lat or nd.lon for nd in inst.nodes)
    if has_gps:
        d0 = (inst.nodes[0].lat, inst.nodes[0].lon)
        g = [_haversine_km(d0, (nd.lat, nd.lon)) for nd in inst.nodes[1:]]
        lat = np.array([nd.lat for nd in inst.nodes[1:]])
        lon = np.array([nd.lon for nd in inst.nodes[1:]])
        f.update({"zone_gps": True, "rayon_vol_oiseau_moyen_km": round(float(np.mean(g)), 3),
                  "excentrement_depot_km": round(_haversine_km(d0, (lat.mean(), lon.mean())), 3)})
    else:
        xy = np.array([[nd.bench_x, nd.bench_y] for nd in inst.nodes])
        c = xy[1:].mean(axis=0)
        r = np.linalg.norm(xy[1:] - c, axis=1).mean()
        f.update({"zone_gps": False,
                  "excentrement_depot_relatif": round(float(np.linalg.norm(xy[0] - c) / r), 3) if r else 0.0})
    return f


def features_text(f: dict) -> str:
    return "\n".join(f"- {k} : {v}" for k, v in f.items())


def rule_based_config(algorithm: str, f: dict) -> tuple[dict, str]:
    """Recommandation Python déterministe (décision de secours), bornée par l'espace de recherche."""
    algorithm = check_algorithm(algorithm)
    sp = SPACES[algorithm]
    n, fill = f["n_clients"], f["taux_remplissage"]
    tight = fill >= 0.9 or f.get("demande_max_sur_capacite_min", 0) >= 0.5
    if algorithm == GA:
        cfg = {"population": snap(sp["population"], 2 * n), "generations": snap(sp["generations"], 4 * n),
               "crossover": "OX", "p_crossover": 0.9, "mutation": "inversion",
               "p_mutation": 0.3 if tight else 0.2, "selection": "tournoi", "tournament_k": 3,
               "elitism": 2}
        why = (f"Règles Python : population ≈ 2n = {2 * n} (bornée), générations ≈ 4n, OX + inversion "
               f"(adaptés au giant tour + Split), tournoi k = 3, 2 élites ; taux de remplissage {fill:.0%}"
               f"{' élevé : mutation portée à 0,3 pour diversifier' if tight else ' : mutation 0,2'}.")
    else:
        cfg = {"n_ants": snap(sp["n_ants"], n), "iterations": snap(sp["iterations"], 4 * n),
               "alpha": 1.0, "beta": 2.5 if tight else 3.0, "rho": 0.1, "elitist": 1.0}
        why = (f"Règles Python : m ≈ n = {n} fourmis (borné), itérations ≈ 4n, α = 1, ρ = 0,1, renfort "
               f"élitiste e = 1 ; taux de remplissage {fill:.0%}"
               f"{' élevé : β réduit à 2,5 (la capacité, pas seulement la distance, guide le choix)' if tight else ' : β = 3'}.")
    return cfg, why
