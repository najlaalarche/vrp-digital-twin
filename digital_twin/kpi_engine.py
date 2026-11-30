"""KPI calculés uniquement à partir de l'état de la simulation.

CO2 estimé = distance parcourue (km) × consommation (L/km) × facteur d'émission (kg CO2/L).

Facteur d'émission du gazole (combustion seule, CO2, « tank-to-wheel ») dérivé des
valeurs par défaut du GIEC :
  - IPCC 2006 Guidelines for National GHG Inventories, Vol. 2 (Energy), ch. 3, tableau 3.2.1 :
    gazole, transport routier : 74 100 kg CO2 / TJ ;
  - même ouvrage, Vol. 2, ch. 1, tableau 1.2 : PCI du gazole 43,0 TJ / Gg (= 43,0 MJ/kg) ;
  - masse volumique 0,84 kg/L (norme EN 590 : 0,820 – 0,845 kg/L).
  → 74,1 g/MJ × 43,0 MJ/kg × 0,84 kg/L ≈ 2,68 kg CO2 / L.
Consommation : 10 L/100 km = HYPOTHÈSE de travail (utilitaire léger diesel), à ajuster ;
la charge transportée n'est pas prise en compte. Pas de CH4/N2O ni d'amont (puits-au-réservoir).
"""
from __future__ import annotations

from dataclasses import dataclass

from digital_twin.simulation_engine import DONE, IDLE, STATUS_LABELS, SimulationEngine

IPCC_DIESEL_KG_PER_TJ = 74_100.0
IPCC_DIESEL_NCV_MJ_PER_KG = 43.0
DIESEL_DENSITY_KG_PER_L = 0.84
EF_SOURCE = ("IPCC 2006 Guidelines, Vol. 2 ch. 3 tab. 3.2.1 (74 100 kg CO2/TJ) et ch. 1 tab. 1.2 "
             "(PCI 43,0 MJ/kg), masse volumique 0,84 kg/L (EN 590)")


@dataclass
class EmissionModel:
    fuel_l_per_100km: float = 10.0      # HYPOTHÈSE paramétrable
    ef_kg_per_l: float = (IPCC_DIESEL_KG_PER_TJ / 1e6 * IPCC_DIESEL_NCV_MJ_PER_KG
                          * DIESEL_DENSITY_KG_PER_L)   # ≈ 2,68 kg CO2 / L

    def co2_kg(self, km: float) -> float:
        return km * self.fuel_l_per_100km / 100.0 * self.ef_kg_per_l


def fmt_hms(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def compute_kpis(eng: SimulationEngine, em: EmissionModel | None = None) -> dict:
    em = em or EmissionModel()
    n = eng.inst.n_customers
    done = len(eng.delivered_at)
    dist = sum(v.distance_km for v in eng.vehicles)
    used = [v for v in eng.vehicles if v.trips > 0 or v.plan or v.status not in (IDLE,)]
    cap_used = sum(v.capacity for v in used) or 1.0
    planned_load = float(eng.dem[1:].sum())
    per = []
    for v in eng.vehicles:
        per.append({"id": v.vid, "status": v.status, "status_label": STATUS_LABELS[v.status],
                    "load": v.load, "capacity": v.capacity,
                    "fill_pct": 100.0 * v.load / v.capacity if v.capacity else 0.0,
                    "initial_fill_pct": 100.0 * v.initial_load / v.capacity if v.capacity else 0.0,
                    "delivered": len(v.delivered),
                    "remaining_stops": len(v.plan) + (1 if eng.committed(v) else 0),
                    "distance_km": v.distance_km, "co2_kg": em.co2_kg(v.distance_km)})
    proj = eng.projection()
    return {
        "elapsed_s": eng.t, "elapsed_hms": fmt_hms(eng.t),
        "deliveries_done": done, "deliveries_remaining": n - done,
        "deliveries_pct": 100.0 * done / n if n else 100.0,
        "unassigned": len(eng.unassigned),
        "distance_km": dist,
        "co2_kg": em.co2_kg(dist),
        "co2_note": f"Estimation : {em.fuel_l_per_100km:g} L/100 km (hypothèse) × "
                    f"{em.ef_kg_per_l:.2f} kg CO2/L ({EF_SOURCE})",
        # taux de remplissage de la flotte engagée : demande totale / capacité des véhicules utilisés
        "fleet_fill_pct": 100.0 * planned_load / cap_used,
        "onboard_fill_pct": 100.0 * sum(v.load for v in used) / cap_used,
        "vehicles_active": sum(1 for v in eng.vehicles if v.status not in (DONE, IDLE)),
        "projected_end_s": proj["makespan_s"], "projected_end_hms": fmt_hms(proj["makespan_s"]),
        "projected_total_km": proj["total_km"],
        "active_congestions": eng.congestion.active(eng.t),
        "vehicles": per,
    }
