"""Jumeau numérique : tests rapides, sans réseau (géométries absentes → segments droits)."""
import pytest

from digital_twin import Congestion, DigitalTwin, SimConfig, UrgentCustomer
from optimization.genetic_algorithm import GAParams, run_ga


@pytest.fixture
def twin(random_inst):
    for k, n in enumerate(random_inst.nodes):          # GPS fictifs pour l'interpolation
        n.lat, n.lon = 33.55 + n.bench_y * 1e-4, -7.63 + n.bench_x * 1e-4
    sol, _ = run_ga(random_inst, GAParams(population=20, generations=20, seed=1))
    return DigitalTwin(random_inst, sol, geometries=[], config=SimConfig(time_step_s=30))


def test_run_to_end_delivers_everyone(twin):
    twin.start()
    twin.tick(10.0)
    s = twin.state(with_paths=True)
    assert s["t_s"] == pytest.approx(600.0)
    assert all("lat" in v and v["remaining_path"] for v in s["vehicles"] if v["status"] != "inactif")
    twin.run_to_end()
    k = twin.state()["kpi"]
    assert k["deliveries_done"] == 25 and k["deliveries_pct"] == 100.0
    planned = sum(twin.eng.dist[r[:-1], r[1:]].sum() for r in
                  [[0] + v.delivered + [0] for v in twin.eng.vehicles if v.delivered])
    assert k["distance_km"] == pytest.approx(planned)
    assert k["co2_kg"] == pytest.approx(k["distance_km"] * 0.10 * 2.6765, rel=1e-3)


def test_congestion_and_urgent_then_reoptimize(twin):
    twin.step(600)
    end0 = twin.eng.projection()["makespan_s"]
    rec = twin.inject(Congestion(multiplier=3.0, zone=(33.555, -7.625, 50.0)))
    assert rec["simulated"] and rec["impact"]["fin_prevue_apres_s"] > end0
    pending = [c for v in twin.eng.vehicles for c in v.plan]
    rec = twin.inject(UrgentCustomer(customer=pending[-1]))
    assert rec["impact"]["eta_client_apres_s"] <= rec["impact"]["eta_client_avant_s"] + 1e-6
    rep = twin.reoptimize("AG", GAParams(population=20, generations=20, seed=3))
    assert "impact" in rep and rep["simulated_context"]
    twin.run_to_end()
    assert len(twin.eng.delivered_at) + len(twin.eng.unassigned) == 25
    assert all(e["simulated"] for e in twin.state()["events"] if e["kind"] == "perturbation")
