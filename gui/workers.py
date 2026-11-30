"""Workers QThread : chargement d'instance, optimisation, géométries OSRM."""
from __future__ import annotations

import logging
import time
import traceback

from PyQt5.QtCore import QThread, pyqtSignal

from core.models import CVRPInstance
from core.vrp_instance import generate_instance, load_instance
from optimization.ant_colony import ACOParams, run_aco
from optimization.genetic_algorithm import GAParams, run_ga
from optimization.operators import RunControl
from routing import osrm_client

log = logging.getLogger(__name__)


class InstanceWorker(QThread):
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object, bool)
    failed = pyqtSignal(str)

    def __init__(self, filename: str | None = None, note: str = "",
                 generate: tuple[int, int] | None = None):
        super().__init__()
        self.filename, self.note, self.generate = filename, note, generate

    def run(self) -> None:
        try:
            if self.generate is not None:
                n, seed = self.generate
                inst, snapped = generate_instance(n, seed, self.progress.emit)
            else:
                inst, snapped = load_instance(self.filename, self.progress.emit, self.note)
            self.done.emit(inst, snapped)
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            self.failed.emit(f"Chargement de l'instance impossible : {e}")


class OptimizeWorker(QThread):
    progress = pyqtSignal(int, object)     # itération, données
    done = pyqtSignal(object, object)      # Solution, historique
    failed = pyqtSignal(str)

    def __init__(self, inst: CVRPInstance, algo: str, params):
        super().__init__()
        self.inst, self.algo, self.params = inst, algo, params
        self.control = RunControl()
        self._last = 0.0

    def _cb(self, it: int, data: dict) -> None:
        now = time.perf_counter()
        if data.get("routes") is not None or now - self._last > 0.15 or it == data["total"]:
            self._last = now
            self.progress.emit(it, data)

    def run(self) -> None:
        try:
            if self.algo == "AG":
                sol, hist = run_ga(self.inst, self.params, self._cb, self.control)
            else:
                sol, hist = run_aco(self.inst, self.params, self._cb, self.control)
            self.done.emit(sol, hist)
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            self.failed.emit(f"Erreur pendant l'optimisation : {e}")

    def stop(self) -> None:
        self.control.stop()


class RoutesWorker(QThread):
    """Récupère les géométries OSRM (overview=full) de chaque tournée."""
    done = pyqtSignal(list, bool)          # géométries, approximation ?

    def __init__(self, inst: CVRPInstance, routes: list[list[int]]):
        super().__init__()
        self.inst, self.routes = inst, routes

    def run(self) -> None:
        geoms: list[dict] = []
        try:
            for r in self.routes:
                geoms.append(osrm_client.route([(self.inst.nodes[k].lat, self.inst.nodes[k].lon)
                                                for k in r]))
            self.done.emit(geoms, False)
        except Exception as e:  # noqa: BLE001
            log.error("Géométries OSRM indisponibles : %s", e)
            self.done.emit([], True)


# ====================================================================== V2 : HPO
class HPOWorker(QThread):
    """Recherche Optuna / KerasTuner via hpo.hpo_manager.get_config (arrêt coopératif)."""
    trial = pyqtSignal(object, int)        # TrialRecord, nombre de trials terminés
    done = pyqtSignal(object)              # HPOConfig
    failed = pyqtSignal(str)

    def __init__(self, inst: CVRPInstance, mode: str, algo: str, manual: dict, n_trials: int,
                 fixed: dict | None, space: dict | None, seed: int):
        super().__init__()
        self.inst, self.mode, self.algo, self.manual = inst, mode, algo, manual
        self.n_trials, self.fixed, self.space, self.seed = n_trials, fixed, space, seed
        self.opt = None
        self._stop_requested = False

    def _hook(self, opt) -> None:
        self.opt = opt
        if self._stop_requested:
            opt.stop()

    def run(self) -> None:
        from hpo.hpo_manager import get_config
        try:
            cfg = get_config(self.mode, self.algo, self.inst, manual=self.manual, seed=self.seed,
                             n_trials=self.n_trials, fixed=self.fixed, space=self.space,
                             on_trial=lambda rec, recs: self.trial.emit(rec, len(recs)),
                             optimizer_hook=self._hook)
            self.done.emit(cfg)
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            if self._stop_requested:
                self.failed.emit(f"{self.mode} arrêté avant la fin du premier trial : aucune configuration.")
            else:
                self.failed.emit(f"{self.mode} : {e}")

    def stop(self) -> None:
        self._stop_requested = True
        if self.opt is not None:
            self.opt.stop()


class AgentsWorker(QThread):
    """IA agentique (3 agents + orchestrateur, SDK Antigravity). Le SDK ne peut pas être interrompu :
    « Arrêter » abandonne la session (résultat ignoré), l'interface reprend la main immédiatement."""
    done = pyqtSignal(object)              # HPOConfig
    failed = pyqtSignal(str)

    def __init__(self, inst: CVRPInstance, algo: str, manual: dict, fixed: dict | None, seed: int):
        super().__init__()
        self.inst, self.algo, self.manual, self.fixed, self.seed = inst, algo, manual, fixed, seed
        self.abandoned = False

    def run(self) -> None:
        from hpo.hpo_manager import get_config
        try:
            cfg = get_config("IA agentique", self.algo, self.inst, manual=self.manual, seed=self.seed,
                             fixed=self.fixed)
            if not self.abandoned:
                self.done.emit(cfg)
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            if not self.abandoned:
                self.failed.emit(f"IA agentique : {e}")

    def stop(self) -> None:
        self.abandoned = True


class CompareWorker(QThread):
    """Comparaison AG / ACO : mêmes instances, mêmes graines, configuration de départ du formulaire."""
    progress = pyqtSignal(int, int, str)
    row = pyqtSignal(dict)
    done = pyqtSignal(list, str)           # lignes agrégées, fichier enregistré
    failed = pyqtSignal(str)

    def __init__(self, instances: list[tuple[str, str, str]], ga: GAParams, aco: ACOParams,
                 seeds=(1, 2, 3)):
        super().__init__()
        self.instances, self.ga, self.aco, self.seeds = instances, ga, aco, list(seeds)
        self.control = RunControl()

    def run(self) -> None:
        import dataclasses
        import json
        from datetime import datetime

        import numpy as np

        from config.settings import DATA_DIR
        try:
            total = len(self.instances) * 2 * len(self.seeds)
            k, runs, rows = 0, [], []
            for label, filename, note in self.instances:
                self.progress.emit(k, total, f"Chargement de {label} (cache OSRM)…")
                inst, _ = load_instance(filename, None, note)
                for algo, p0, runner in (("AG", self.ga, run_ga), ("ACO", self.aco, run_aco)):
                    res = []
                    for s in self.seeds:
                        if self.control.stopped:
                            self.failed.emit("Comparaison arrêtée par l'utilisateur (rien n'est enregistré).")
                            return
                        self.progress.emit(k, total, f"{label} — {algo}, graine {s}…")
                        sol, _ = runner(inst, dataclasses.replace(p0, seed=s), None, self.control)
                        if self.control.stopped:
                            continue
                        res.append(sol)
                        runs.append({"instance": inst.name, "algorithme": algo, "graine": s,
                                     "distance_km": round(sol.distance_km, 3),
                                     "duree_min": round(sol.duration_s / 60, 2),
                                     "objectif": round(sol.objective, 3), "realisable": sol.feasible,
                                     "tournees": len(sol.routes), "temps_s": round(sol.elapsed_s, 3)})
                        k += 1
                    if not res:
                        continue
                    d = np.array([x.distance_km for x in res])
                    r = {"instance": inst.name, "label": label, "algorithme": algo,
                         "distance_moyenne_km": round(float(d.mean()), 3),
                         "ecart_type_km": round(float(d.std()), 3),
                         "meilleure_km": round(float(d.min()), 3),
                         "temps_moyen_s": round(float(np.mean([x.elapsed_s for x in res])), 3),
                         "realisables": f"{sum(x.feasible for x in res)}/{len(res)}",
                         "matrice": inst.matrix_source}
                    rows.append(r)
                    self.row.emit(r)
            out_dir = DATA_DIR / "experiments"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = out_dir / f"comparaison_ag_aco_{stamp}.json"
            path.write_text(json.dumps({
                "date": datetime.now().isoformat(timespec="seconds"), "graines": self.seeds,
                "config_ag": dataclasses.asdict(self.ga), "config_aco": dataclasses.asdict(self.aco),
                "note": "Même configuration de départ (formulaire Q1) pour chaque graine ; capacités du benchmark.",
                "resume": rows, "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
            import csv
            with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter=";")
                w.writeheader()
                w.writerows(rows)
            self.progress.emit(total, total, "Comparaison terminée.")
            self.done.emit(rows, str(path))
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            self.failed.emit(f"Comparaison impossible : {e}")

    def stop(self) -> None:
        self.control.stop()


# ====================================================================== V3 : jumeau numérique
class ReoptWorker(QThread):
    """Ré-optimisation AG / ACO des clients restants (DigitalTwin.reoptimize est bloquant)."""
    done = pyqtSignal(object, dict)        # twin, rapport
    failed = pyqtSignal(str)

    def __init__(self, twin, algo: str):
        super().__init__()
        self.twin, self.algo = twin, algo

    def run(self) -> None:
        try:
            self.done.emit(self.twin, self.twin.reoptimize(self.algo))
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            self.failed.emit(f"Ré-optimisation impossible : {e}")


class LegsWorker(QThread):
    """Géométries OSRM réelles des nouveaux tronçons (i, j) créés par une perturbation ou une
    ré-optimisation. Résultat : {(i, j): [[lat, lon], ...]} ; tronçons en échec omis."""
    done = pyqtSignal(object, dict, int)   # twin, tronçons, nombre d'échecs

    def __init__(self, twin, inst: CVRPInstance, pairs: list[tuple[int, int]]):
        super().__init__()
        self.twin, self.inst, self.pairs = twin, inst, pairs

    def run(self) -> None:
        out, failed = {}, 0
        for i, j in self.pairs:
            a, b = self.inst.nodes[i], self.inst.nodes[j]
            try:
                g = osrm_client.route([(a.lat, a.lon), (b.lat, b.lon)])
                out[(i, j)] = [[la, lo] for lo, la in g["geometry"]]
            except Exception as e:  # noqa: BLE001
                failed += 1
                log.warning("Tronçon OSRM %s→%s indisponible : %s", i, j, e)
        self.done.emit(self.twin, out, failed)


# ====================================================================== Full agentic
class PilotWorker(QThread):
    """Agent pilote (hpo/agents/pilot.py). « Arrêter » : les outils refusent tout nouvel appel, les runs en cours
    s'interrompent (RunControl) et l'interface reprend la main immédiatement (session abandonnée)."""
    step = pyqtSignal(dict)
    done = pyqtSignal(object)              # PilotSession
    failed = pyqtSignal(str)

    def __init__(self, inst: CVRPInstance):
        super().__init__()
        self.inst = inst
        self.control = RunControl()
        self.abandoned = False

    def _emit_step(self, s: dict) -> None:
        if not self.abandoned:
            self.step.emit(s)

    def run(self) -> None:
        from hpo.agents.pilot import PilotStopped, run_pilot_session
        try:
            s = run_pilot_session(self.inst, self._emit_step, self.control)
            if not self.abandoned:
                self.done.emit(s)
        except PilotStopped:
            if not self.abandoned:
                self.failed.emit("Full agentic arrêté par l'utilisateur : aucune configuration.")
        except Exception as e:  # noqa: BLE001
            log.error(traceback.format_exc())
            if not self.abandoned:
                self.failed.emit(f"Full agentic : {e}")

    def stop(self) -> None:
        self.abandoned = True
        self.control.stop()
