"""Onglet 1 — Poste de commande d'optimisation (4 quadrants)."""
from __future__ import annotations

import json
import time
from datetime import datetime

from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
                             QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar,
                             QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from config.settings import CITY, DATA_DIR, INSTANCES, MAPS_DIR, VEHICLE_COLORS
from core.constraints import validate
from core.models import CVRPInstance, Solution
from core.objective_function import evaluate
from gui.hpo_panels import AgentsPanel, CompareDialog, HPOResultsPanel, PilotPanel
from gui.workers import (AgentsWorker, CompareWorker, HPOWorker, InstanceWorker, OptimizeWorker,
                         PilotWorker, RoutesWorker)
from hpo.search_space import SPACES
from optimization.ant_colony import ACOParams
from optimization.genetic_algorithm import GAParams
from visualization.folium_map import build_map
from visualization.map_server import MapServer
from visualization.plots import CartesianCanvas, PerformanceCanvas

FULL_AGENTIC = "Full agentic"
AUTO_ALGO = "Auto (agent)"

# (attribut, libellé, min, max, pas/décimales, description) ou (attribut, libellé, [choix], description)
GA_FIELDS = [
    ("population", "Taille de population", 4, 1000, 0, "Nombre d'individus (giant tours)."),
    ("generations", "Générations", 1, 20000, 0, "Nombre maximal de générations."),
    ("crossover", "Croisement", ["OX", "PMX"], "OX : ordre conservé ; PMX : correspondance partielle."),
    ("p_crossover", "Prob. croisement", 0.0, 1.0, 2, "Probabilité d'appliquer le croisement."),
    ("mutation", "Mutation", ["inversion", "swap"], "Inversion d'un segment ou échange de 2 gènes."),
    ("p_mutation", "Prob. mutation", 0.0, 1.0, 2, "Probabilité de muter un enfant."),
    ("selection", "Sélection", ["tournoi", "roulette"], "Tournoi de k individus ou roue biaisée (1/f)."),
    ("tournament_k", "Taille du tournoi k", 2, 20, 0, "Utilisé seulement avec la sélection tournoi."),
    ("elitism", "Élitisme", 0, 50, 0, "Meilleurs individus recopiés tels quels."),
    ("patience", "Arrêt si stagnation", 0, 5000, 0, "Générations sans amélioration avant arrêt (0 = désactivé)."),
    ("seed", "Graine", 0, 999999, 0, "Graine aléatoire (reproductibilité)."),
]
ACO_FIELDS = [
    ("n_ants", "Nombre de fourmis m", 1, 500, 0, "Fourmis construisant une solution par itération."),
    ("iterations", "Itérations", 1, 20000, 0, "Nombre d'itérations de la colonie."),
    ("alpha", "α (phéromone)", 0.01, 10.0, 2, "Poids de la phéromone τ dans la règle de choix."),
    ("beta", "β (visibilité 1/d)", 0.01, 15.0, 2, "Poids de la visibilité η = 1/d."),
    ("rho", "ρ (évaporation)", 0.01, 0.99, 2, "τ ← (1−ρ)·τ à chaque itération."),
    ("q", "Q (dépôt)", 0.01, 1000.0, 2, "Chaque fourmi dépose Q / f(solution)."),
    ("tau0", "τ0 (0 = auto)", 0.0, 100.0, 4, "Phéromone initiale ; 0 = m / f(plus proche voisin)."),
    ("elitist", "Renfort élitiste e", 0.0, 50.0, 1, "Dépôt e·Q/f* sur la meilleure solution (0 = AS pur)."),
    ("seed", "Graine", 0, 999999, 0, "Graine aléatoire (reproductibilité)."),
]


class ParamForm(QWidget):
    def __init__(self, spec, defaults):
        super().__init__()
        self.widgets = {}
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignLeft)
        for f in spec:
            attr, label = f[0], f[1]
            if isinstance(f[2], list):
                w = QComboBox()
                w.addItems(f[2])
                w.setCurrentText(str(getattr(defaults, attr)))
                desc = f[3]
            else:
                lo, hi, dec, desc = f[2], f[3], f[4], f[5]
                if dec == 0:
                    w = QSpinBox()
                    w.setRange(int(lo), int(hi))
                else:
                    w = QDoubleSpinBox()
                    w.setDecimals(dec)
                    w.setRange(lo, hi)
                    w.setSingleStep(10 ** -min(dec, 2))
                w.setValue(getattr(defaults, attr))
                desc = f"{desc}  [bornes : {lo} – {hi}]"
            w.setToolTip(desc)
            lab = QLabel(label)
            lab.setToolTip(desc)
            form.addRow(lab, w)
            self.widgets[attr] = w

    def values(self) -> dict:
        return {a: (w.currentText() if isinstance(w, QComboBox) else w.value())
                for a, w in self.widgets.items()}

    def set_values(self, values: dict) -> None:
        for a, v in values.items():
            w = self.widgets.get(a)
            if isinstance(w, QComboBox):
                w.setCurrentText(str(v))
            elif w is not None:
                w.setValue(v)


def _disabled_items(combo: QComboBox, labels: list[tuple[str, bool]]) -> None:
    for text, enabled in labels:
        combo.addItem(text)
        combo.model().item(combo.count() - 1).setEnabled(enabled)


class OptimizationTab(QWidget):
    # (instance, solution, géométries OSRM ou [], tracés approximatifs ?) -> onglet 2
    solution_ready = pyqtSignal(object, object, list, bool)

    def __init__(self):
        super().__init__()
        self.inst: CVRPInstance | None = None
        self.sol: Solution | None = None
        self.worker = None
        self.server = MapServer(MAPS_DIR)
        self.hist = {"best": [], "mean": []}
        self.end_msg = ""
        self.loaded_index: int | None = None    # index (liste « Instance ») de l'instance affichée
        self.loading_index: int | None = None   # index en cours de chargement
        self.info_base = "—"
        self.pending_cfg = None                 # proposition IA agentique en attente de validation
        self.pending_pilot = None               # proposition Full agentic en attente de validation
        self._orphans: list = []                # sessions d'agents abandonnées (encore en cours)
        self.compare_dlg = None

        grid = QSplitter(Qt.Horizontal)
        left = QSplitter(Qt.Vertical)
        right = QSplitter(Qt.Vertical)
        left.addWidget(self._q1())
        left.addWidget(self._box("Q3 — Convergence et distribution des charges", self._q3()))
        right.addWidget(self._box("Q2 — Plan cartésien des tournées", self._q2()))
        right.addWidget(self._box("Q4 — Carte réelle (OSRM + Folium)", self._q4()))
        grid.addWidget(left)
        grid.addWidget(right)
        grid.setSizes([620, 760])
        left.setSizes([560, 380])
        right.setSizes([420, 520])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(grid)
        self.load_instance()
        self.instance_cb.currentIndexChanged.connect(self._on_instance_selected)

    # ---------------------------------------------------------------- construction
    @staticmethod
    def _box(title: str, w: QWidget) -> QGroupBox:
        g = QGroupBox(title)
        v = QVBoxLayout(g)
        v.setContentsMargins(6, 14, 6, 6)
        v.addWidget(w)
        return g

    def _q1(self) -> QWidget:
        body = QWidget()
        v = QVBoxLayout(body)
        v.setSpacing(6)

        data = QGroupBox("Données")
        f = QFormLayout(data)
        self.city = QComboBox()
        self.city.addItem(CITY)
        self.instance_cb = QComboBox()
        _disabled_items(self.instance_cb, [(t, ok) for t, _, ok, _ in INSTANCES]
                        + [("Instance générée (bouton Générer)", True)])
        self.btn_load = QPushButton("Charger + matrices OSRM")
        self.btn_load.clicked.connect(self.load_instance)
        self.btn_gen = QPushButton("Générer")
        self.btn_gen.setToolTip("N clients aléatoires dans la zone d'étude (graine, demandes "
                                "aléatoires, recalage OSRM, matrices OSRM).")
        self.btn_gen.clicked.connect(self.generate_instance)
        row = QHBoxLayout()
        row.addWidget(self.btn_load)
        row.addWidget(self.btn_gen)
        gen = QHBoxLayout()
        self.gen_n = QSpinBox()
        self.gen_n.setRange(2, 400)
        self.gen_n.setValue(30)
        self.gen_n.setToolTip("Nombre de clients à générer [bornes : 2 – 400].")
        self.gen_seed = QSpinBox()
        self.gen_seed.setRange(0, 999999)
        self.gen_seed.setValue(42)
        self.gen_seed.setToolTip("Graine du générateur aléatoire (reproductibilité).")
        gen.addWidget(QLabel("N clients"))
        gen.addWidget(self.gen_n, 1)
        gen.addWidget(QLabel("Graine"))
        gen.addWidget(self.gen_seed, 1)
        self.inst_info = QLabel("—")
        self.inst_info.setWordWrap(True)
        self.inst_info.setObjectName("info")
        f.addRow("Ville", self.city)
        f.addRow("Instance", self.instance_cb)
        f.addRow("Génération", gen)
        f.addRow(row)
        f.addRow(self.inst_info)
        v.addWidget(data)

        fleet = QGroupBox("Flotte (capacités modifiables)")
        fl = QVBoxLayout(fleet)
        self.fleet = QTableWidget(0, 2)
        self.fleet.setHorizontalHeaderLabels(["Véhicule", "Capacité"])
        self.fleet.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.fleet.verticalHeader().setVisible(False)
        self.fleet.setMaximumHeight(150)
        fl.addWidget(self.fleet)
        v.addWidget(fleet)

        algo = QGroupBox("Algorithme et hyperparamètres")
        a = QVBoxLayout(algo)
        top = QFormLayout()
        self.algo_cb = QComboBox()
        self.algo_cb.addItems(["AG — Algorithme génétique (giant tour + Split)",
                               "ACO — Colonie de fourmis"])
        self.hpo_cb = QComboBox()
        self.hpo_cb.addItems(["Manuel", "Optuna", "KerasTuner", "IA agentique", FULL_AGENTIC])
        top.addRow("Algorithme", self.algo_cb)
        top.addRow("Mode HPO", self.hpo_cb)
        a.addLayout(top)
        self.hpo_opts = QWidget()
        ho = QFormLayout(self.hpo_opts)
        ho.setContentsMargins(0, 0, 0, 0)
        self.n_trials = QSpinBox()
        self.n_trials.setRange(1, 200)
        self.n_trials.setValue(20)
        self.n_trials.setToolTip("Nombre de trials Optuna / KerasTuner (2 graines par trial) "
                                 "[bornes : 1 – 200 ; KerasTuner : 100 max].")
        self.trials_lab = QLabel("Nombre de trials")
        ho.addRow(self.trials_lab, self.n_trials)
        fx = QHBoxLayout()
        self.fixed_cb = QCheckBox("Budget fixe")
        self.fixed_cb.setToolTip("Paramètres « fixed » imposés pendant la recherche (non réglés) : limite "
                                 "le temps de calcul, conseillé pour N300K13.")
        self.fixed_iter = QSpinBox()
        self.fixed_iter.setRange(1, 5000)
        self.fixed_pop = QSpinBox()
        self.fixed_pop.setRange(2, 1000)
        self.fixed_iter_lab, self.fixed_pop_lab = QLabel(), QLabel()
        fx.addWidget(self.fixed_cb)
        fx.addWidget(self.fixed_iter_lab)
        fx.addWidget(self.fixed_iter, 1)
        fx.addWidget(self.fixed_pop_lab)
        fx.addWidget(self.fixed_pop, 1)
        ho.addRow(fx)
        a.addWidget(self.hpo_opts)
        self.hpo_cb.currentIndexChanged.connect(self._on_mode)
        self.algo_cb.currentIndexChanged.connect(self._on_mode)
        self.stack = QStackedWidget()
        self.ga_form = ParamForm(GA_FIELDS, GAParams())
        self.aco_form = ParamForm(ACO_FIELDS, ACOParams())
        self.stack.addWidget(self.ga_form)
        self.stack.addWidget(self.aco_form)
        self.algo_cb.currentIndexChanged.connect(self.stack.setCurrentIndex)
        a.addWidget(self.stack)
        v.addWidget(algo)

        self.hpo_panel = HPOResultsPanel()
        v.addWidget(self.hpo_panel)
        self.agents = AgentsPanel()
        self.agents.accepted.connect(self._agents_accept)
        self.agents.modify.connect(self._agents_modify)
        self.agents.refused.connect(self._agents_refuse)
        v.addWidget(self.agents)
        self.pilot = PilotPanel()
        self.pilot.accepted.connect(self._pilot_accept)
        self.pilot.modify.connect(self._pilot_modify)
        self.pilot.refused.connect(self._pilot_refuse)
        v.addWidget(self.pilot)

        run = QGroupBox("Exécution")
        r = QVBoxLayout(run)
        btns = QHBoxLayout()
        self.btn_run = QPushButton("Lancer l'optimisation")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self.start)
        self.btn_stop = QPushButton("Arrêter")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_cmp = QPushButton("Comparer AG / ACO")
        self.btn_cmp.setToolTip("AG et ACO avec la configuration actuelle du formulaire, sur N32K5 et "
                                "N68K10, graines 1, 2, 3. Résultats enregistrés dans data/experiments/.")
        self.btn_cmp.clicked.connect(self.compare)
        btns.addWidget(self.btn_run, 2)
        btns.addWidget(self.btn_stop, 1)
        btns.addWidget(self.btn_cmp, 1)
        self.progress = QProgressBar()
        self.status = QLabel("Prêt.")
        self.status.setWordWrap(True)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.result.setObjectName("info")
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        r.addLayout(btns)
        r.addWidget(self.progress)
        r.addWidget(self.status)
        r.addWidget(self.result)
        v.addWidget(run)
        v.addStretch()

        self._on_mode()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        return self._box("Q1 — Paramétrage, instances, HPO", scroll)

    def _q2(self) -> QWidget:
        self.cart = CartesianCanvas()
        return self.cart

    def _q3(self) -> QWidget:
        self.perf = PerformanceCanvas()
        return self.perf

    def _q4(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        self.web = QWebEngineView()
        self.route_info = QLabel("")
        self.route_info.setWordWrap(True)
        self.route_info.setObjectName("info")
        v.addWidget(self.web, 1)
        v.addWidget(self.route_info)
        return w

    # ---------------------------------------------------------------- instance
    def _busy(self, busy: bool) -> None:
        # « Lancer » uniquement si l'instance affichée est bien celle choisie dans la liste
        same = self.inst is not None and self.instance_cb.currentIndex() == self.loaded_index
        self.btn_run.setEnabled(not busy and same)
        self.btn_load.setEnabled(not busy)
        self.btn_gen.setEnabled(not busy)
        self.btn_cmp.setEnabled(not busy)
        self.btn_stop.setEnabled(busy and isinstance(
            self.worker, (OptimizeWorker, HPOWorker, AgentsWorker, CompareWorker, PilotWorker)))
        self.hpo_cb.setEnabled(not busy)
        self.algo_cb.setEnabled(not busy and self.hpo_cb.currentText() != FULL_AGENTIC)
        if busy:
            self.agents.set_pending(False)
            self.pilot.set_pending(False)
        else:
            if self.pending_cfg is not None:
                self.agents.set_pending(True)
            if self.pending_pilot is not None:
                self.pilot.set_pending(True)

    def _set_info(self) -> None:
        """Texte de Q1 : fiche de l'instance affichée + avertissement si elle diffère du choix."""
        warn = ""
        idx = self.instance_cb.currentIndex()
        shown = self.inst.name if self.inst else "aucune"
        if self.loading_index is not None:
            warn = (f"<b style='color:#b45309'>Chargement en cours : "
                    f"{self.instance_cb.itemText(self.loading_index)} — instance affichée : "
                    f"{shown}.</b><br>")
        elif self.inst is not None and idx != self.loaded_index:
            what = ("cliquez sur « Générer »" if idx >= len(INSTANCES)
                    else "chargement dès la fin du calcul en cours")
            warn = (f"<b style='color:#b45309'>Instance choisie : {self.instance_cb.itemText(idx)}"
                    f" ({what}) — instance affichée : {shown}. « Lancer » est bloqué.</b><br>")
        self.inst_info.setText(warn + self.info_base)

    def _on_instance_selected(self, idx: int) -> None:
        if self.worker is None and idx < len(INSTANCES) and idx != self.loaded_index:
            self.load_instance()                     # instantané si la matrice est en cache
            return
        if self.worker is not None and idx != self.loaded_index:
            self.status.setText(f"{self.instance_cb.itemText(idx)} sera chargée dès la fin du "
                                "calcul en cours.")
        elif idx >= len(INSTANCES) and idx != self.loaded_index:
            self.status.setText("Réglez N clients et la graine, puis cliquez sur « Générer ».")
        self._set_info()
        self._busy(self.worker is not None)

    def _sync_selection(self) -> None:
        """Après une tâche : charge l'instance choisie pendant qu'une autre tournait."""
        idx = self.instance_cb.currentIndex()
        if self.worker is None and idx < len(INSTANCES) and idx != self.loaded_index:
            self.load_instance()
        else:
            self._set_info()

    def load_instance(self) -> None:
        idx = self.instance_cb.currentIndex()
        if idx >= len(INSTANCES):
            self.generate_instance()
            return
        _, filename, ok, note = INSTANCES[idx]
        if not ok:
            QMessageBox.information(self, "Instance", "Cette instance sera disponible plus tard.")
            return
        self.status.setText(f"Chargement de {self.instance_cb.itemText(idx)} : recalage OSRM et "
                            "matrices (cache disque si disponible, sinon plusieurs minutes "
                            "pour les grandes instances)…")
        self._start_instance_worker(InstanceWorker(filename, note), idx)

    def generate_instance(self) -> None:
        self.instance_cb.blockSignals(True)
        self.instance_cb.setCurrentIndex(len(INSTANCES))
        self.instance_cb.blockSignals(False)
        n, seed = self.gen_n.value(), self.gen_seed.value()
        self.status.setText(f"Génération de {n} clients (graine {seed}), recalage OSRM…")
        self._start_instance_worker(InstanceWorker(generate=(n, seed)), len(INSTANCES))

    def _start_instance_worker(self, worker: InstanceWorker, idx: int) -> None:
        self.loading_index = idx
        self.worker = worker
        self.worker.progress.connect(self._on_load_progress)
        self.worker.done.connect(self._on_loaded)
        self.worker.failed.connect(self._on_error)
        self._busy(True)
        self._set_info()
        self.worker.start()

    def _on_load_progress(self, k: int, total: int, msg: str) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(k)
        self.status.setText(msg)

    def _on_loaded(self, inst: CVRPInstance, snapped: bool) -> None:
        self.inst, self.sol = inst, None
        self.worker = None
        self.loaded_index, self.loading_index = self.loading_index, None
        self._busy(False)
        self.fleet.setRowCount(len(inst.capacities))
        for k, c in enumerate(inst.capacities):
            it = QTableWidgetItem(f"V{k + 1}")
            it.setFlags(Qt.ItemIsEnabled)
            it.setForeground(Qt.white)
            it.setBackground(QColor(VEHICLE_COLORS[k % len(VEHICLE_COLORS)]))
            self.fleet.setItem(k, 0, it)
            self.fleet.setItem(k, 1, QTableWidgetItem(str(c)))
        warn = "" if snapped else "<br><b style='color:#b45309'>Recalage OSRM impossible : " \
                                  "points projetés non recalés.</b>"
        approx = "<b style='color:#b45309'>" if inst.approximate else "<b>"
        opt = f" — {inst.optimum_label} {inst.optimum:.0f} (distance euclidienne du " \
              f"benchmark, non comparable aux km routiers)" if inst.optimum else ""
        note = f"<br>Choix : {inst.note}" if inst.note else ""
        self.info_base = (
            f"<b>{inst.name}</b> : {inst.n_customers} clients, K = {inst.n_vehicles}, "
            f"Q = {inst.capacity}, demande totale = {inst.demands.sum():.0f} "
            f"(remplissage {100 * inst.demands.sum() / sum(inst.capacities):.0f} %){opt}.<br>"
            f"Source : {inst.source}.{note}<br>Matrices : {approx}{inst.matrix_source}</b>. "
            f"Dépôt : Gare Casa Oasis.{warn}")
        self.progress.setValue(self.progress.maximum())
        self.status.setText("Instance prête. Réglez les paramètres puis lancez l'optimisation.")
        self.cart.plot(inst)
        self.perf.reset()
        big = inst.n_customers > 200
        self.fixed_cb.setChecked(big)
        if big:
            self.status.setText("Instance prête (grande taille : « Budget fixe » activé pour Optuna / "
                                "KerasTuner / agents).")
        self._show_map(build_map(inst, filename="map_instance.html"))
        self.route_info.setText("")
        self._sync_selection()

    def _show_map(self, path) -> None:

        self.web.load(QUrl(self.server.url(path.name) + f"?v={time.time():.0f}"))

    def _read_capacities(self) -> list[int] | None:
        caps = []
        for k in range(self.fleet.rowCount()):
            txt = self.fleet.item(k, 1).text().strip()
            if not txt.isdigit() or int(txt) < 1:
                QMessageBox.warning(self, "Flotte", f"Capacité invalide pour V{k + 1} : « {txt} ». "
                                                    "Entrez un entier ≥ 1.")
                return None
            caps.append(int(txt))
        return caps

    # ---------------------------------------------------------------- optimisation
    def start(self) -> None:
        if self.inst is None or self.instance_cb.currentIndex() != self.loaded_index:
            QMessageBox.warning(self, "Instance", "L'instance affichée ne correspond pas à "
                                                  "l'instance choisie : chargez-la d'abord.")
            return
        caps = self._read_capacities()
        if caps is None:
            return
        self.inst.capacities = caps
        if self.hpo_cb.currentText() == FULL_AGENTIC:
            self._start_pilot()
            return
        algo = self._algo()
        try:
            if algo == "AG":
                params = GAParams(**self.ga_form.values())
            else:
                params = ACOParams(**self.aco_form.values())
            params.validate()
        except ValueError as e:
            QMessageBox.warning(self, "Paramètres invalides", str(e))
            return
        mode = self.hpo_cb.currentText()
        if mode in ("Optuna", "KerasTuner"):
            self._start_hpo(mode, algo, params)
        elif mode == "IA agentique":
            self._start_agents(algo, params)
        else:
            self._launch_run(algo, params)

    def _launch_run(self, algo: str, params) -> None:
        self.algo = algo
        self.hist = {"best": [], "mean": []}
        total = params.generations if algo == "AG" else params.iterations
        self.progress.setMaximum(total)
        self.progress.setValue(0)
        self.perf.reset(f"— {algo}")
        self.result.setText("")
        self.status.setText(f"{algo} en cours…")
        # la carte de la solution précédente ne doit pas rester à côté du nouveau plan (Q2)
        self.sol = None
        self._show_map(MAPS_DIR / "map_instance.html")
        self.route_info.setText("Tracés OSRM : affichés à la fin du calcul.")
        self.worker = OptimizeWorker(self.inst, algo, params)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_error)
        self._busy(True)
        self.worker.start()

    def stop(self) -> None:
        if isinstance(self.worker, PilotWorker):
            w = self.worker
            w.stop()                                # les outils refusent, les runs en cours s'arrêtent
            self._orphans.append(w)
            w.finished.connect(lambda: w in self._orphans and self._orphans.remove(w))
            self.worker = None
            self.pilot.note("<b style='color:#b91c1c'>Session Full agentic arrêtée par l'utilisateur : "
                            "aucune configuration.</b>")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status.setText("Full agentic arrêté : aucune configuration proposée.")
            self._busy(False)
            self._sync_selection()
        elif isinstance(self.worker, AgentsWorker):
            # le SDK ne peut pas être interrompu : la session est abandonnée, l'interface reprend la main
            w = self.worker
            w.stop()
            self._orphans.append(w)
            w.finished.connect(lambda: w in self._orphans and self._orphans.remove(w))
            self.worker = None
            self.agents.text.setText("Consultation des agents abandonnée par l'utilisateur.")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.status.setText("IA agentique arrêtée : aucune configuration proposée.")
            self._busy(False)
            self._sync_selection()
        elif isinstance(self.worker, (OptimizeWorker, HPOWorker, CompareWorker)):
            self.worker.stop()
            self.status.setText("Arrêt demandé (fin du run ou du trial en cours)…")

    def _on_progress(self, it: int, data: dict) -> None:
        self.hist["best"].append(data["best"])
        self.hist["mean"].append(data["mean"])
        self.progress.setValue(it)
        unit = "génération" if self.algo == "AG" else "itération"
        self.status.setText(f"{self.algo} — {unit} {it}/{data['total']} — meilleur objectif "
                            f"{data['best']:.2f}")
        self.perf.convergence(self.hist["best"], self.hist["mean"], unit)
        if data.get("routes"):
            s = evaluate(self.inst, data["routes"])
            self.cart.plot(self.inst, s.routes, s.vehicle_of_route, f" — {self.algo} en cours")
            self.perf.loads(s.loads, self.inst.capacities, s.vehicle_of_route)

    def _on_done(self, sol: Solution, hist: dict) -> None:
        self.sol = sol
        self.worker = None
        unit = "génération" if sol.algorithm == "AG" else "itération"
        self.perf.convergence(hist["best"], hist["mean"], unit)
        self.cart.plot(self.inst, sol.routes, sol.vehicle_of_route, f" — {sol.algorithm}")
        self.perf.loads(sol.loads, self.inst.capacities, sol.vehicle_of_route)
        errors = validate(self.inst, sol)
        approx = " (APPROXIMATION)" if self.inst.approximate else " (OSRM)"
        lines = [f"<b>{sol.algorithm}</b> : distance {sol.distance_km:.2f} km{approx}, "
                 f"durée {sol.duration_s / 60:.1f} min, objectif {sol.objective:.2f}, "
                 f"{len(sol.routes)} tournées, calcul {sol.elapsed_s:.1f} s, "
                 f"{len(hist['best'])} {unit}s."]
        lines.append("Validation : <b style='color:#15803d'>solution réalisable</b>" if not errors
                     else "Validation : <b style='color:#b91c1c'>" + " ; ".join(errors) + "</b>")
        for k, (r, v, load) in enumerate(zip(sol.routes, sol.vehicle_of_route, sol.loads)):
            lines.append(f"V{v + 1} ({load:.0f}/{self.inst.capacities[v]}) : "
                         + " → ".join("D" if x == 0 else str(x) for x in r))
        self.result.setText("<br>".join(lines))
        done_n, planned = len(hist["best"]), hist.get("planned", len(hist["best"]))
        reason = hist.get("stop_reason")
        if reason:
            self.end_msg = f"{sol.algorithm} — {reason} ({done_n}/{planned} {unit}s)."
        else:
            self.end_msg = f"{sol.algorithm} — terminé ({done_n}/{planned} {unit}s)."
        self.progress.setMaximum(max(1, planned))
        self.progress.setValue(self.progress.maximum())      # 100 % même en arrêt anticipé
        self.status.setText(self.end_msg + " Récupération des tracés OSRM…")
        self.worker = RoutesWorker(self.inst, sol.routes)
        self.worker.done.connect(self._on_routes)
        self.worker.start()

    def _on_routes(self, geoms: list, failed: bool) -> None:
        self.worker = None
        self._busy(False)
        sol = self.sol
        path = build_map(self.inst, sol, geoms or None, approx_routes=failed,
                         filename="map_solution.html")
        self._show_map(path)
        if failed:
            self.route_info.setText("<b style='color:#b45309'>Tracés OSRM indisponibles : "
                                    "segments droits affichés (APPROXIMATION).</b>")
            self.status.setText(self.end_msg + " Tracés OSRM indisponibles.")
        else:
            parts = []
            for g, v in zip(geoms, sol.vehicle_of_route):
                c = VEHICLE_COLORS[v % len(VEHICLE_COLORS)]
                parts.append(f"<span style='color:{c}'>■</span> V{v + 1} : "
                             f"{g['distance_m'] / 1000:.2f} km, {g['duration_s'] / 60:.0f} min")
            self.route_info.setText(" &nbsp; ".join(parts))
            self.status.setText(self.end_msg + " Tracés OSRM réels affichés sur la carte.")
        self._sync_selection()
        self.solution_ready.emit(self.inst, sol, list(geoms or []), bool(failed))

    def _on_error(self, msg: str) -> None:
        self.worker = None
        self.loading_index = None
        self._busy(False)
        self._set_info()
        self.status.setText(msg)
        QMessageBox.critical(self, "Erreur", msg)

    def shutdown(self) -> None:
        if self.worker is not None and hasattr(self.worker, "stop"):
            self.worker.stop()
        if isinstance(self.worker, (AgentsWorker, PilotWorker)):
            self.worker = None
        if self.worker is not None:
            self.worker.wait(3000)
        self.server.close()

    # ================================================================ V2 : HPO
    FIXED_DEFAULTS = {"AG": (("generations", "générations", 100), ("population", "population", 40)),
                      "ACO": (("iterations", "itérations", 30), ("n_ants", "fourmis", 15))}

    def _algo(self) -> str:
        return "AG" if self.algo_cb.currentIndex() == 0 else "ACO"

    def _set_full_agentic(self, on: bool) -> None:
        """Full agentic : algorithme « Auto (agent) », paramètres en lecture seule (remplis par l'agent)."""
        auto = self.algo_cb.count() > 2
        if on and not auto:
            self._algo_before_auto = self.algo_cb.currentIndex()
            self.algo_cb.blockSignals(True)
            self.algo_cb.addItem(AUTO_ALGO)
            self.algo_cb.setCurrentIndex(2)
            self.algo_cb.blockSignals(False)
        elif not on and auto:
            self.algo_cb.blockSignals(True)
            self.algo_cb.removeItem(2)
            self.algo_cb.setCurrentIndex(getattr(self, "_algo_before_auto", 0))
            self.algo_cb.blockSignals(False)
            self.stack.setCurrentIndex(self.algo_cb.currentIndex())
        self.algo_cb.setEnabled(not on and self.worker is None)
        for f in (self.ga_form, self.aco_form):
            f.setEnabled(not on)

    def _on_mode(self, *_):
        full = self.hpo_cb.currentText() == FULL_AGENTIC
        self._set_full_agentic(full)
        self.pilot.setVisible(full)
        mode, algo = self.hpo_cb.currentText(), self._algo()
        search = mode in ("Optuna", "KerasTuner")
        self.hpo_opts.setVisible(mode not in ("Manuel", FULL_AGENTIC))
        self.trials_lab.setVisible(search)
        self.n_trials.setVisible(search)
        self.n_trials.setMaximum(100 if mode == "KerasTuner" else 200)
        self.hpo_panel.setVisible(search)
        (k1, l1, d1), (k2, l2, d2) = self.FIXED_DEFAULTS[algo]
        if getattr(self, "_fixed_algo", None) != algo:
            self._fixed_algo = algo
            self.fixed_iter.setValue(d1)
            self.fixed_pop.setValue(d2)
        self.fixed_iter_lab.setText(l1)
        self.fixed_pop_lab.setText(l2)

    def _fixed(self, algo: str) -> dict | None:
        if not self.fixed_cb.isChecked():
            return None
        (k1, _, _), (k2, _, _) = self.FIXED_DEFAULTS[algo]
        return {k1: self.fixed_iter.value(), k2: self.fixed_pop.value()}

    def _save_experiment(self, prefix: str, payload: dict) -> str:
        out = DATA_DIR / "experiments"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.json"
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        except OSError as e:
            return f"(enregistrement impossible : {e})"
        return str(path.relative_to(DATA_DIR.parent))

    def _v2_error(self, msg: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._on_error(msg)

    def _start_hpo(self, mode: str, algo: str, params) -> None:
        fixed = self._fixed(algo)
        space = {k: v for k, v in SPACES[algo].items() if k not in (fixed or {})}
        n = self.n_trials.value()
        self.hpo_panel.reset(mode)
        self.progress.setRange(0, n)
        self.progress.setValue(0)
        self.status.setText(f"{mode} — {algo} : {n} trials (2 graines par trial)"
                            + (f", budget fixe {fixed}" if fixed else "") + "…")
        self.worker = HPOWorker(self.inst, mode, algo, vars(params).copy(), n, fixed, space, params.seed)
        self.worker.trial.connect(self._on_hpo_trial)
        self.worker.done.connect(self._on_hpo_done)
        self.worker.failed.connect(self._v2_error)
        self._busy(True)
        self.worker.start()

    def _on_hpo_trial(self, rec, count: int) -> None:
        self.hpo_panel.add_trial(rec)
        self.progress.setValue(count)
        self.status.setText(f"{self.hpo_cb.currentText()} — trial {count}/{self.progress.maximum()} : "
                            f"objectif {rec.objective:.2f} (meilleur {self.hpo_panel._best_obj:.2f})")

    def _on_hpo_done(self, cfg) -> None:
        self.worker = None
        res = cfg.report
        self.hpo_panel.show_result(cfg)
        (self.ga_form if cfg.algorithm == "AG" else self.aco_form).set_values(cfg.as_dict())
        saved = self._save_experiment(f"hpo_{cfg.mode.lower()}_{cfg.algorithm.lower()}", {
            "date": datetime.now().isoformat(timespec="seconds"), "instance": self.inst.name,
            "mode": cfg.mode, "algorithme": cfg.algorithm, "methode": res.method, "graines": res.seeds,
            "arrete": res.stopped, "meilleure_config": cfg.as_dict(), "importance": res.importance,
            "info": res.info, "trials": [r.to_dict() for r in res.records]})
        if res.stopped:
            self.progress.setValue(self.progress.maximum())
            self._busy(False)
            self.status.setText(f"{cfg.mode} arrêté après {len(res.records)} trial(s). Meilleure configuration "
                                f"copiée dans le formulaire (enregistré : {saved}).")
            self._sync_selection()
            return
        self.status.setText(f"{cfg.mode} terminé (enregistré : {saved}). Run avec la meilleure configuration…")
        self._launch_run(cfg.algorithm, cfg.params)

    # ---------------------------------------------------------------- IA agentique
    def _start_agents(self, algo: str, params) -> None:
        self.pending_cfg = None
        self.agents.running()
        self.progress.setRange(0, 0)            # indéterminé : durée des agents inconnue
        self.status.setText("IA agentique — consultation des agents (jusqu'à ~2 min)…")
        self.worker = AgentsWorker(self.inst, algo, vars(params).copy(), self._fixed(algo), params.seed)
        self.worker.done.connect(self._on_agents_done)
        self.worker.failed.connect(self._v2_error)
        self._busy(True)
        self.worker.start()

    def _on_agents_done(self, cfg) -> None:
        self.worker = None
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.pending_cfg = cfg
        self.agents.show_session(cfg)
        saved = self._save_experiment(f"agents_{cfg.algorithm.lower()}", {
            "date": datetime.now().isoformat(timespec="seconds"), "instance": self.inst.name,
            "config_proposee": cfg.as_dict(), "session": cfg.report.to_dict()})
        self._busy(False)
        self.status.setText(f"IA agentique : proposition prête ({cfg.details['decided_by']}), enregistrée "
                            f"({saved}). Validation humaine : Accepter / Modifier / Refuser.")
        self._sync_selection()

    def _apply_pending(self):
        cfg = self.pending_cfg
        self.pending_cfg = None
        self.agents.set_pending(False)
        self.algo_cb.setCurrentIndex(0 if cfg.algorithm == "AG" else 1)
        (self.ga_form if cfg.algorithm == "AG" else self.aco_form).set_values(cfg.as_dict())
        return cfg

    def _agents_accept(self) -> None:
        if self.pending_cfg is None or self.worker is not None:
            return
        if self.inst is None or self.instance_cb.currentIndex() != self.loaded_index:
            QMessageBox.warning(self, "Instance", "L'instance affichée ne correspond pas à l'instance choisie.")
            return
        caps = self._read_capacities()
        if caps is None:
            return
        self.inst.capacities = caps
        cfg = self._apply_pending()
        self.agents.text.setText(self.agents.text.text() + "<br><b style='color:#15803d'>Acceptée par "
                                                            "l'utilisateur.</b>")
        self._launch_run(cfg.algorithm, cfg.params)

    def _agents_modify(self) -> None:
        if self.pending_cfg is None:
            return
        self._apply_pending()
        self.hpo_cb.setCurrentText("Manuel")
        self.agents.text.setText(self.agents.text.text() + "<br><b>Copiée dans le formulaire (mode Manuel) : "
                                                            "modifiez puis « Lancer l'optimisation ».</b>")
        self.status.setText("Configuration des agents copiée dans le formulaire : modifiez-la puis lancez.")

    def _agents_refuse(self) -> None:
        self.pending_cfg = None
        self.agents.set_pending(False)
        self.agents.text.setText(self.agents.text.text() + "<br><b style='color:#b91c1c'>Refusée par "
                                                            "l'utilisateur : aucun run lancé.</b>")
        self.status.setText("Proposition des agents refusée. Formulaire inchangé.")

    # ---------------------------------------------------------------- Full agentic (agent pilote)
    def _start_pilot(self) -> None:
        self.pending_pilot = None
        self.pilot.running()
        self.progress.setRange(0, 0)
        self.status.setText("Full agentic — l'agent pilote analyse l'instance et lance ses essais "
                            "(8 appels d'outils et 3 min maximum)…")
        self.worker = PilotWorker(self.inst)
        self.worker.step.connect(self.pilot.add_step)
        self.worker.done.connect(self._on_pilot_done)
        self.worker.failed.connect(self._v2_error)
        self._busy(True)
        self.worker.start()

    def _on_pilot_done(self, session) -> None:
        self.worker = None
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.pending_pilot = session
        # champs (lecture seule) remplis par l'agent
        self.stack.setCurrentIndex(0 if session.algorithm == "AG" else 1)
        (self.ga_form if session.algorithm == "AG" else self.aco_form).set_values(session.params)
        self.pilot_saved = self._save_experiment("full_agentic", {
            "date": datetime.now().isoformat(timespec="seconds"), "instance": self.inst.name,
            "session": session.to_dict()})
        self._busy(False)
        self.pilot.show_session(session)
        self.status.setText(f"Full agentic : {session.algorithm} proposé ({session.decided_by}, "
                            f"{session.tool_calls} appels d'outils, {session.elapsed_s:.0f} s), enregistré "
                            f"({self.pilot_saved}). Validation humaine : Accepter / Modifier / Refuser.")
        self._sync_selection()

    def _pilot_accept(self) -> None:
        s = self.pending_pilot
        if s is None or self.worker is not None:
            return
        if self.inst is None or self.instance_cb.currentIndex() != self.loaded_index:
            QMessageBox.warning(self, "Instance", "L'instance affichée ne correspond pas à l'instance choisie.")
            return
        caps = self._read_capacities()
        if caps is None:
            return
        self.inst.capacities = caps
        self.pending_pilot = None
        self.pilot.set_pending(False)
        form = self.ga_form if s.algorithm == "AG" else self.aco_form
        params = s.as_params(int(form.values().get("seed", 42)))
        self.pilot.note("<b style='color:#15803d'>Acceptée par l'utilisateur : run final à budget complet.</b>")
        self._launch_run(s.algorithm, params)

    def _pilot_modify(self) -> None:
        s = self.pending_pilot
        if s is None:
            return
        self.pending_pilot = None
        self.pilot.set_pending(False)
        self._algo_before_auto = 0 if s.algorithm == "AG" else 1
        self.hpo_cb.setCurrentText("Manuel")              # quitte Full agentic : formulaire modifiable
        (self.ga_form if s.algorithm == "AG" else self.aco_form).set_values(s.params)
        self.status.setText("Configuration de l'agent pilote copiée dans le formulaire (mode Manuel) : "
                            "modifiez-la puis « Lancer l'optimisation ».")

    def _pilot_refuse(self) -> None:
        self.pending_pilot = None
        self.pilot.set_pending(False)
        self.pilot.note("<b style='color:#b91c1c'>Refusée par l'utilisateur : aucun run lancé.</b>")
        self.status.setText("Proposition de l'agent pilote refusée.")

    # ---------------------------------------------------------------- comparaison AG / ACO
    def compare(self) -> None:
        try:
            ga, aco = GAParams(**self.ga_form.values()), ACOParams(**self.aco_form.values())
            ga.validate()
            aco.validate()
        except ValueError as e:
            QMessageBox.warning(self, "Paramètres invalides", str(e))
            return
        insts = [(INSTANCES[i][0].split(" ")[0], INSTANCES[i][1], INSTANCES[i][3]) for i in (0, 1)]
        self.compare_dlg = CompareDialog(self.window())
        self.compare_dlg.info.setText("Comparaison en cours : AG puis ACO, graines 1, 2, 3, configuration "
                                      "actuelle du formulaire, capacités du benchmark…")
        self.compare_dlg.show()
        self.progress.setRange(0, 12)
        self.progress.setValue(0)
        self.worker = CompareWorker(insts, ga, aco)
        self.worker.progress.connect(self._on_load_progress)
        self.worker.row.connect(self.compare_dlg.add_row)
        self.worker.done.connect(self._on_compare_done)
        self.worker.failed.connect(self._on_compare_failed)
        self._busy(True)
        self.worker.start()

    def _on_compare_done(self, rows: list, path: str) -> None:
        self.worker = None
        self._busy(False)
        msg = f"Comparaison AG / ACO terminée. Enregistrée : {path} (+ .csv)."
        if self.compare_dlg is not None:
            self.compare_dlg.info.setText(msg + " Distances en km routiers "
                                          + ("(APPROXIMATION)" if any("approx" in str(r['matrice']).lower()
                                                                     for r in rows) else "OSRM") + ".")
        self.status.setText(msg)
        self._sync_selection()

    def _on_compare_failed(self, msg: str) -> None:
        self.worker = None
        self._busy(False)
        if self.compare_dlg is not None:
            self.compare_dlg.info.setText(msg)
        self.status.setText(msg)
        self._sync_selection()
