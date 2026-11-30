"""Onglet 2 — Jumeau numérique (V3).

Rejoue la solution de la dernière optimisation de l'onglet 1 (instance, tournées, géométries
OSRM) avec le moteur `digital_twin` : animation en temps accéléré, KPI temps réel,
perturbations SIMULÉES (congestion, client urgent) et ré-optimisation AG / ACO (QThread).
La carte Folium est chargée une fois ; les positions sont mises à jour par runJavaScript.
"""
from __future__ import annotations

import copy
import json
import time

from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QColor
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QGridLayout,
                             QGroupBox, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem,
                             QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider,
                             QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from config.settings import VEHICLE_COLORS
from digital_twin import Congestion, DigitalTwin, UrgentCustomer
from digital_twin.kpi_engine import fmt_hms
from digital_twin.simulation_engine import EN_ROUTE, RETURNING, LegPath
from gui.workers import LegsWorker, ReoptWorker
from visualization.twin_map import DONE_COLOR, build_twin_map

SPEEDS = [1, 2, 5, 10, 30, 60, 120, 300, 600, 1200]
TICK_MS = 150
PATHS_EVERY_S = 1.0
VEH_COLS = ["Véhicule", "État", "Charge à bord", "Rempl. départ", "Livrés", "Arrêts rest.",
            "Distance", "CO2"]


def _color(v: int) -> str:
    return VEHICLE_COLORS[v % len(VEHICLE_COLORS)]


def _delta_s(s: float) -> str:
    sign = "+" if s >= 0 else "−"
    s = abs(s)
    return f"{sign}{int(s // 60)} min {int(round(s % 60)):02d} s"


def fmt_impact(imp: dict) -> str:
    rows = [f"Fin prévue : {fmt_hms(imp['fin_prevue_avant_s'])} → <b>{fmt_hms(imp['fin_prevue_apres_s'])}</b>"
            f" ({_delta_s(imp['delta_fin_s'])})",
            f"Distance totale prévue : {imp['km_total_avant']:.2f} → <b>{imp['km_total_apres']:.2f} km</b>"
            f" ({imp['delta_km']:+.2f} km)",
            f"Clients non affectés : {imp['non_affectes_avant']} → <b>{imp['non_affectes_apres']}</b>"]
    if "arcs_touches" in imp:
        rows.append(f"Tronçons concernés : {imp['arcs_touches']}")
    if "vehicule" in imp:
        v = imp["vehicule"]
        rows.append(f"Affectation : {'véhicule ' + str(v) if v else 'aucun véhicule'} — {imp['action']}")
    if "eta_client_avant_s" in imp:
        a, b = imp.get("eta_client_avant_s"), imp.get("eta_client_apres_s")
        txt = lambda x: fmt_hms(x) if x is not None else "—"  # noqa: E731
        rows.append(f"Arrivée prévue chez le client : {txt(a)} → <b>{txt(b)}</b>"
                    + (f" ({_delta_s(b - a)})" if a is not None and b is not None else ""))
    return "<br>".join(rows)


class DigitalTwinTab(QWidget):
    def __init__(self, server):
        super().__init__()
        self.server = server
        self.src = None                 # (inst, solution, géométries, approx)
        self.twin: DigitalTwin | None = None
        self.map_ready = False
        self.worker = None              # ReoptWorker en cours
        self.legs_workers: list = []
        self.last_paths = 0.0
        self.last_tick = time.perf_counter()
        self.last_events = None
        self.last_remaining: list[int] | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._on_tick)

        self.stack = QStackedWidget()
        self.placeholder = QLabel(
            "<h2>Jumeau numérique</h2><p><b>Aucune optimisation n'a encore été réalisée.</b></p>"
            "<p>Dans l'onglet « Poste de commande d'optimisation », chargez une instance puis lancez "
            "un run AG ou ACO.<br>La solution obtenue (tournées et tracés OSRM) sera rejouée ici.</p>")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setObjectName("placeholder")
        self.stack.addWidget(self.placeholder)
        self.stack.addWidget(self._main())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.stack)

    # ================================================================ construction
    @staticmethod
    def _box(title: str, w: QWidget | None = None) -> tuple[QGroupBox, QVBoxLayout]:
        g = QGroupBox(title)
        v = QVBoxLayout(g)
        v.setContentsMargins(6, 14, 6, 6)
        if w is not None:
            v.addWidget(w)
        return g, v

    def _main(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 0, 0, 0)
        self.src_info = QLabel("—")
        self.src_info.setObjectName("info")
        self.src_info.setWordWrap(True)
        root.addWidget(self.src_info)
        root.addWidget(self._controls())

        split = QSplitter(Qt.Horizontal)
        left = QSplitter(Qt.Vertical)
        self.web = QWebEngineView()
        self.web.loadFinished.connect(self._on_map_loaded)
        g, _ = self._box("Carte — flotte en circulation (tracés OSRM)", self.web)
        left.addWidget(g)
        self.journal = QListWidget()
        self.journal.setSelectionMode(QAbstractItemView.NoSelection)
        g, _ = self._box("Journal des événements", self.journal)
        left.addWidget(g)
        left.setSizes([620, 150])
        split.addWidget(left)

        panel = QWidget()
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(0, 0, 4, 0)
        pv.addWidget(self._kpi_box())
        pv.addWidget(self._vehicles_box())
        pv.addWidget(self._disruptions_box())
        pv.addWidget(self._reopt_box())
        pv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        split.addWidget(scroll)
        split.setSizes([820, 560])
        root.addWidget(split, 1)
        return w

    def _controls(self) -> QWidget:
        g = QGroupBox("Simulation (temps accéléré)")
        h = QHBoxLayout(g)
        h.setContentsMargins(6, 14, 6, 6)
        self.btn_start = QPushButton("▶ Démarrer")
        self.btn_start.setObjectName("primary")
        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_reset = QPushButton("⟲ Réinitialiser")
        self.btn_start.clicked.connect(self.start)
        self.btn_pause.clicked.connect(self.pause)
        self.btn_reset.clicked.connect(self.reset)
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(0, len(SPEEDS) - 1)
        self.speed.setValue(SPEEDS.index(60))
        self.speed.setFixedWidth(170)
        self.speed.valueChanged.connect(self._on_speed)
        self.speed_lab = QLabel()
        self.speed_lab.setMinimumWidth(150)
        self.status = QLabel("")
        self.status.setStyleSheet("color:#374151")
        for b in (self.btn_start, self.btn_pause):
            h.addWidget(b)
        h.addWidget(self.btn_reset)
        h.addSpacing(12)
        h.addWidget(QLabel("Vitesse"))
        h.addWidget(self.speed)
        h.addWidget(self.speed_lab)
        h.addWidget(self.status, 1)
        self._on_speed(self.speed.value())
        return g

    def _kpi_box(self) -> QGroupBox:
        g, v = self._box("Tableau de bord — KPI en temps réel (état de la simulation)")
        self.prog = QProgressBar()
        self.prog.setRange(0, 1000)
        self.prog.setFormat("Livré : 0 %")
        v.addWidget(self.prog)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.kpi: dict[str, QLabel] = {}
        tiles = [("done", "Livraisons faites / restantes"), ("elapsed", "Temps écoulé (simulé)"),
                 ("dist", "Distance cumulée"), ("fill", "Remplissage flotte (plan)"),
                 ("onboard", "Charge à bord / capacité"), ("co2", "CO2 estimé"),
                 ("end", "Fin prévue"), ("active", "Véhicules en circulation")]
        for k, (key, title) in enumerate(tiles):
            t = QLabel(title)
            t.setStyleSheet("color:#6b7280; font-size:8pt")
            val = QLabel("—")
            val.setStyleSheet("font-size:11pt; font-weight:600")
            self.kpi[key] = val
            r, c = divmod(k, 2)
            grid.addWidget(t, 2 * r, c)
            grid.addWidget(val, 2 * r + 1, c)
        v.addLayout(grid)
        self.co2_note = QLabel("CO2 = distance × 10 L/100 km × 2,68 kg CO2/L. La consommation de "
                               "<b>10 L/100 km est une hypothèse</b> (utilitaire léger diesel, charge "
                               "non prise en compte) ; facteur d'émission : GIEC 2006 (gazole).")
        self.co2_note.setWordWrap(True)
        self.co2_note.setStyleSheet("color:#6b7280; font-size:8pt")
        v.addWidget(self.co2_note)
        return g

    def _vehicles_box(self) -> QGroupBox:
        self.vtable = QTableWidget(0, len(VEH_COLS))
        self.vtable.setHorizontalHeaderLabels(VEH_COLS)
        self.vtable.verticalHeader().setVisible(False)
        self.vtable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.vtable.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.vtable.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        g, _ = self._box("État de chaque véhicule", self.vtable)
        return g

    def _disruptions_box(self) -> QGroupBox:
        g, v = self._box("Perturbations SIMULÉES")
        g.setStyleSheet("QGroupBox { border: 1px solid #b91c1c; } QGroupBox::title { color: #b91c1c; }")
        ban = QLabel("⚠ Perturbations <b>SIMULÉES</b> : aucune donnée de trafic réelle n'est utilisée.")
        ban.setWordWrap(True)
        ban.setStyleSheet("background:#fef2f2; border:1px solid #fecaca; color:#991b1b; padding:4px")
        v.addWidget(ban)

        # --- congestion
        cg = QGroupBox("Congestion (multiplicateur de durée autour d'un client)")
        cl = QGridLayout(cg)
        cl.setContentsMargins(6, 14, 6, 6)
        self.mult = QDoubleSpinBox()
        self.mult.setRange(1.0, 10.0)
        self.mult.setSingleStep(0.5)
        self.mult.setValue(2.0)
        self.mult.setPrefix("× ")
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.1, 10.0)
        self.radius.setSingleStep(0.1)
        self.radius.setValue(0.8)
        self.radius.setSuffix(" km")
        self.cong_dur = QSpinBox()
        self.cong_dur.setRange(0, 600)
        self.cong_dur.setSingleStep(15)
        self.cong_dur.setSuffix(" min")
        self.cong_dur.setSpecialValueText("jusqu'à la fin")
        self.cong_cust = QComboBox()
        self.btn_cong = QPushButton("Injecter la congestion (simulée)")
        self.btn_cong.clicked.connect(self.inject_congestion)
        cl.addWidget(QLabel("Multiplicateur"), 0, 0)
        cl.addWidget(self.mult, 0, 1)
        cl.addWidget(QLabel("Rayon"), 0, 2)
        cl.addWidget(self.radius, 0, 3)
        cl.addWidget(QLabel("Autour du client"), 1, 0)
        cl.addWidget(self.cong_cust, 1, 1, 1, 3)
        cl.addWidget(QLabel("Durée"), 2, 0)
        cl.addWidget(self.cong_dur, 2, 1)
        cl.addWidget(self.btn_cong, 2, 2, 1, 2)
        v.addWidget(cg)

        # --- client urgent
        ug = QGroupBox("Client urgent")
        ul = QHBoxLayout(ug)
        ul.setContentsMargins(6, 14, 6, 6)
        self.urg_cust = QComboBox()
        self.urg_cust.setMinimumWidth(170)
        self.btn_urg = QPushButton("Déclarer urgent (simulé)")
        self.btn_urg.clicked.connect(self.inject_urgent)
        ul.addWidget(QLabel("Client restant"))
        ul.addWidget(self.urg_cust, 1)
        ul.addWidget(self.btn_urg)
        v.addWidget(ug)

        self.impact = QLabel("Impact : aucune perturbation injectée.")
        self.impact.setObjectName("info")
        self.impact.setWordWrap(True)
        self.impact.setTextFormat(Qt.RichText)
        v.addWidget(self.impact)
        return g

    def _reopt_box(self) -> QGroupBox:
        g, v = self._box("Ré-optimisation des clients restants")
        h = QHBoxLayout()
        self.reopt_algo = QComboBox()
        self.reopt_algo.addItems(["AG", "ACO"])
        self.btn_reopt = QPushButton("Ré-optimiser (AG / ACO)")
        self.btn_reopt.setObjectName("primary")
        self.btn_reopt.clicked.connect(self.reoptimize)
        h.addWidget(QLabel("Algorithme"))
        h.addWidget(self.reopt_algo)
        h.addWidget(self.btn_reopt, 1)
        v.addLayout(h)
        self.reopt_prog = QProgressBar()
        self.reopt_prog.setRange(0, 1)
        self.reopt_prog.setValue(0)
        v.addWidget(self.reopt_prog)
        self.report = QLabel("La simulation est mise en pause pendant le calcul ; le nouveau plan n'est "
                             "appliqué que s'il réduit la distance restante prévue ou le nombre de "
                             "clients non affectés.")
        self.report.setObjectName("info")
        self.report.setWordWrap(True)
        self.report.setTextFormat(Qt.RichText)
        v.addWidget(self.report)
        return g

    # ================================================================ solution
    def set_solution(self, inst, sol, geoms: list, approx: bool) -> None:
        """Reçoit la dernière optimisation de l'onglet 1 (copie : l'onglet 1 peut changer ensuite)."""
        inst = copy.copy(inst)
        inst.capacities = list(inst.capacities)
        sol = copy.deepcopy(sol)
        self.src = (inst, sol, [dict(g) for g in geoms] if geoms else [], approx)
        stamp = time.strftime("%H:%M:%S")
        geo_txt = ("<b style='color:#b45309'>tracés OSRM indisponibles : segments droits "
                   "(APPROXIMATION)</b>" if approx or not geoms else "tracés OSRM réels (cache)")
        self.src_info.setText(
            f"Solution de l'onglet 1 reçue à {stamp} : <b>{sol.algorithm}</b> sur <b>{inst.name}</b> — "
            f"{len(sol.routes)} tournées, {sol.distance_km:.2f} km, {inst.n_customers} clients ; "
            f"{geo_txt}. Matrices : {inst.matrix_source}.")
        self.stack.setCurrentIndex(1)
        self.reset()

    def reset(self) -> None:
        if self.src is None:
            return
        if self.worker is not None:
            QMessageBox.information(self, "Jumeau numérique", "Ré-optimisation en cours : patientez.")
            return
        self.timer.stop()
        inst, sol, geoms, approx = self.src
        self.twin = DigitalTwin(inst, sol, geoms or None)
        self.twin.set_speed(SPEEDS[self.speed.value()])
        self.map_ready = False
        self.last_events = None
        self.last_remaining = None
        self.journal.clear()
        self.impact.setText("Impact : aucune perturbation injectée.")
        path = build_twin_map(inst, sol, geoms if (geoms and not approx) else None)
        self.web.load(QUrl(self.server.url(path.name) + f"?v={time.time():.3f}"))
        ok = all(self.twin.eng.geometry_ok)
        self.status.setText("Prêt." + ("" if ok else " ⚠ Certaines géométries manquent : segments droits "
                                                      "(APPROXIMATION) pour ces tournées."))
        self.refresh(paths=True)
        self._buttons()

    # ================================================================ contrôle
    def _buttons(self) -> None:
        has = self.twin is not None
        busy = self.worker is not None
        fin = has and self.twin.eng.finished
        running = has and self.twin.eng.running
        self.btn_start.setEnabled(has and not busy and not fin and not running)
        self.btn_pause.setEnabled(has and running)
        self.btn_reset.setEnabled(has and not busy)
        for b in (self.btn_cong, self.btn_urg):
            b.setEnabled(has and not busy and not fin)
        self.btn_reopt.setEnabled(has and not busy and not fin)

    def start(self) -> None:
        if self.twin is None:
            return
        self.twin.start()
        self.last_tick = time.perf_counter()
        self.timer.start()
        self.status.setText("Simulation en cours…")
        self._buttons()

    def pause(self) -> None:
        if self.twin is None:
            return
        self.twin.pause()
        self.timer.stop()
        self.status.setText(f"En pause à {fmt_hms(self.twin.eng.t)} (temps simulé).")
        self.refresh(paths=True)
        self._buttons()

    def _on_speed(self, idx: int) -> None:
        x = SPEEDS[idx]
        self.speed_lab.setText(f"×{x} (1 s = {x} s simulées)" if x < 60 else
                               f"×{x} (1 s = {x / 60:g} min simulée{'s' if x > 60 else ''})")
        if self.twin is not None:
            self.twin.set_speed(x)

    def _on_tick(self) -> None:
        now = time.perf_counter()
        dt, self.last_tick = now - self.last_tick, now
        if self.twin is None:
            return
        self.twin.tick(min(dt, 1.0))
        self.refresh(paths=now - self.last_paths >= PATHS_EVERY_S)
        if self.twin.eng.finished:
            self.timer.stop()
            self.status.setText(f"Simulation terminée : toutes les tournées sont rentrées au dépôt "
                                f"({fmt_hms(self.twin.eng.t)} simulées).")
            self.refresh(paths=True)
            self._buttons()

    # ================================================================ affichage
    def refresh(self, paths: bool = False) -> None:
        if self.twin is None:
            return
        s = self.twin.state(with_paths=paths)
        if paths:
            self.last_paths = time.perf_counter()
        self._update_kpi(s)
        self._update_vehicles(s)
        self._update_journal(s)
        self._update_lists(s)
        self._push_map(s, paths)

    def _update_kpi(self, s: dict) -> None:
        k = s["kpi"]
        self.prog.setValue(int(round(k["deliveries_pct"] * 10)))
        self.prog.setFormat(f"Livré : {k['deliveries_pct']:.1f} %")
        self.kpi["done"].setText(f"{k['deliveries_done']} / {k['deliveries_remaining']}"
                                 + (f"  ({k['unassigned']} non affecté(s))" if k["unassigned"] else ""))
        self.kpi["elapsed"].setText(k["elapsed_hms"])
        self.kpi["dist"].setText(f"{k['distance_km']:.2f} km")
        self.kpi["fill"].setText(f"{k['fleet_fill_pct']:.1f} %")
        self.kpi["onboard"].setText(f"{k['onboard_fill_pct']:.1f} %")
        self.kpi["co2"].setText(f"{k['co2_kg']:.1f} kg")
        self.kpi["end"].setText(f"{k['projected_end_hms']} — {k['projected_total_km']:.1f} km")
        self.kpi["active"].setText(f"{k['vehicles_active']} / {len(k['vehicles'])}"
                                   + (f"  · {k['active_congestions']} congestion(s) simulée(s)"
                                      if k["active_congestions"] else ""))

    def _update_vehicles(self, s: dict) -> None:
        rows = s["kpi"]["vehicles"]
        if self.vtable.rowCount() != len(rows):
            self.vtable.setRowCount(len(rows))
        for r, v in enumerate(rows):
            vals = [f"V{v['id'] + 1}", v["status_label"], f"{v['load']:.0f} / {v['capacity']:.0f}",
                    f"{v['initial_fill_pct']:.0f} %", str(v["delivered"]), str(v["remaining_stops"]),
                    f"{v['distance_km']:.2f} km", f"{v['co2_kg']:.2f} kg"]
            for c, txt in enumerate(vals):
                it = self.vtable.item(r, c)
                if it is None:
                    it = QTableWidgetItem()
                    it.setTextAlignment(Qt.AlignCenter if c != 1 else Qt.AlignLeft | Qt.AlignVCenter)
                    self.vtable.setItem(r, c, it)
                    if c == 0:
                        it.setBackground(QColor(_color(v["id"])))
                        it.setForeground(QColor("white"))
                if it.text() != txt:
                    it.setText(txt)
        h = self.vtable.horizontalHeader().height() + sum(self.vtable.rowHeight(r) for r in range(len(rows)))
        self.vtable.setFixedHeight(h + 4)

    def _update_journal(self, s: dict) -> None:
        evs = s["events"]
        key = (len(self.twin.eng.log.events), evs[-1]["t_s"] if evs else None)
        if key == self.last_events:
            return
        self.last_events = key
        self.journal.clear()
        for e in reversed(evs):
            it = QListWidgetItem(f"[{fmt_hms(e['t_s'])}] {e['label']}")
            if e["simulated"]:
                it.setForeground(QColor("#b91c1c"))
            self.journal.addItem(it)

    def _update_lists(self, s: dict) -> None:
        done = set(s["delivered"])
        remaining = [c for c in range(1, s["n_customers"] + 1) if c not in done]
        if remaining == self.last_remaining:
            return
        self.last_remaining = remaining
        dem = self.twin.eng.dem
        for cb in (self.urg_cust, self.cong_cust):
            cur = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            src = remaining if cb is self.urg_cust else range(1, s["n_customers"] + 1)
            for c in src:
                cb.addItem(f"Client {c} (demande {dem[c]:.0f})" + (" — livré" if c in done else ""), c)
            if cur is not None and cb.findData(cur) >= 0:
                cb.setCurrentIndex(cb.findData(cur))
            cb.blockSignals(False)

    def _push_map(self, s: dict, paths: bool) -> None:
        if not self.map_ready:
            return
        done, urgent = set(s["delivered"]), set(s["urgent"])
        owner = {}
        for v in s["vehicles"]:
            for c in ([v["committed"]] if v["committed"] else []) + v["plan"]:
                owner[c] = _color(v["id"])
        cust = {c: {"color": DONE_COLOR if c in done else owner.get(c, "#111827"),
                    "done": c in done, "urgent": c in urgent and c not in done}
                for c in range(1, s["n_customers"] + 1)}
        payload = {"vehicles": [{"id": v["id"], "lat": v["lat"], "lon": v["lon"],
                                 "label": v["status_label"]} for v in s["vehicles"]],
                   "customers": cust}
        if paths:
            payload["paths"] = {v["id"]: {"pts": [[round(a, 6), round(b, 6)] for a, b in v["remaining_path"]],
                                          "approx": v["approx_geometry"]} for v in s["vehicles"]}
        self.web.page().runJavaScript(f"window.twUpdate && twUpdate({json.dumps(payload)});")

    def _on_map_loaded(self, ok: bool) -> None:
        if not ok:
            self.status.setText("Carte non chargée (serveur local) : réessayez « Réinitialiser ».")
            return
        self.map_ready = True
        self.refresh(paths=True)

    # ================================================================ perturbations
    def inject_congestion(self) -> None:
        if self.twin is None:
            return
        r = self.radius.value()
        c = self.cong_cust.currentData()
        if c is None:
            return
        n = self.twin.eng.inst.nodes[c]
        lat, lon = n.lat, n.lon
        where = f"autour du client {c}"
        dur = self.cong_dur.value() * 60 or None
        label = (f"Congestion ×{self.mult.value():g}, {where}, rayon {r:g} km"
                 + (f", {self.cong_dur.value()} min" if dur else "") + " (SIMULÉE)")
        try:
            rec = self.twin.inject(Congestion(multiplier=self.mult.value(), zone=(lat, lon, r),
                                              duration_s=dur, label=label))
        except ValueError as e:
            QMessageBox.warning(self, "Congestion", str(e))
            return
        if self.map_ready:
            self.web.page().runJavaScript(f"twAddZone({lat}, {lon}, {r}, {json.dumps(label)});")
        self._show_impact(rec)

    def inject_urgent(self) -> None:
        if self.twin is None:
            return
        c = self.urg_cust.currentData()
        if c is None:
            return
        try:
            rec = self.twin.inject(UrgentCustomer(customer=int(c)))
        except ValueError as e:
            QMessageBox.warning(self, "Client urgent", str(e))
            return
        self._show_impact(rec)
        self._fetch_missing_legs()

    def _show_impact(self, rec: dict) -> None:
        self.impact.setText(f"<b>{rec['label']}</b> à t = {fmt_hms(rec['t_s'])}<br>"
                            f"<u>Impact avant → après</u> (projection à conditions constantes) :<br>"
                            + fmt_impact(rec["impact"]))
        self.refresh(paths=True)

    # ================================================================ ré-optimisation
    def reoptimize(self) -> None:
        if self.twin is None or self.worker is not None:
            return
        self.timer.stop()
        algo = self.reopt_algo.currentText()
        self.worker = ReoptWorker(self.twin, algo)
        self.worker.done.connect(self._on_reopt)
        self.worker.failed.connect(self._on_reopt_failed)
        self.reopt_prog.setRange(0, 0)
        self.report.setText(f"Ré-optimisation {algo} des clients restants en cours… (simulation en pause)")
        self.status.setText(f"Ré-optimisation {algo} en cours…")
        self.worker.start()
        self._buttons()

    def _end_reopt(self) -> None:
        self.worker = None
        self.reopt_prog.setRange(0, 1)
        self.reopt_prog.setValue(1)
        self._buttons()

    def _on_reopt(self, twin, rep: dict) -> None:
        self._end_reopt()
        if twin is not self.twin:
            return
        if "impact" not in rep:
            self.report.setText(rep["message"])
            self.status.setText(rep["message"])
            return
        color = "#15803d" if rep["applied"] else "#b45309"
        self.report.setText(
            f"<b>{rep['algorithm']}</b> — {rep['n_customers']} clients restants, calcul "
            f"{rep['elapsed_s']:.1f} s.<br><b style='color:{color}'>{rep['message']}</b><br>"
            f"<u>Plan actuel → plan proposé</u> :<br>" + fmt_impact(rep["impact"])
            + "<br><i>Contexte : perturbations SIMULÉES.</i>")
        self.status.setText(f"Ré-optimisation {rep['algorithm']} : {rep['message']} "
                            "Appuyez sur « Démarrer » pour reprendre.")
        self.refresh(paths=True)
        if rep["applied"]:
            self._fetch_missing_legs()

    def _on_reopt_failed(self, msg: str) -> None:
        self._end_reopt()
        self.report.setText(f"<b style='color:#b91c1c'>{msg}</b>")
        QMessageBox.critical(self, "Ré-optimisation", msg)

    # ================================================================ tracés OSRM des nouveaux tronçons
    def _fetch_missing_legs(self) -> None:
        """Après un changement de plan, récupère (OSRM, cache disque) les tronçons inédits pour
        que les véhicules suivent la route réelle et non un segment droit."""
        eng = self.twin.eng
        with self.twin.lock:
            pairs = []
            for v in eng.vehicles:
                node = v.to_node if v.status in (EN_ROUTE, RETURNING) and v.to_node is not None else v.at_node
                seq = v.plan + [0] if (v.plan or node != 0) else []
                for nxt in seq:
                    lp = eng.geo.legs.get((node, nxt))
                    if node != nxt and (lp is None or lp.approximate) and (node, nxt) not in pairs:
                        pairs.append((node, nxt))
                    node = nxt
        if not pairs or self.twin.eng.inst.approximate:
            return
        w = LegsWorker(self.twin, self.twin.eng.inst, pairs)
        w.done.connect(self._on_legs)
        w.finished.connect(lambda: w in self.legs_workers and self.legs_workers.remove(w))
        self.legs_workers.append(w)
        w.start()

    def _on_legs(self, twin, legs: dict, failed: int) -> None:
        if twin is not self.twin:
            return
        eng = twin.eng
        with twin.lock:
            for (i, j), pts in legs.items():
                n_i, n_j = eng.inst.nodes[i], eng.inst.nodes[j]
                eng.geo.legs[(i, j)] = LegPath([[n_i.lat, n_i.lon]] + pts + [[n_j.lat, n_j.lon]], False)
        if failed:
            self.status.setText(f"{failed} tronçon(s) OSRM indisponible(s) : segments droits "
                                "(APPROXIMATION, en pointillé).")
        self.refresh(paths=True)

    # ================================================================ fermeture
    def shutdown(self) -> None:
        self.timer.stop()
        for w in [self.worker, *self.legs_workers]:
            if w is not None:
                w.wait(5000)
