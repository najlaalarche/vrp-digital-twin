"""V2 — Panneaux HPO de Q1 : résultats Optuna / KerasTuner, pronostics des agents, comparaison AG / ACO."""
from __future__ import annotations

from html import escape

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                             QPushButton, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout)

from hpo.search_space import DESCRIPTIONS

FALLBACK = "décision de secours Python"
MAROC_KEYS = [("n_clients", "N clients"), ("n_vehicules", "K véhicules"), ("demande_totale", "demande totale"),
              ("taux_remplissage", "taux de remplissage"), ("demande_cv", "CV des demandes"),
              ("dist_depot_moyenne_km", "dist. moyenne au dépôt (km)"),
              ("dispersion_cv_dist_depot", "dispersion (CV dist. dépôt)"),
              ("indice_regroupement", "indice de regroupement"), ("asymetrie_moyenne", "asymétrie matrice")]


def _cfg_txt(cfg: dict | None) -> str:
    if not cfg:
        return "—"
    return ", ".join(f"{k}={v}" for k, v in cfg.items())


def _short(text: str, n: int = 230) -> str:
    text = " ".join(str(text or "").split())
    return escape(text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " […]")


def _item(v) -> QTableWidgetItem:
    it = QTableWidgetItem(f"{v:.2f}" if isinstance(v, float) else str(v))
    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    return it


class TextDialog(QDialog):
    """Fenêtre de texte complet (non modale)."""

    def __init__(self, title: str, html: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 640)
        v = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(html)
        v.addWidget(tb)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.close)
        v.addWidget(bb)


# ------------------------------------------------------------------ Optuna / KerasTuner
class HPOResultsPanel(QGroupBox):
    def __init__(self):
        super().__init__("Résultats HPO — trials, meilleure configuration, importance")
        v = QVBoxLayout(self)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Trial", "Objectif moyen", "Distance (km)", "Temps/run (s)",
                                              "Paramètres"])
        h = self.table.horizontalHeader()
        for c in range(4):
            h.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(140)
        self.table.setMaximumHeight(200)
        self.best = QLabel("—")
        self.best.setWordWrap(True)
        self.best.setObjectName("info")
        self.best.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.importance = QTableWidget(0, 2)
        self.importance.setHorizontalHeaderLabels(["Paramètre", "Importance (Optuna)"])
        self.importance.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.importance.verticalHeader().setVisible(False)
        self.importance.setMaximumHeight(150)
        v.addWidget(self.table)
        v.addWidget(self.best)
        v.addWidget(self.importance)

    def reset(self, mode: str) -> None:
        self.setTitle(f"Résultats HPO ({mode}) — trials, meilleure configuration"
                      + (", importance des paramètres" if mode == "Optuna" else ""))
        self.table.setRowCount(0)
        self.importance.setRowCount(0)
        self.importance.setVisible(mode == "Optuna")
        self.best.setText("Recherche en cours…")
        self._best_obj = float("inf")

    def add_trial(self, rec) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        params = ", ".join(f"{k}={v}" for k, v in rec.params.items())
        vals = [rec.number, rec.objective, rec.distance_km, rec.time_s, params]
        for c, val in enumerate(vals):
            self.table.setItem(r, c, _item(val))
        self.table.item(r, 4).setToolTip(params)
        self._best_obj = min(self._best_obj, rec.objective)
        self.table.scrollToBottom()

    def show_result(self, cfg) -> None:
        res = cfg.report
        stopped = " <b style='color:#b45309'>(recherche arrêtée : meilleure config parmi les trials terminés)</b>" \
            if res.stopped else ""
        fixed = res.info.get("fixed") or {}
        fx = f"<br>Paramètres fixés (budget) : {_cfg_txt(fixed)}" if fixed else ""
        self.best.setText(f"<b>Meilleure configuration</b>{stopped}<br>{escape(res.summary).replace(chr(10), '<br>')}"
                          f"{fx}<br>Configuration appliquée au formulaire : {escape(_cfg_txt(cfg.as_dict()))}")
        if res.best is not None:
            for row in range(self.table.rowCount()):
                if self.table.item(row, 0).text() == str(res.best.number):
                    for c in range(5):
                        f = self.table.item(row, c).font()
                        f.setBold(True)
                        self.table.item(row, c).setFont(f)
                    self.table.selectRow(row)
        self.importance.setRowCount(0)
        if res.method.startswith("Optuna"):
            if not res.importance:
                self.importance.setRowCount(1)
                self.importance.setItem(0, 0, _item("non calculable"))
                self.importance.setItem(0, 1, _item("trop peu de trials terminés"))
            for k, (p, v) in enumerate(sorted(res.importance.items(), key=lambda x: -x[1])):
                self.importance.insertRow(k)
                self.importance.setItem(k, 0, _item(f"{p} — {DESCRIPTIONS.get(p, p)}"))
                self.importance.setItem(k, 1, _item(f"{v:.3f}  " + "█" * max(1, round(20 * v))))


# ------------------------------------------------------------------ IA agentique
def session_html(cfg, full: bool) -> str:
    """Texte des agents et de l'orchestrateur (court pour le panneau, complet pour la fenêtre de détail)."""
    s = cfg.report
    cut = (lambda t: escape(" ".join(str(t or "").split()))) if full else _short
    out = []
    for name, a in s.agents.items():
        head = f"<b>{escape(name)}</b> <span style='color:#6b7280'>({escape(a.model)}, {a.elapsed_s} s)</span>"
        if not a.ok:
            out.append(f"{head} — <b style='color:#b91c1c'>ÉCHEC</b> : {escape(str(a.error))}")
        else:
            out.append(f"{head} — <b>{escape(_cfg_txt(a.config))}</b><br>{cut(a.justification)}")
        if name == "Agent Web":
            calls = a.extra.get("tool_calls") or []
            if full and calls:
                out.append("Recherches DuckDuckGo : " + " ; ".join(
                    f"« {escape(c.get('requete', ''))} » ({c.get('resultats', 0)} résultat(s)"
                    + (f", {escape(c['erreur'])}" if c.get("erreur") else "") + ")" for c in calls))
            srcs = [x for x in a.sources if x.cited or full]
            if srcs:
                lines = [f"[{x.id}] <a href='{escape(x.url)}'>{escape(x.title)}</a>"
                         + (" <b>(citée)</b>" if full and x.cited else "")
                         + (f"<br><span style='color:#6b7280'>{escape(x.snippet)}</span>" if full else "")
                         for x in srcs]
                out.append(("Sources (DuckDuckGo, vérifiées par Python)" if full else "Sources citées")
                           + " :<br>" + "<br>".join(lines))
            elif not a.ok:
                out.append("Aucune source exploitable.")
        if name == "Agent Maroc":
            f = a.extra.get("features") or s.features
            keys = MAROC_KEYS if not full else [(k, k) for k in f]
            out.append("Caractéristiques de l'instance (calculées en Python) : "
                       + ", ".join(f"{lab} = {f[k]}" for k, lab in keys if k in f))
            if full and a.extra.get("python_rules"):
                out.append(f"Règles Python de référence : {escape(_cfg_txt(a.extra['python_rules']))}")
        out.append("")
    # Orchestrateur / secours
    o = s.orchestrator
    if s.decided_by == FALLBACK:
        out.append("<b style='color:#b45309'>Décision de secours Python</b>"
                   + (f" — raison : {escape(str(s.fallback_reason))}" if s.fallback_reason else ""))
        out.append(cut(s.verdict))
        if o is not None and not o.ok:
            out.append(f"Orchestrateur : <b style='color:#b91c1c'>ÉCHEC</b> ({escape(str(o.error))})")
    else:
        out.append(f"<b>Verdict de l'orchestrateur</b> <span style='color:#6b7280'>({escape(o.model)}, "
                   f"{o.elapsed_s} s)</span> : {cut(s.verdict)}")
        if full and o.justification:
            out.append(f"Justification de la configuration finale : {cut(o.justification)}")
        dis = o.extra.get("disagreements") or []
        if dis:
            out.append("Désaccords tranchés par l'orchestrateur :<br>" + "<br>".join(
                f"• <b>{escape(str(d['parameter']))}</b> → {escape(str(d['decision']))} : {cut(d['reason'])}"
                for d in (dis if full else dis[:4])) + ("" if full or len(dis) <= 4 else "<br>…"))
    py_dis = [d for d in s.disagreements if not d["agree"]]
    if py_dis:
        out.append("Désaccords calculés par Python (écart &gt; 10 % du domaine) : " + "; ".join(
            f"<b>{escape(d['parameter'])}</b> " + escape(", ".join(f"{k.replace('Agent ', '')}={v}"
                                                               for k, v in d["values"].items()))
            for d in py_dis))
    elif s.disagreements:
        out.append("Désaccords calculés par Python : aucun (tous les paramètres à moins de 10 % du domaine).")
    out.append(f"<b>Configuration proposée</b> ({escape(s.decided_by)}) : {escape(_cfg_txt(cfg.as_dict()))}")
    if full and s.log:
        out.append("Journal : " + "<br>".join(escape(x) for x in s.log))
    out.append(f"<span style='color:#6b7280'>Durée totale : {s.elapsed_s} s. "
               "Validation humaine requise avant le run.</span>")
    return "<br>".join(out)


class AgentsPanel(QGroupBox):
    accepted = pyqtSignal()
    modify = pyqtSignal()
    refused = pyqtSignal()

    def __init__(self):
        super().__init__("Pronostics des agents et verdict de l'orchestrateur")
        v = QVBoxLayout(self)
        self.text = QLabel("Agent Web · Agent Scholar · Agent Maroc · Orchestrateur — choisissez le mode "
                           "« IA agentique » puis « Lancer l'optimisation ».")
        self.text.setWordWrap(True)
        self.text.setObjectName("info")
        self.text.setOpenExternalLinks(True)
        self.text.setTextInteractionFlags(Qt.TextBrowserInteraction)
        v.addWidget(self.text)
        row = QHBoxLayout()
        self.btn_detail = QPushButton("Voir le détail")
        self.btn_accept = QPushButton("Accepter et lancer")
        self.btn_accept.setObjectName("primary")
        self.btn_modify = QPushButton("Modifier")
        self.btn_modify.setToolTip("Copie la configuration dans le formulaire (mode Manuel) pour la modifier.")
        self.btn_refuse = QPushButton("Refuser")
        for b in (self.btn_detail, self.btn_accept, self.btn_modify, self.btn_refuse):
            row.addWidget(b)
        v.addLayout(row)
        self.btn_detail.clicked.connect(self._detail)
        self.btn_accept.clicked.connect(self.accepted.emit)
        self.btn_modify.clicked.connect(self.modify.emit)
        self.btn_refuse.clicked.connect(self.refused.emit)
        self.cfg = None
        self._dlg = None
        self.set_pending(False)
        self.btn_detail.setEnabled(False)

    def set_pending(self, pending: bool) -> None:
        for b in (self.btn_accept, self.btn_modify, self.btn_refuse):
            b.setEnabled(pending)

    def running(self) -> None:
        self.cfg = None
        self.btn_detail.setEnabled(False)
        self.set_pending(False)
        self.text.setText("Consultation des agents en cours (3 agents en parallèle puis orchestrateur, "
                          "60 s maximum par agent)…")

    def show_session(self, cfg) -> None:
        self.cfg = cfg
        self.text.setText(session_html(cfg, full=False))
        self.btn_detail.setEnabled(True)
        self.set_pending(True)

    def _detail(self) -> None:
        if self.cfg is None:
            return
        self._dlg = TextDialog("IA agentique — détail complet des agents et de l'orchestrateur",
                               session_html(self.cfg, full=True), self.window())
        self._dlg.show()


# ------------------------------------------------------------------ comparaison
class CompareDialog(QDialog):
    COLS = [("label", "Instance"), ("algorithme", "Algo"), ("distance_moyenne_km", "Distance moyenne (km)"),
            ("ecart_type_km", "Écart-type (km)"), ("meilleure_km", "Meilleure (km)"),
            ("temps_moyen_s", "Temps moyen (s)"), ("realisables", "Réalisables")]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Comparaison AG / ACO — N32K5 et N68K10, 3 graines")
        self.resize(900, 320)
        v = QVBoxLayout(self)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels([c[1] for c in self.COLS])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setObjectName("info")
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.table)
        v.addWidget(self.info)

    def add_row(self, r: dict) -> None:
        k = self.table.rowCount()
        self.table.insertRow(k)
        for c, (key, _) in enumerate(self.COLS):
            self.table.setItem(k, c, _item(r[key]))
