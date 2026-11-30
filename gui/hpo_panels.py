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


# ------------------------------------------------------------------ Full agentic (agent pilote)
_STEP_STYLE = {"outil": "color:#1d4ed8;font-weight:600", "résultat": "color:#374151",
               "refus": "color:#b45309", "secours": "color:#b45309;font-weight:600",
               "vérification": "color:#6d28d9", "correction": "color:#b45309", "fin": "color:#15803d;font-weight:600"}
TRIAL_COLS = ["#", "Source", "Algo", "Distance moy. (km)", "Objectif", "σ", "Valide", "Temps/graine (s)",
              "Paramètres"]


def pilot_step_html(s: dict) -> str:
    style = _STEP_STYLE.get(s["kind"], "color:#111827")
    out = f"<span style='color:#6b7280'>[{s['t_s']:5.1f} s]</span> <span style='{style}'>{escape(s['text'])}</span>"
    if s.get("raison"):
        out += f"<br>&nbsp;&nbsp;&nbsp;<i style='color:#4b5563'>raison : {escape(s['raison'])}</i>"
    if s.get("args"):
        out += f"<br>&nbsp;&nbsp;&nbsp;<span style='color:#6b7280'>paramètres : {escape(str(s['args']))[:400]}</span>"
    return out


def pilot_summary_html(s) -> str:
    color = "#b45309" if s.decided_by != "Agent pilote" else "#15803d"
    out = [f"<b>Décidé par : <span style='color:{color}'>{escape(s.decided_by)}</span></b>"
           + (f" — {escape(s.fallback_reason)}" if s.fallback_reason else ""),
           f"<b>Algorithme choisi : {s.algorithm}</b> — {s.tool_calls} appel(s) d'outils, {s.elapsed_s:.0f} s",
           f"<b>Réglages :</b> {escape(_cfg_txt(s.params))}",
           f"<b>Pourquoi cet algorithme :</b> {escape(s.why_algorithm)}",
           f"<b>Pourquoi ces réglages :</b> {escape(s.why_params)}",
           f"<b>Justification :</b> {escape(s.justification)}"]
    if s.unverified_numbers:
        out.append("<b style='color:#b91c1c'>⚠ Chiffres non retrouvés dans les résultats des outils : "
                   + escape(", ".join(s.unverified_numbers)) + "</b>")
    elif s.decided_by == "Agent pilote":
        out.append("<span style='color:#15803d'>✓ Chiffres de la justification vérifiés par Python "
                   "(issus des résultats des outils).</span>")
    if s.filled_from_trials:
        out.append("Paramètres non fournis par l'agent, repris du meilleur essai : "
                   + escape(", ".join(s.filled_from_trials)))
    return "<br>".join(out)


def fill_trials_table(table: QTableWidget, trials) -> None:
    table.setRowCount(len(trials))
    for r, t in enumerate(trials):
        vals = [t.n, t.source, t.algorithm, f"{t.distance_km:.2f}", f"{t.objective:.2f}", f"{t.std:.2f}",
                "oui" if t.feasible else "NON", f"{t.time_s:.2f}", _cfg_txt(t.params)]
        for c, v in enumerate(vals):
            table.setItem(r, c, _item(v))
    table.resizeColumnsToContents()


def _trials_table() -> QTableWidget:
    t = QTableWidget(0, len(TRIAL_COLS))
    t.setHorizontalHeaderLabels(TRIAL_COLS)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setStretchLastSection(True)
    t.setEditTriggers(QTableWidget.NoEditTriggers)
    return t


class PilotDialog(QDialog):
    """Fenêtre de validation humaine (une seule) de la proposition de l'agent pilote."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Full agentic — validation de la proposition de l'agent pilote")
        self.resize(980, 620)
        v = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setHtml(pilot_summary_html(session))
        v.addWidget(tb, 3)
        v.addWidget(QLabel("<b>Essais pilotes (budget réduit, vrais calculs)</b>"))
        table = _trials_table()
        fill_trials_table(table, session.trials)
        v.addWidget(table, 2)
        row = QHBoxLayout()
        self.btn_accept = QPushButton("Accepter et lancer (run final à budget complet)")
        self.btn_accept.setObjectName("primary")
        self.btn_modify = QPushButton("Modifier (copie dans le formulaire, mode Manuel)")
        self.btn_refuse = QPushButton("Refuser")
        for b in (self.btn_accept, self.btn_modify, self.btn_refuse):
            row.addWidget(b)
        v.addLayout(row)


class PilotPanel(QGroupBox):
    accepted = pyqtSignal()
    modify = pyqtSignal()
    refused = pyqtSignal()

    def __init__(self):
        super().__init__("Full agentic — journal de l'agent pilote")
        v = QVBoxLayout(self)
        self.log = QTextBrowser()
        self.log.setMinimumHeight(170)
        v.addWidget(self.log)
        self.summary = QLabel("L'agent pilote choisit l'algorithme et ses réglages en lançant de vrais essais "
                              "(budget : 8 appels d'outils, 3 min), puis une validation humaine est demandée.")
        self.summary.setWordWrap(True)
        self.summary.setObjectName("info")
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.summary)
        self.table = _trials_table()
        self.table.setMaximumHeight(150)
        self.table.setVisible(False)
        v.addWidget(self.table)
        self.btn_validate = QPushButton("Ouvrir la fenêtre de validation")
        self.btn_validate.setEnabled(False)
        self.btn_validate.clicked.connect(self.open_dialog)
        v.addWidget(self.btn_validate)
        self.session = None
        self.pending = False
        self._dlg = None

    def running(self) -> None:
        self.session, self.pending = None, False
        self.log.clear()
        self.table.setVisible(False)
        self.btn_validate.setEnabled(False)
        self.summary.setText("Session Full agentic en cours…")

    def add_step(self, s: dict) -> None:
        self.log.append(pilot_step_html(s))
        self.summary.setText(f"En cours — {escape(s['text'][:160])}")

    def show_session(self, s) -> None:
        self.session, self.pending = s, True
        self.summary.setText(pilot_summary_html(s))
        fill_trials_table(self.table, s.trials)
        self.table.setVisible(True)
        self.btn_validate.setEnabled(True)
        self.open_dialog()

    def set_pending(self, pending: bool) -> None:
        self.pending = pending
        self.btn_validate.setEnabled(pending and self.session is not None)
        if not pending and self._dlg is not None:
            self._dlg.close()

    def note(self, html: str) -> None:
        self.summary.setText(self.summary.text() + "<br>" + html)

    def open_dialog(self) -> None:
        if self.session is None or not self.pending:
            return
        dlg = PilotDialog(self.session, self.window())
        dlg.btn_accept.clicked.connect(lambda: (dlg.close(), self.accepted.emit()))
        dlg.btn_modify.clicked.connect(lambda: (dlg.close(), self.modify.emit()))
        dlg.btn_refuse.clicked.connect(lambda: (dlg.close(), self.refused.emit()))
        self._dlg = dlg
        dlg.show()
