"""Canevas Matplotlib des quadrants 2 (plan cartésien) et 3 (convergence + charges)."""
from __future__ import annotations

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from config.settings import VEHICLE_COLORS
from core.models import CVRPInstance

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
DPI = 96   # dpi fixe : tailles de police indépendantes de la mise à l'échelle Windows


def _style(ax) -> None:
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9ca3af")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)


class CartesianCanvas(FigureCanvasQTAgg):
    """Q2 : coordonnées d'origine du benchmark (espace d'optimisation)."""

    def __init__(self):
        self.fig = Figure(figsize=(5, 4), dpi=DPI, tight_layout=True)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.inst: CVRPInstance | None = None
        self.clear("Aucune instance chargée")

    def clear(self, msg: str = "") -> None:
        self.ax.clear()
        _style(self.ax)
        if msg:
            self.ax.text(0.5, 0.5, msg, ha="center", va="center", color=MUTED,
                         transform=self.ax.transAxes)
        self.draw_idle()

    def plot(self, inst: CVRPInstance, routes=None, vehicles=None, subtitle: str = "") -> None:
        self.inst = inst
        ax = self.ax
        ax.clear()
        _style(ax)
        xs = [n.bench_x for n in inst.nodes]
        ys = [n.bench_y for n in inst.nodes]
        if routes:
            for k, r in enumerate(routes):
                v = vehicles[k] if vehicles else k
                c = VEHICLE_COLORS[v % len(VEHICLE_COLORS)]
                ax.plot([xs[i] for i in r], [ys[i] for i in r], "-", color=c, lw=1.6,
                        label=f"V{v + 1}", zorder=1)
                ax.scatter([xs[i] for i in r[1:-1]], [ys[i] for i in r[1:-1]], s=70, color=c,
                           edgecolors="white", linewidths=0.6, zorder=2)
            ax.legend(fontsize=7, loc="best", frameon=False, ncol=2)
        else:
            ax.scatter(xs[1:], ys[1:], s=70, color="#6b7280", edgecolors="white", zorder=2)
        for n in inst.nodes[1:]:
            ax.text(n.bench_x, n.bench_y, str(n.idx), fontsize=6.5, color="white",
                    ha="center", va="center", zorder=3, fontweight="bold")
        ax.scatter([xs[0]], [ys[0]], marker="s", s=110, color=INK, zorder=4)
        ax.annotate("Dépôt", (xs[0], ys[0]), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=INK)
        ax.set_title(f"{inst.name} — coordonnées benchmark{subtitle}", fontsize=9, color=INK,
                     loc="left")
        self.draw_idle()


class PerformanceCanvas(FigureCanvasQTAgg):
    """Q3 : convergence (haut) et charge par véhicule (bas)."""

    def __init__(self):
        self.fig = Figure(figsize=(5, 4), dpi=DPI, layout="constrained")
        self.fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04, hspace=0.08)
        super().__init__(self.fig)
        self.ax1, self.ax2 = self.fig.subplots(2, 1)
        self.reset()

    def reset(self, label: str = "") -> None:
        for ax in (self.ax1, self.ax2):
            ax.clear()
            _style(ax)
        self.ax1.set_title(f"Convergence de l'objectif {label}".strip(), fontsize=9, color=INK,
                           loc="left")
        self.ax2.set_title("Charge par véhicule", fontsize=9, color=INK, loc="left")
        self.draw_idle()

    def convergence(self, best: list[float], mean: list[float], unit: str) -> None:
        ax = self.ax1
        title = ax.get_title(loc="left")
        ax.clear()
        _style(ax)
        x = range(1, len(best) + 1)
        ax.plot(x, mean, color="#9ca3af", lw=1, label="moyenne")
        ax.plot(x, best, color="#1d4ed8", lw=1.8, label="meilleur")
        ax.set_xlabel(unit, fontsize=8, color=MUTED, labelpad=1)
        ax.set_ylabel("objectif", fontsize=8, color=MUTED)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        lo, hi = min(best), max(max(mean), max(best))
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        ax.set_ylim(lo - pad, hi + pad)
        ax.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  ncol=2, borderaxespad=0.1, handlelength=1.5)   # au-dessus du tracé
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        self.draw_idle()

    def loads(self, loads: list[float], caps: list[int], vehicles: list[int]) -> None:
        ax = self.ax2
        ax.clear()
        _style(ax)
        k = len(caps)
        per_v = [0.0] * k
        for load, v in zip(loads, vehicles):
            per_v[v] = load
        xs = range(k)
        ax.bar(xs, caps, color="#e5e7eb", edgecolor="#9ca3af", width=0.7, label="capacité")
        cols = [VEHICLE_COLORS[v % len(VEHICLE_COLORS)] if per_v[v] <= caps[v] else "#b91c1c"
                for v in xs]
        ax.bar(xs, per_v, color=cols, width=0.45, label="charge")
        for v in xs:
            pct = 100 * per_v[v] / caps[v]
            ax.text(v, max(per_v[v], caps[v]) * 1.02, f"{pct:.0f} %", ha="center",
                    fontsize=7.5, color=INK)
        ax.set_xticks(list(xs), [f"V{v + 1}" for v in xs])
        ax.set_ylim(0, max(max(caps), max(per_v)) * 1.18)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_title("Charge / capacité (% d'utilisation)", fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  ncol=2, borderaxespad=0.1, handlelength=1.2)   # au-dessus du graphique
        self.draw_idle()
