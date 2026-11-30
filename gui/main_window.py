"""Fenêtre principale : deux onglets, style industriel sobre."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontMetrics
from PyQt5.QtWidgets import QMainWindow, QTabBar, QTabWidget

from gui.digital_twin_tab import DigitalTwinTab
from gui.optimization_tab import OptimizationTab

QSS = """
QWidget { font-family: 'Segoe UI'; font-size: 9pt; color: #1f2937; }
QMainWindow, QTabWidget::pane { background: #eef0f3; }
QGroupBox { background: #ffffff; border: 1px solid #d1d5db; border-radius: 3px;
            margin-top: 10px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #374151; }
QGroupBox:disabled { color: #9ca3af; }
QTabBar::tab { background: #dfe3e8; padding: 6px 18px; border: 1px solid #c4c9d0;
               border-bottom: none; margin-right: 2px; }
QTabBar::tab:selected { background: #ffffff; font-weight: 600; }
QPushButton { background: #f3f4f6; border: 1px solid #c4c9d0; border-radius: 3px;
              padding: 5px 10px; }
QPushButton:hover { background: #e5e7eb; }
QPushButton:disabled { color: #9ca3af; background: #f3f4f6; }
QPushButton#primary { background: #1d4ed8; color: white; border-color: #1e40af; font-weight: 600; }
QPushButton#primary:disabled { background: #93a8d8; }
QComboBox, QSpinBox, QDoubleSpinBox { background: white; border: 1px solid #c4c9d0;
              border-radius: 2px; padding: 2px 4px; }
QProgressBar { border: 1px solid #c4c9d0; border-radius: 2px; text-align: center;
               background: #f3f4f6; height: 16px; }
QProgressBar::chunk { background: #1d4ed8; }
QLabel#info { background: #f8fafc; border: 1px solid #e5e7eb; padding: 4px; color: #374151; }
QLabel#placeholder { color: #6b7280; }
QScrollArea { border: none; background: white; }
QTableWidget { gridline-color: #e5e7eb; }
"""


class BoldSafeTabBar(QTabBar):
    """L'onglet sélectionné est en gras (QSS) : sa largeur est calculée avec la police
    grasse pour que le titre ne soit jamais tronqué. Aucun changement visuel."""

    def tabSizeHint(self, index: int):
        size = super().tabSizeHint(index)
        bold = QFont(self.font())
        bold.setBold(True)
        extra = (QFontMetrics(bold).horizontalAdvance(self.tabText(index))
                 - self.fontMetrics().horizontalAdvance(self.tabText(index)))
        size.setWidth(size.width() + max(0, extra) + 8)
        return size


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Plateforme CVRP — Casablanca Sidi Maarouf (V3)")
        from PyQt5.QtWidgets import QApplication
        avail = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1500, avail.width() - 20), min(920, avail.height() - 40))
        self.setStyleSheet(QSS)
        tabs = QTabWidget()
        tabs.setTabBar(BoldSafeTabBar())
        tabs.tabBar().setElideMode(Qt.ElideNone)
        self.opt_tab = OptimizationTab()
        tabs.addTab(self.opt_tab, "Poste de commande d'optimisation")
        self.twin_tab = DigitalTwinTab(self.opt_tab.server)
        self.opt_tab.solution_ready.connect(self.twin_tab.set_solution)
        tabs.addTab(self.twin_tab, "Jumeau numérique")
        self.setCentralWidget(tabs)

    def closeEvent(self, e):
        self.twin_tab.shutdown()
        self.opt_tab.shutdown()
        super().closeEvent(e)
