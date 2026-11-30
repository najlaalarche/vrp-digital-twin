"""Point d'entrée : plateforme CVRP + jumeau numérique (brouillon)."""
from __future__ import annotations

import logging
import os
import sys

# Rendu indépendant de la mise à l'échelle Windows (125 %, 150 %, 200 %…) :
# pas de mise à l'échelle Qt, polices calculées à 96 dpi, Chromium (carte) à l'échelle 1.
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "0"
os.environ["QT_SCALE_FACTOR"] = "1"
os.environ["QT_FONT_DPI"] = "96"
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
    os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "") + " --force-device-scale-factor=1").strip()

from PyQt5 import QtWebEngineWidgets  # noqa: F401  (doit précéder QApplication)
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from config.settings import LOG_FILE


def main() -> None:
    logging.basicConfig(level=logging.INFO, filename=LOG_FILE, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    QApplication.setAttribute(Qt.AA_DisableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)
    app = QApplication(sys.argv)
    from gui.main_window import MainWindow  # après QApplication (QtWebEngine)

    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
