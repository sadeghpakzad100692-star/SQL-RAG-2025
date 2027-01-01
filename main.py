"""Application entry point for SQL-RAG-2025 v1.0.0 (Python 3.13).

Enforces strict 100% offline environment variables BEFORE importing any Qt or ML
packages so no telemetry or model download request can ever be triggered.
Also resolves application data paths cleanly both from source and when packaged
as a standalone Windows .exe via PyInstaller (`sys.frozen`).
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app import __app_name__, __version__
from app.offline_guard import enforce_offline_environment

# CRITICAL: Enforce offline mode prior to importing any downstream libraries.
enforce_offline_environment()


def get_runtime_base_dir() -> Path:
    """Return directory next to the .exe when frozen with PyInstaller, else project root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "sql_rag_2025.log"
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            str(log_file),
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        ),
    ]
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def main() -> int:
    base_dir = get_runtime_base_dir()
    _configure_logging(base_dir / "logs")

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from app.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

    window = MainWindow(config_path=base_dir / "config.json")
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
