"""Headless PySide6 GUI smoke tests for SQL-RAG-2025 MainWindow."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.gui.main_window import MainWindow


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_mainwindow_loads_tables_and_columns_headless(tmp_path: Path) -> None:
    _ensure_qapp()

    src_db = tmp_path / "gui_src.sqlite3"
    conn = sqlite3.connect(str(src_db))
    conn.execute("CREATE TABLE Articles (ArticleID INTEGER PRIMARY KEY, Title TEXT, Body TEXT)")
    conn.execute("INSERT INTO Articles VALUES (1, 'عنوان تست', 'متن کامل مقاله برای بردارسازی')")
    conn.commit()
    conn.close()

    cfg_path = tmp_path / "config.json"
    win = MainWindow(config_path=cfg_path)
    try:
        assert win.tabs.count() == 5

        # Switch Source to SQLite local test and load tables
        win.chk_src_sqlite.setChecked(True)
        win.txt_src_sqlite_path.setText(str(src_db))
        win._load_source_tables()

        assert win.tbl_source_tables.rowCount() == 1
        item = win.tbl_source_tables.item(0, 0)
        assert item is not None
        item.setCheckState(Qt.CheckState.Checked)

        # Select row to display columns
        win.tbl_source_tables.setCurrentCell(0, 0)
        assert win.tbl_source_columns.rowCount() == 3

        # Collect config and verify active selection
        cfg = win._collect_config_from_ui()
        active = cfg.active_table_selections()
        assert len(active) == 1
        assert active[0].table_name == "Articles"
        assert "Title" in active[0].selected_columns
        assert "Body" in active[0].selected_columns
        assert active[0].key_columns == ["ArticleID"]
    finally:
        win.close()
