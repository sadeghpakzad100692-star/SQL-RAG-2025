"""Main Persian RTL PySide6 Desktop Window for SQL-RAG-2025."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app import __version__
from app.config import (
    AppConfig,
    SQLSERVER_2025_MAX_FLOAT32_DIM,
    TableSelectionConfig,
)
from app.embedders.factory import create_text_embedder
from app.embedders.vllm_embeddinggemma2 import VllmEmbeddingGemma2Embedder
from app.gui.theme import APP_STYLESHEET
from app.gui.worker import SearchWorker, VectorizationWorker
from app.models import (
    ColumnMetadata,
    PipelineStats,
    RowStatus,
    RunMode,
    RunStatus,
    SearchResult,
    TableMetadata,
    TableProgressEvent,
)
from app.source import create_source_reader
from app.storage import LocalCheckpointManager, SqlServer2025Repository, create_repository

STATUS_FA_MAP: dict[str, tuple[str, str]] = {
    RowStatus.PENDING.value: ("در صف", "#64748B"),
    RowStatus.IN_PROGRESS.value: ("در حال پردازش", "#2563EB"),
    RowStatus.PAUSED.value: ("متوقف موقت", "#D97706"),
    RowStatus.COMPLETED.value: ("تکمیل شده", "#059669"),
    RowStatus.SKIPPED.value: ("بدون تغییر (ردشده)", "#0284C7"),
    RowStatus.FAILED.value: ("خطا", "#DC2626"),
}

TEXT_SQL_TYPES = {
    "char",
    "varchar",
    "nchar",
    "nvarchar",
    "text",
    "ntext",
    "xml",
    "json",
}


class SqlPreviewDialog(QDialog):
    """Modal dialog displaying the generated SQL Server 2025 DDL script."""

    def __init__(self, sql_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("اسکریپت T-SQL جداول برداری SQL Server 2025")
        self.resize(840, 600)
        layout = QVBoxLayout(self)

        editor = QPlainTextEdit()
        editor.setReadOnly(True)
        editor.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        editor.setPlainText(sql_text)
        layout.addWidget(editor)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class MainWindow(QMainWindow):
    """Primary desktop window with Persian RTL interface and 5 functional tabs."""

    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.config_path = config_path or Path("config.json")
        self.config = AppConfig.load(self.config_path)

        self._worker: VectorizationWorker | None = None
        self._search_worker: SearchWorker | None = None
        self._progress_row_index: dict[str, int] = {}
        self._search_results_cache: list[SearchResult] = []

        # Discovered source metadata & per-table selections state
        self._discovered_tables: list[TableMetadata] = []
        self._columns_cache: dict[str, list[ColumnMetadata]] = {}
        self._selections_map: dict[str, TableSelectionConfig] = {
            sel.full_name: sel for sel in self.config.table_selections if sel.table_name
        }
        self._active_table_key: str = ""
        self._updating_tables_ui: bool = False
        self._updating_columns_ui: bool = False

        self.setWindowTitle(
            f"بردارساز جداول سیکوئل‌سرور SQL-RAG-2025 v{__version__} — SQL Server 2025 (Python 3.13)"
        )
        self.resize(1280, 860)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.setStyleSheet(APP_STYLESHEET)

        self._build_ui()
        self._load_config_into_ui()
        self._refresh_checkpoint_banner()

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # Top Offline Banner
        banner = QFrame()
        banner.setObjectName("OfflineBanner")
        banner_layout = QHBoxLayout(banner)
        banner_layout.setContentsMargins(12, 8, 12, 8)

        title_lbl = QLabel(
            f"سامانه دسکتاپ بردارسازی جداول سیکوئل‌سرور (SQL-RAG-2025 نسخه {__version__}) — SQL Server 2025 Native VECTOR"
        )
        title_lbl.setObjectName("OfflineBannerTitle")
        banner_layout.addWidget(title_lbl)
        banner_layout.addStretch()

        badge = QLabel(f"v{__version__} | Python 3.13 | ۱۰۰٪ آفلاین")
        badge.setObjectName("OfflineBadge")
        banner_layout.addWidget(badge)
        root_layout.addWidget(banner)

        # Resume Checkpoint Alert Banner
        self.resume_banner = QFrame()
        self.resume_banner.setObjectName("ResumeBanner")
        rb_layout = QHBoxLayout(self.resume_banner)
        rb_layout.setContentsMargins(10, 6, 10, 6)
        self.lbl_resume_banner = QLabel("")
        self.lbl_resume_banner.setObjectName("ResumeBannerText")
        rb_layout.addWidget(self.lbl_resume_banner)
        rb_layout.addStretch()
        self.btn_banner_resume = QPushButton("ادامه فوری از نقطه توقف")
        self.btn_banner_resume.setObjectName("BtnResume")
        self.btn_banner_resume.clicked.connect(lambda: self._start_pipeline(RunMode.RESUME))
        rb_layout.addWidget(self.btn_banner_resume)
        self.resume_banner.setVisible(False)
        root_layout.addWidget(self.resume_banner)

        # Main Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_operations_tab(), "۱. جداول، ستون‌ها و اجرا")
        self.tabs.addTab(self._build_sql_tab(), "۲. سیکوئل‌سرور منبع و مقصد")
        self.tabs.addTab(self._build_model_tab(), "۳. مدل امبدینگ و قطعه‌بندی")
        self.tabs.addTab(self._build_search_tab(), "۴. تست جستجوی برداری")
        self.tabs.addTab(self._build_logs_tab(), "۵. گزارش لحظه‌ای (Logs)")
        root_layout.addWidget(self.tabs, stretch=1)

        self.statusBar().showMessage("آماده شروع عملیات کاملاً آفلاین.")

    def _make_kpi_card(self, title: str, initial: str = "0") -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setProperty("class", "KpiCard")
        v = QVBoxLayout(card)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(2)
        t_lbl = QLabel(title)
        t_lbl.setProperty("class", "KpiTitle")
        val_lbl = QLabel(initial)
        val_lbl.setProperty("class", "KpiValue")
        v.addWidget(t_lbl)
        v.addWidget(val_lbl)
        return card, val_lbl

    # ------------------------------------------------------------------ Tab 1: Operations & Table/Column Selection
    def _build_operations_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # Top splitter: Left = Source Tables, Right = Columns of Selected Table
        selector_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Panel A: Source Tables
        tables_group = QGroupBox("جداول سیکوئل‌سرور منبع (انتخاب یک یا چند جدول)")
        tg_layout = QVBoxLayout(tables_group)

        t_top_row = QHBoxLayout()
        self.btn_load_tables = QPushButton("بارگذاری جداول از منبع")
        self.btn_load_tables.clicked.connect(self._load_source_tables)
        self.chk_include_views = QCheckBox("شامل Viewها")
        self.txt_table_filter = QLineEdit()
        self.txt_table_filter.setPlaceholderText("جستجوی نام جدول...")
        self.txt_table_filter.textChanged.connect(self._filter_tables_list)
        t_top_row.addWidget(self.btn_load_tables)
        t_top_row.addWidget(self.chk_include_views)
        t_top_row.addWidget(self.txt_table_filter, stretch=1)
        tg_layout.addLayout(t_top_row)

        self.tbl_source_tables = QTableWidget(0, 4)
        self.tbl_source_tables.setHorizontalHeaderLabels(
            ["انتخاب و نام جدول", "تعداد رکورد", "کلید اصلی", "ستون‌های انتخابی"]
        )
        self.tbl_source_tables.setAlternatingRowColors(True)
        self.tbl_source_tables.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_source_tables.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        t_hdr = self.tbl_source_tables.horizontalHeader()
        t_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        t_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        t_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        t_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_source_tables.itemChanged.connect(self._on_table_item_changed)
        self.tbl_source_tables.currentCellChanged.connect(self._on_table_row_selected)
        tg_layout.addWidget(self.tbl_source_tables)

        t_btn_row = QHBoxLayout()
        btn_sel_all_tbl = QPushButton("انتخاب همه جداول")
        btn_sel_all_tbl.setObjectName("BtnSecondary")
        btn_sel_all_tbl.clicked.connect(lambda: self._toggle_all_tables(True))
        btn_clear_tbl = QPushButton("لغو انتخاب همه")
        btn_clear_tbl.setObjectName("BtnSecondary")
        btn_clear_tbl.clicked.connect(lambda: self._toggle_all_tables(False))
        self.lbl_tables_summary = QLabel("۰ جدول انتخاب شده")
        t_btn_row.addWidget(btn_sel_all_tbl)
        t_btn_row.addWidget(btn_clear_tbl)
        t_btn_row.addStretch()
        t_btn_row.addWidget(self.lbl_tables_summary)
        tg_layout.addLayout(t_btn_row)

        selector_splitter.addWidget(tables_group)

        # Panel B: Columns of Selected Table
        cols_group = QGroupBox("ستون‌های جدول انتخاب‌شده (انتخاب یک یا چند ستون برای امبد)")
        cg_layout = QVBoxLayout(cols_group)

        self.lbl_active_table = QLabel("یک جدول را از لیست انتخاب کنید تا ستون‌های آن نمایش داده شود.")
        cg_layout.addWidget(self.lbl_active_table)

        self.tbl_source_columns = QTableWidget(0, 4)
        self.tbl_source_columns.setHorizontalHeaderLabels(
            ["امبد شود؟", "نام ستون", "نوع داده", "ستون کلید (Key)"]
        )
        self.tbl_source_columns.setAlternatingRowColors(True)
        c_hdr = self.tbl_source_columns.horizontalHeader()
        c_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        c_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        c_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        c_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_source_columns.itemChanged.connect(self._on_column_item_changed)
        cg_layout.addWidget(self.tbl_source_columns)

        where_row = QHBoxLayout()
        where_row.addWidget(QLabel("شرط فیلتر (WHERE اختیاری):"))
        self.txt_table_where = QLineEdit()
        self.txt_table_where.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_table_where.setPlaceholderText("مثال: IsActive = 1")
        self.txt_table_where.editingFinished.connect(self._on_where_clause_changed)
        where_row.addWidget(self.txt_table_where, stretch=1)
        cg_layout.addLayout(where_row)

        c_btn_row = QHBoxLayout()
        btn_all_cols = QPushButton("انتخاب همه ستون‌ها")
        btn_all_cols.setObjectName("BtnSecondary")
        btn_all_cols.clicked.connect(lambda: self._select_columns_preset("all"))
        btn_text_cols = QPushButton("فقط ستون‌های متنی")
        btn_text_cols.setObjectName("BtnSecondary")
        btn_text_cols.clicked.connect(lambda: self._select_columns_preset("text"))
        btn_none_cols = QPushButton("لغو همه ستون‌ها")
        btn_none_cols.setObjectName("BtnSecondary")
        btn_none_cols.clicked.connect(lambda: self._select_columns_preset("none"))
        c_btn_row.addWidget(btn_all_cols)
        c_btn_row.addWidget(btn_text_cols)
        c_btn_row.addWidget(btn_none_cols)
        c_btn_row.addStretch()
        cg_layout.addLayout(c_btn_row)

        selector_splitter.addWidget(cols_group)
        selector_splitter.setStretchFactor(0, 5)
        selector_splitter.setStretchFactor(1, 5)
        layout.addWidget(selector_splitter, stretch=4)

        # Action Control Buttons
        ctrl_group = QGroupBox("کنترل عملیات (توقف موقت / ادامه از نقطه قبل / امبد تغییریافته‌ها)")
        ctrl_layout = QHBoxLayout(ctrl_group)

        self.btn_start = QPushButton("▶ شروع پردازش")
        self.btn_start.clicked.connect(lambda: self._start_pipeline(RunMode.START_NEW))

        self.btn_pause = QPushButton("⏸ توقف موقت")
        self.btn_pause.setObjectName("BtnPause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._pause_pipeline)

        self.btn_resume = QPushButton("⏯ ادامه از نقطه توقف")
        self.btn_resume.setObjectName("BtnResume")
        self.btn_resume.clicked.connect(lambda: self._start_pipeline(RunMode.RESUME))

        self.btn_smart_restart = QPushButton("🔄 امبد تغییریافته‌ها (هوشمند)")
        self.btn_smart_restart.setObjectName("BtnSmartRestart")
        self.btn_smart_restart.clicked.connect(lambda: self._start_pipeline(RunMode.SMART_RESTART))

        self.btn_retry_failed = QPushButton("♻ تلاش مجدد خطاها")
        self.btn_retry_failed.setObjectName("BtnSecondary")
        self.btn_retry_failed.clicked.connect(lambda: self._start_pipeline(RunMode.RETRY_FAILED))

        self.btn_force_rebuild = QPushButton("⚠ بازسازی کامل")
        self.btn_force_rebuild.setObjectName("BtnDanger")
        self.btn_force_rebuild.clicked.connect(self._confirm_force_rebuild)

        self.btn_stop = QPushButton("⏹ لغو")
        self.btn_stop.setObjectName("BtnDanger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_pipeline)

        for btn in (
            self.btn_start,
            self.btn_pause,
            self.btn_resume,
            self.btn_smart_restart,
            self.btn_retry_failed,
            self.btn_force_rebuild,
            self.btn_stop,
        ):
            ctrl_layout.addWidget(btn)
        layout.addWidget(ctrl_group)

        # KPI Cards
        kpi_row = QHBoxLayout()
        c1, self.kpi_total_rows = self._make_kpi_card("کل رکوردها")
        c2, self.kpi_processed = self._make_kpi_card("امبد شده")
        c3, self.kpi_changed = self._make_kpi_card("تغییریافته (بروزرسانی)")
        c4, self.kpi_skipped = self._make_kpi_card("بدون تغییر (ردشده)")
        c5, self.kpi_failed = self._make_kpi_card("خطا")
        c6, self.kpi_chunks = self._make_kpi_card("قطعات برداری")
        c7, self.kpi_speed = self._make_kpi_card("سرعت (قطعه/ثانیه)", "0.0")
        for c in (c1, c2, c3, c4, c5, c6, c7):
            kpi_row.addWidget(c)
        layout.addLayout(kpi_row)

        # Progress bar + current status label
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.lbl_current_op = QLabel("آماده شروع...")
        layout.addWidget(self.lbl_current_op)

        # Live Per-Table Execution Status Table
        self.tbl_progress = QTableWidget(0, 8)
        self.tbl_progress.setHorizontalHeaderLabels(
            [
                "جدول منبع",
                "ستون‌های انتخابی",
                "ستون کلید",
                "وضعیت",
                "پیشرفت رکورد",
                "تغییریافته",
                "ردشده",
                "پیام",
            ]
        )
        self.tbl_progress.setAlternatingRowColors(True)
        p_hdr = self.tbl_progress.horizontalHeader()
        p_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        p_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl_progress, stretch=3)

        return tab

    # ------------------------------------------------------------------ Tab 2: Source & Destination SQL Server
    def _build_sql_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(10)

        # Source SQL Server Group
        src_group = QGroupBox("تنظیمات سیکوئل‌سرور منبع (Source SQL Server)")
        src_form = QFormLayout(src_group)

        self.chk_src_sqlite = QCheckBox("حالت تست آفلاین محلی با SQLite (به جای SQL Server منبع)")
        self.chk_src_sqlite.toggled.connect(self._toggle_src_sqlite_mode)
        src_form.addRow(self.chk_src_sqlite)

        src_sqlite_row = QHBoxLayout()
        self.txt_src_sqlite_path = QLineEdit()
        self.txt_src_sqlite_path.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        btn_browse_src_sqlite = QPushButton("انتخاب فایل...")
        btn_browse_src_sqlite.setObjectName("BtnSecondary")
        btn_browse_src_sqlite.clicked.connect(self._browse_src_sqlite)
        src_sqlite_row.addWidget(self.txt_src_sqlite_path, stretch=1)
        src_sqlite_row.addWidget(btn_browse_src_sqlite)
        src_form.addRow("مسیر فایل SQLite منبع:", src_sqlite_row)

        self.txt_src_driver = QLineEdit()
        self.txt_src_driver.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_src_server = QLineEdit()
        self.txt_src_server.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.spn_src_port = QSpinBox()
        self.spn_src_port.setRange(1, 65535)
        self.txt_src_db = QLineEdit()
        self.txt_src_db.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.chk_src_trusted = QCheckBox("احراز هویت ویندوز (Windows Trusted Connection)")
        self.chk_src_trusted.toggled.connect(self._toggle_src_auth_fields)
        self.txt_src_user = QLineEdit()
        self.txt_src_user.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_src_pass = QLineEdit()
        self.txt_src_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_src_pass.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.chk_src_encrypt = QCheckBox("رمزنگاری ارتباط (Encrypt=yes)")
        self.chk_src_trust_cert = QCheckBox("اعتماد به گواهی سرور (TrustServerCertificate=yes)")
        self.spn_src_timeout = QSpinBox()
        self.spn_src_timeout.setRange(3, 120)

        src_form.addRow("درایور ODBC:", self.txt_src_driver)
        src_form.addRow("آدرس سرور منبع (Host/IP):", self.txt_src_server)
        src_form.addRow("پورت:", self.spn_src_port)
        src_form.addRow("نام پایگاه‌داده منبع:", self.txt_src_db)
        src_form.addRow(self.chk_src_trusted)
        src_form.addRow("نام کاربری SQL:", self.txt_src_user)
        src_form.addRow("رمز عبور SQL:", self.txt_src_pass)
        src_form.addRow(self.chk_src_encrypt)
        src_form.addRow(self.chk_src_trust_cert)
        src_form.addRow("زمان انتظار اتصال (ثانیه):", self.spn_src_timeout)

        src_btn_row = QHBoxLayout()
        btn_test_src = QPushButton("تست اتصال سیکوئل‌سرور منبع")
        btn_test_src.clicked.connect(self._test_source_connection)
        btn_load_from_tab2 = QPushButton("بارگذاری جداول منبع")
        btn_load_from_tab2.setObjectName("BtnSecondary")
        btn_load_from_tab2.clicked.connect(self._load_source_tables)
        src_btn_row.addWidget(btn_test_src)
        src_btn_row.addWidget(btn_load_from_tab2)
        src_btn_row.addStretch()
        src_form.addRow(src_btn_row)
        layout.addWidget(src_group)

        # Destination SQL Server Group
        dst_group = QGroupBox("تنظیمات سیکوئل‌سرور مقصد و جداول برداری (Destination SQL Server 2025)")
        dst_form = QFormLayout(dst_group)

        self.chk_dst_same_as_src = QCheckBox(
            "ذخیره وکتورها در همان سیکوئل‌سرور و پایگاه‌داده منبع (Same as Source)"
        )
        self.chk_dst_same_as_src.toggled.connect(self._toggle_dst_same_as_source)
        dst_form.addRow(self.chk_dst_same_as_src)

        self.chk_dst_sqlite = QCheckBox("حالت تست آفلاین محلی با SQLite برای مقصد")
        self.chk_dst_sqlite.toggled.connect(self._toggle_dst_same_as_source)
        dst_form.addRow(self.chk_dst_sqlite)

        self.txt_dst_sqlite_path = QLineEdit()
        self.txt_dst_sqlite_path.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        dst_form.addRow("مسیر فایل SQLite مقصد:", self.txt_dst_sqlite_path)

        self.txt_dst_driver = QLineEdit()
        self.txt_dst_driver.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_dst_server = QLineEdit()
        self.txt_dst_server.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.spn_dst_port = QSpinBox()
        self.spn_dst_port.setRange(1, 65535)
        self.txt_dst_db = QLineEdit()
        self.txt_dst_db.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.chk_dst_trusted = QCheckBox("احراز هویت ویندوز مقصد (Windows Trusted Connection)")
        self.chk_dst_trusted.toggled.connect(self._toggle_dst_same_as_source)
        self.txt_dst_user = QLineEdit()
        self.txt_dst_user.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_dst_pass = QLineEdit()
        self.txt_dst_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_dst_pass.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.chk_dst_encrypt = QCheckBox("رمزنگاری ارتباط مقصد (Encrypt=yes)")
        self.chk_dst_trust_cert = QCheckBox("اعتماد به گواهی سرور مقصد (TrustServerCertificate=yes)")
        self.spn_dst_timeout = QSpinBox()
        self.spn_dst_timeout.setRange(3, 120)

        self.txt_dst_schema = QLineEdit()
        self.txt_dst_schema.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_dst_prefix = QLineEdit()
        self.txt_dst_prefix.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_dst_prefix.setPlaceholderText("اختیاری؛ مثلاً Vec_")

        dst_form.addRow("درایور ODBC مقصد:", self.txt_dst_driver)
        dst_form.addRow("آدرس سرور مقصد (Host/IP):", self.txt_dst_server)
        dst_form.addRow("پورت مقصد:", self.spn_dst_port)
        dst_form.addRow("نام پایگاه‌داده مقصد:", self.txt_dst_db)
        dst_form.addRow(self.chk_dst_trusted)
        dst_form.addRow("نام کاربری SQL مقصد:", self.txt_dst_user)
        dst_form.addRow("رمز عبور SQL مقصد:", self.txt_dst_pass)
        dst_form.addRow(self.chk_dst_encrypt)
        dst_form.addRow(self.chk_dst_trust_cert)
        dst_form.addRow("زمان انتظار اتصال مقصد (ثانیه):", self.spn_dst_timeout)
        dst_form.addRow("نام اسکیما جداول برداری (Schema):", self.txt_dst_schema)
        dst_form.addRow("پیشوند جداول برداری (Prefix):", self.txt_dst_prefix)

        dst_btn_row = QHBoxLayout()
        btn_test_dst = QPushButton("تست اتصال مقصد (بررسی VECTOR)")
        btn_test_dst.clicked.connect(self._test_dest_connection)

        btn_create_schema = QPushButton("ایجاد / بررسی جداول برداری مقصد")
        btn_create_schema.setObjectName("BtnResume")
        btn_create_schema.clicked.connect(self._create_dest_tables)

        btn_preview_ddl = QPushButton("مشاهده اسکریپت T-SQL")
        btn_preview_ddl.setObjectName("BtnSecondary")
        btn_preview_ddl.clicked.connect(self._preview_ddl)

        btn_save_cfg = QPushButton("ذخیره تنظیمات")
        btn_save_cfg.setObjectName("BtnSecondary")
        btn_save_cfg.clicked.connect(self._save_config_clicked)

        dst_btn_row.addWidget(btn_test_dst)
        dst_btn_row.addWidget(btn_create_schema)
        dst_btn_row.addWidget(btn_preview_ddl)
        dst_btn_row.addWidget(btn_save_cfg)
        dst_btn_row.addStretch()
        dst_form.addRow(dst_btn_row)
        layout.addWidget(dst_group)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------ Tab 3: Embedding Model & Chunking
    def _build_model_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(10)

        # Embedding Provider Group
        emb_group = QGroupBox("انتخاب مدل امبدینگ آفلاین / شبکه داخلی (مشابه RAG 2025)")
        emb_form = QFormLayout(emb_group)

        self.cmb_provider = QComboBox()
        self.cmb_provider.addItem("Ollama محلی / شبکه داخلی (bge-m3 / nomic-embed-text)", "ollama_local")
        self.cmb_provider.addItem("سرور vLLM اوبونتو — EmbeddingGemma 2 (۷۶۸ / ۵۱۲ / ۲۵۶ / ۱۲۸)", "vllm_embeddinggemma2")
        self.cmb_provider.addItem("پوشه محلی Sentence-Transformers / HuggingFace (آفلاین)", "sentence_transformers_local")
        self.cmb_provider.addItem("سرور محلی OpenAI-Compatible (LM Studio / llama.cpp)", "openai_compat_local")
        self.cmb_provider.addItem("مدل تست آفلاین داخلی (بدون GPU / برای تست)", "offline_test_hash")
        self.cmb_provider.currentIndexChanged.connect(self._on_provider_changed)
        emb_form.addRow("تأمین‌کننده مدل امبدینگ:", self.cmb_provider)

        self.chk_allow_lan = QCheckBox("اجازه اتصال به سرورهای شبکه داخلی آفلاین (LAN / Intranet)")
        emb_form.addRow(self.chk_allow_lan)

        # Ollama
        self.txt_ollama_url = QLineEdit()
        self.txt_ollama_url.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_ollama_model = QLineEdit()
        self.txt_ollama_model.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        emb_form.addRow("آدرس Ollama:", self.txt_ollama_url)
        emb_form.addRow("نام مدل Ollama:", self.txt_ollama_model)

        # vLLM EmbeddingGemma-2
        self.txt_vllm_url = QLineEdit()
        self.txt_vllm_url.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_vllm_model = QLineEdit()
        self.txt_vllm_model.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_vllm_key = QLineEdit()
        self.txt_vllm_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_vllm_key.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.chk_vllm_task_prompts = QCheckBox("استفاده از پیشوند رسمی Task Prompt در EmbeddingGemma 2")
        self.btn_vllm_list_models = QPushButton("بررسی سرور vLLM و لیست مدل‌ها")
        self.btn_vllm_list_models.setObjectName("BtnSecondary")
        self.btn_vllm_list_models.clicked.connect(self._test_vllm_models)
        emb_form.addRow("آدرس سرور vLLM اوبونتو:", self.txt_vllm_url)
        emb_form.addRow("نام مدل vLLM:", self.txt_vllm_model)
        emb_form.addRow("کلید API vLLM (اختیاری):", self.txt_vllm_key)
        emb_form.addRow(self.chk_vllm_task_prompts)
        emb_form.addRow(self.btn_vllm_list_models)

        # Sentence-Transformers local folder
        st_row = QHBoxLayout()
        self.txt_st_dir = QLineEdit()
        self.txt_st_dir.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        btn_browse_st = QPushButton("انتخاب پوشه...")
        btn_browse_st.setObjectName("BtnSecondary")
        btn_browse_st.clicked.connect(self._browse_st_model_dir)
        st_row.addWidget(self.txt_st_dir, stretch=1)
        st_row.addWidget(btn_browse_st)
        self.cmb_st_device = QComboBox()
        self.cmb_st_device.addItems(["auto", "cpu", "cuda"])
        emb_form.addRow("پوشه مدل Sentence-Transformers:", st_row)
        emb_form.addRow("دستگاه پردازش (Device):", self.cmb_st_device)

        # OpenAI-compat local
        self.txt_oai_url = QLineEdit()
        self.txt_oai_url.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.txt_oai_model = QLineEdit()
        self.txt_oai_model.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        emb_form.addRow("آدرس سرور OpenAI-Compatible:", self.txt_oai_url)
        emb_form.addRow("نام مدل OpenAI-Compatible:", self.txt_oai_model)

        # Common vector params
        self.spn_vector_dim = QSpinBox()
        self.spn_vector_dim.setRange(1, SQLSERVER_2025_MAX_FLOAT32_DIM)
        self.spn_batch_size = QSpinBox()
        self.spn_batch_size.setRange(1, 512)
        self.chk_normalize_vec = QCheckBox("نرمال‌سازی L2 بردارها (پیشنهادی برای شباهت کسینوسی)")

        emb_form.addRow("بُعد بردار (Vector Dimension):", self.spn_vector_dim)
        emb_form.addRow("اندازه دسته امبدینگ (Batch Size):", self.spn_batch_size)
        emb_form.addRow(self.chk_normalize_vec)

        probe_row = QHBoxLayout()
        btn_probe_dim = QPushButton("تست مدل و تشخیص خودکار بُعد بردار")
        btn_probe_dim.clicked.connect(self._probe_embedder_dimension)
        btn_save_model = QPushButton("ذخیره تنظیمات")
        btn_save_model.setObjectName("BtnSecondary")
        btn_save_model.clicked.connect(self._save_config_clicked)
        probe_row.addWidget(btn_probe_dim)
        probe_row.addWidget(btn_save_model)
        probe_row.addStretch()
        emb_form.addRow(probe_row)
        layout.addWidget(emb_group)

        # Chunking & Row Formatting Group
        chk_group = QGroupBox("تنظیمات قالب‌بندی رکوردهای SQL، قطعه‌بندی و همگام‌سازی")
        chk_form = QFormLayout(chk_group)

        self.spn_chunk_size = QSpinBox()
        self.spn_chunk_size.setRange(100, 16000)
        self.spn_chunk_overlap = QSpinBox()
        self.spn_chunk_overlap.setRange(0, 4000)
        self.spn_fetch_batch = QSpinBox()
        self.spn_fetch_batch.setRange(50, 10000)

        self.chk_norm_persian = QCheckBox("نرمال‌سازی حروف فارسی/عربی (یکسان‌سازی ی و ک)")
        self.chk_col_labels = QCheckBox("درج نام ستون قبل از مقدار (ColumnName: Value)")
        self.chk_tbl_header = QCheckBox("درج نام جدول و کلید رکورد در ابتدای متن")
        self.chk_skip_empty = QCheckBox("نادیده گرفتن رکوردهایی که تمام ستون‌های انتخابی آن‌ها خالی است")
        self.chk_mark_deleted = QCheckBox("پاک‌سازی بردار رکوردهایی که از جدول منبع حذف شده‌اند")

        chk_form.addRow("اندازه قطعه (کاراکتر):", self.spn_chunk_size)
        chk_form.addRow("هم‌پوشانی قطعات (کاراکتر):", self.spn_chunk_overlap)
        chk_form.addRow("تعداد واکشی رکورد از SQL در هر دسته:", self.spn_fetch_batch)
        chk_form.addRow(self.chk_norm_persian)
        chk_form.addRow(self.chk_col_labels)
        chk_form.addRow(self.chk_tbl_header)
        chk_form.addRow(self.chk_skip_empty)
        chk_form.addRow(self.chk_mark_deleted)
        layout.addWidget(chk_group)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------ Tab 4: Vector Search Preview
    def _build_search_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        search_row = QHBoxLayout()
        self.txt_search_query = QLineEdit()
        self.txt_search_query.setPlaceholderText("متن جستجوی معنایی را وارد کنید...")
        self.txt_search_query.returnPressed.connect(self._run_vector_search)

        self.txt_search_table_filter = QLineEdit()
        self.txt_search_table_filter.setPlaceholderText("فیلتر نام جدول (اختیاری)")
        self.txt_search_table_filter.setMaximumWidth(200)

        self.spn_search_topk = QSpinBox()
        self.spn_search_topk.setRange(1, 100)
        self.spn_search_topk.setValue(10)

        self.btn_search = QPushButton("🔍 جستجوی برداری")
        self.btn_search.clicked.connect(self._run_vector_search)

        search_row.addWidget(self.txt_search_query, stretch=3)
        search_row.addWidget(self.txt_search_table_filter, stretch=1)
        search_row.addWidget(QLabel("تعداد نتایج:"))
        search_row.addWidget(self.spn_search_topk)
        search_row.addWidget(self.btn_search)
        layout.addLayout(search_row)

        self.tbl_search_results = QTableWidget(0, 6)
        self.tbl_search_results.setHorizontalHeaderLabels(
            ["جدول", "کلید رکورد", "شباهت (%)", "فاصله کسینوسی", "ستون‌ها", "پیش‌نمایش متن"]
        )
        self.tbl_search_results.setAlternatingRowColors(True)
        self.tbl_search_results.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        s_hdr = self.tbl_search_results.horizontalHeader()
        s_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.tbl_search_results.currentCellChanged.connect(self._on_search_result_selected)
        layout.addWidget(self.tbl_search_results, stretch=3)

        self.txt_search_detail = QTextEdit()
        self.txt_search_detail.setReadOnly(True)
        self.txt_search_detail.setMaximumHeight(180)
        layout.addWidget(self.txt_search_detail, stretch=1)

        return tab

    # ------------------------------------------------------------------ Tab 5: Logs
    def _build_logs_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(6)

        btn_row = QHBoxLayout()
        btn_clear_log = QPushButton("پاک‌سازی گزارش")
        btn_clear_log.setObjectName("BtnSecondary")
        btn_clear_log.clicked.connect(lambda: self.txt_logs.clear())
        btn_export_log = QPushButton("ذخیره فایل گزارش...")
        btn_export_log.setObjectName("BtnSecondary")
        btn_export_log.clicked.connect(self._export_logs)
        btn_row.addWidget(btn_clear_log)
        btn_row.addWidget(btn_export_log)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        layout.addWidget(self.txt_logs, stretch=1)
        return tab

    # ------------------------------------------------------------------ Config Sync
    def _load_config_into_ui(self) -> None:
        src = self.config.source_sql
        self.chk_src_sqlite.setChecked(src.use_sqlite_local_test)
        self.txt_src_sqlite_path.setText(src.sqlite_db_path)
        self.txt_src_driver.setText(src.driver)
        self.txt_src_server.setText(src.server)
        self.spn_src_port.setValue(int(src.port))
        self.txt_src_db.setText(src.database)
        self.chk_src_trusted.setChecked(src.trusted_connection)
        self.txt_src_user.setText(src.username)
        self.txt_src_pass.setText(src.password)
        self.chk_src_encrypt.setChecked(src.encrypt)
        self.chk_src_trust_cert.setChecked(src.trust_server_certificate)
        self.spn_src_timeout.setValue(int(src.connection_timeout))

        dst = self.config.dest_sql
        self.chk_dst_same_as_src.setChecked(dst.same_as_source)
        self.chk_dst_sqlite.setChecked(dst.use_sqlite_local_test)
        self.txt_dst_sqlite_path.setText(dst.sqlite_db_path)
        self.txt_dst_driver.setText(dst.driver)
        self.txt_dst_server.setText(dst.server)
        self.spn_dst_port.setValue(int(dst.port))
        self.txt_dst_db.setText(dst.database)
        self.chk_dst_trusted.setChecked(dst.trusted_connection)
        self.txt_dst_user.setText(dst.username)
        self.txt_dst_pass.setText(dst.password)
        self.chk_dst_encrypt.setChecked(dst.encrypt)
        self.chk_dst_trust_cert.setChecked(dst.trust_server_certificate)
        self.spn_dst_timeout.setValue(int(dst.connection_timeout))
        self.txt_dst_schema.setText(dst.schema_name)
        self.txt_dst_prefix.setText(dst.table_prefix)

        emb = self.config.embedding
        idx = self.cmb_provider.findData(emb.provider)
        if idx >= 0:
            self.cmb_provider.setCurrentIndex(idx)
        self.chk_allow_lan.setChecked(emb.allow_lan_endpoints)
        self.txt_ollama_url.setText(emb.ollama_base_url)
        self.txt_ollama_model.setText(emb.ollama_model)
        self.txt_vllm_url.setText(emb.vllm_base_url)
        self.txt_vllm_model.setText(emb.vllm_model)
        self.txt_vllm_key.setText(emb.vllm_api_key)
        self.chk_vllm_task_prompts.setChecked(emb.vllm_use_task_prompts)
        self.txt_st_dir.setText(emb.st_model_dir)
        dev_idx = self.cmb_st_device.findText(emb.st_device)
        if dev_idx >= 0:
            self.cmb_st_device.setCurrentIndex(dev_idx)
        self.txt_oai_url.setText(emb.openai_compat_url)
        self.txt_oai_model.setText(emb.openai_compat_model)
        self.spn_vector_dim.setValue(int(emb.vector_dim))
        self.spn_batch_size.setValue(int(emb.batch_size))
        self.chk_normalize_vec.setChecked(emb.normalize_vectors)

        chk = self.config.chunking
        self.spn_chunk_size.setValue(int(chk.chunk_size))
        self.spn_chunk_overlap.setValue(int(chk.chunk_overlap))
        self.spn_fetch_batch.setValue(int(chk.fetch_batch_size))
        self.chk_norm_persian.setChecked(chk.normalize_persian)
        self.chk_col_labels.setChecked(chk.include_column_labels)
        self.chk_tbl_header.setChecked(chk.include_table_header)
        self.chk_skip_empty.setChecked(chk.skip_empty_rows)
        self.chk_mark_deleted.setChecked(chk.mark_deleted_rows)

        self._toggle_src_sqlite_mode()
        self._toggle_src_auth_fields()
        self._toggle_dst_same_as_source()
        self._on_provider_changed()

        # Populate saved table selections in table list if already configured
        if self.config.table_selections and not self._discovered_tables:
            self._discovered_tables = [
                TableMetadata(
                    schema_name=s.schema_name,
                    table_name=s.table_name,
                    primary_key_columns=list(s.key_columns),
                )
                for s in self.config.table_selections
                if s.table_name
            ]
            self._render_tables_table()

    def _collect_config_from_ui(self) -> AppConfig:
        src = self.config.source_sql
        src.use_sqlite_local_test = self.chk_src_sqlite.isChecked()
        src.sqlite_db_path = self.txt_src_sqlite_path.text().strip()
        src.driver = self.txt_src_driver.text().strip()
        src.server = self.txt_src_server.text().strip()
        src.port = int(self.spn_src_port.value())
        src.database = self.txt_src_db.text().strip()
        src.trusted_connection = self.chk_src_trusted.isChecked()
        src.username = self.txt_src_user.text().strip()
        src.password = self.txt_src_pass.text()
        src.encrypt = self.chk_src_encrypt.isChecked()
        src.trust_server_certificate = self.chk_src_trust_cert.isChecked()
        src.connection_timeout = int(self.spn_src_timeout.value())

        dst = self.config.dest_sql
        dst.same_as_source = self.chk_dst_same_as_src.isChecked()
        dst.use_sqlite_local_test = self.chk_dst_sqlite.isChecked()
        dst.sqlite_db_path = self.txt_dst_sqlite_path.text().strip()
        dst.driver = self.txt_dst_driver.text().strip()
        dst.server = self.txt_dst_server.text().strip()
        dst.port = int(self.spn_dst_port.value())
        dst.database = self.txt_dst_db.text().strip()
        dst.trusted_connection = self.chk_dst_trusted.isChecked()
        dst.username = self.txt_dst_user.text().strip()
        dst.password = self.txt_dst_pass.text()
        dst.encrypt = self.chk_dst_encrypt.isChecked()
        dst.trust_server_certificate = self.chk_dst_trust_cert.isChecked()
        dst.connection_timeout = int(self.spn_dst_timeout.value())
        dst.schema_name = self.txt_dst_schema.text().strip() or "dbo"
        dst.table_prefix = self.txt_dst_prefix.text().strip()

        emb = self.config.embedding
        emb.provider = str(self.cmb_provider.currentData())
        emb.allow_lan_endpoints = self.chk_allow_lan.isChecked()
        emb.ollama_base_url = self.txt_ollama_url.text().strip()
        emb.ollama_model = self.txt_ollama_model.text().strip()
        emb.vllm_base_url = self.txt_vllm_url.text().strip()
        emb.vllm_model = self.txt_vllm_model.text().strip()
        emb.vllm_api_key = self.txt_vllm_key.text()
        emb.vllm_use_task_prompts = self.chk_vllm_task_prompts.isChecked()
        emb.st_model_dir = self.txt_st_dir.text().strip()
        emb.st_device = self.cmb_st_device.currentText()
        emb.openai_compat_url = self.txt_oai_url.text().strip()
        emb.openai_compat_model = self.txt_oai_model.text().strip()
        emb.vector_dim = int(self.spn_vector_dim.value())
        emb.batch_size = int(self.spn_batch_size.value())
        emb.normalize_vectors = self.chk_normalize_vec.isChecked()

        chk = self.config.chunking
        chk.chunk_size = int(self.spn_chunk_size.value())
        chk.chunk_overlap = int(self.spn_chunk_overlap.value())
        chk.fetch_batch_size = int(self.spn_fetch_batch.value())
        chk.normalize_persian = self.chk_norm_persian.isChecked()
        chk.include_column_labels = self.chk_col_labels.isChecked()
        chk.include_table_header = self.chk_tbl_header.isChecked()
        chk.skip_empty_rows = self.chk_skip_empty.isChecked()
        chk.mark_deleted_rows = self.chk_mark_deleted.isChecked()

        self.config.table_selections = [
            sel for sel in self._selections_map.values() if sel.table_name.strip()
        ]
        return self.config

    # ------------------------------------------------------------------ UI Toggles
    def _toggle_src_sqlite_mode(self) -> None:
        is_sqlite = self.chk_src_sqlite.isChecked()
        self.txt_src_sqlite_path.setEnabled(is_sqlite)
        for w in (
            self.txt_src_driver,
            self.txt_src_server,
            self.spn_src_port,
            self.txt_src_db,
            self.chk_src_trusted,
            self.chk_src_encrypt,
            self.chk_src_trust_cert,
            self.spn_src_timeout,
        ):
            w.setEnabled(not is_sqlite)
        self._toggle_src_auth_fields()

    def _toggle_src_auth_fields(self) -> None:
        enable_sql_login = not self.chk_src_sqlite.isChecked() and not self.chk_src_trusted.isChecked()
        self.txt_src_user.setEnabled(enable_sql_login)
        self.txt_src_pass.setEnabled(enable_sql_login)

    def _toggle_dst_same_as_source(self) -> None:
        same = self.chk_dst_same_as_src.isChecked()
        is_sqlite = self.chk_dst_sqlite.isChecked()
        self.chk_dst_sqlite.setEnabled(not same)
        self.txt_dst_sqlite_path.setEnabled(is_sqlite or (same and self.chk_src_sqlite.isChecked()))
        sql_enabled = not same and not is_sqlite
        for w in (
            self.txt_dst_driver,
            self.txt_dst_server,
            self.spn_dst_port,
            self.txt_dst_db,
            self.chk_dst_trusted,
            self.chk_dst_encrypt,
            self.chk_dst_trust_cert,
            self.spn_dst_timeout,
        ):
            w.setEnabled(sql_enabled)
        login_enabled = sql_enabled and not self.chk_dst_trusted.isChecked()
        self.txt_dst_user.setEnabled(login_enabled)
        self.txt_dst_pass.setEnabled(login_enabled)

    def _on_provider_changed(self) -> None:
        prov = str(self.cmb_provider.currentData())
        self.txt_ollama_url.setEnabled(prov == "ollama_local")
        self.txt_ollama_model.setEnabled(prov == "ollama_local")

        is_vllm = prov == "vllm_embeddinggemma2"
        self.txt_vllm_url.setEnabled(is_vllm)
        self.txt_vllm_model.setEnabled(is_vllm)
        self.txt_vllm_key.setEnabled(is_vllm)
        self.chk_vllm_task_prompts.setEnabled(is_vllm)
        self.btn_vllm_list_models.setEnabled(is_vllm)

        is_st = prov == "sentence_transformers_local"
        self.txt_st_dir.setEnabled(is_st)
        self.cmb_st_device.setEnabled(is_st)

        is_oai = prov == "openai_compat_local"
        self.txt_oai_url.setEnabled(is_oai)
        self.txt_oai_model.setEnabled(is_oai)

    # ------------------------------------------------------------------ Source Tables & Columns Discovery
    def _load_source_tables(self) -> None:
        cfg = self._collect_config_from_ui()
        reader = create_source_reader(cfg.source_sql)
        try:
            tables = reader.list_tables(include_views=self.chk_include_views.isChecked())
            self._discovered_tables = tables
            self._columns_cache.clear()
            for tbl in tables:
                if tbl.full_name not in self._selections_map:
                    self._selections_map[tbl.full_name] = TableSelectionConfig(
                        schema_name=tbl.schema_name,
                        table_name=tbl.table_name,
                        key_columns=list(tbl.primary_key_columns),
                        selected_columns=[],
                        enabled=False,
                    )
                else:
                    sel = self._selections_map[tbl.full_name]
                    if not sel.key_columns and tbl.primary_key_columns:
                        sel.key_columns = list(tbl.primary_key_columns)

            self._render_tables_table()
            self._append_log("INFO", f"تعداد {len(tables)} جدول از سیکوئل‌سرور منبع بارگذاری شد.")
            self.statusBar().showMessage(f"{len(tables)} جدول از منبع بارگذاری شد.")
            self.tabs.setCurrentIndex(0)
        except Exception as exc:
            self._append_log("ERROR", f"خطا در بارگذاری جداول منبع: {exc}")
            QMessageBox.critical(self, "خطا در بارگذاری جداول", str(exc))
        finally:
            reader.close()

    def _render_tables_table(self) -> None:
        self._updating_tables_ui = True
        try:
            filter_txt = self.txt_table_filter.text().strip().lower()
            visible = [
                t for t in self._discovered_tables
                if not filter_txt or filter_txt in t.full_name.lower()
            ]
            self.tbl_source_tables.setRowCount(len(visible))
            for r_idx, tbl in enumerate(visible):
                sel = self._selections_map.get(tbl.full_name)
                enabled = sel.enabled if sel else False
                sel_cols_cnt = len(sel.selected_columns) if sel else 0

                item_name = QTableWidgetItem(tbl.full_name)
                item_name.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                item_name.setCheckState(
                    Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked
                )
                item_name.setData(Qt.ItemDataRole.UserRole, tbl.full_name)

                item_cnt = QTableWidgetItem(f"{tbl.approx_row_count:,}")
                item_cnt.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

                pk_text = ", ".join(sel.key_columns if sel and sel.key_columns else tbl.primary_key_columns) or "—"
                item_pk = QTableWidgetItem(pk_text)
                item_pk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

                item_cols = QTableWidgetItem(f"{sel_cols_cnt} ستون")
                item_cols.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

                self.tbl_source_tables.setItem(r_idx, 0, item_name)
                self.tbl_source_tables.setItem(r_idx, 1, item_cnt)
                self.tbl_source_tables.setItem(r_idx, 2, item_pk)
                self.tbl_source_tables.setItem(r_idx, 3, item_cols)
        finally:
            self._updating_tables_ui = False
        self._update_tables_summary_label()

    def _filter_tables_list(self) -> None:
        self._render_tables_table()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_tables_ui or item.column() != 0:
            return
        full_name = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not full_name:
            return
        checked = item.checkState() == Qt.CheckState.Checked
        sel = self._selections_map.get(full_name)
        if sel is None:
            parts = full_name.split(".", 1)
            sch, tbl = (parts[0], parts[1]) if len(parts) == 2 else ("dbo", full_name)
            sel = TableSelectionConfig(schema_name=sch, table_name=tbl, enabled=checked)
            self._selections_map[full_name] = sel
        else:
            sel.enabled = checked

        # If checked and no columns selected yet, auto-load columns and select text/non-PK columns
        if checked and not sel.selected_columns:
            cols = self._ensure_columns_loaded(sel.schema_name, sel.table_name)
            if cols:
                text_cols = [c.column_name for c in cols if c.data_type.lower() in TEXT_SQL_TYPES]
                sel.selected_columns = text_cols or [c.column_name for c in cols]
                if not sel.key_columns:
                    sel.key_columns = [c.column_name for c in cols if c.is_primary_key]
                self._refresh_table_row_counts_cell(item.row(), sel)
                if self._active_table_key == full_name:
                    self._render_columns_for_table(full_name)

        self._update_tables_summary_label()

    def _on_table_row_selected(self, current_row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if current_row < 0:
            return
        item = self.tbl_source_tables.item(current_row, 0)
        if item is None:
            return
        full_name = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not full_name:
            return
        self._active_table_key = full_name
        sel = self._selections_map.get(full_name)
        if sel:
            self._ensure_columns_loaded(sel.schema_name, sel.table_name)
            self._render_columns_for_table(full_name)

    def _ensure_columns_loaded(self, schema_name: str, table_name: str) -> list[ColumnMetadata]:
        key = f"{schema_name}.{table_name}" if schema_name else table_name
        if key in self._columns_cache:
            return self._columns_cache[key]
        cfg = self._collect_config_from_ui()
        reader = create_source_reader(cfg.source_sql)
        try:
            cols = reader.list_columns(schema_name, table_name)
            self._columns_cache[key] = cols
            return cols
        except Exception as exc:
            self._append_log("ERROR", f"خطا در خواندن ستون‌های جدول {key}: {exc}")
            return []
        finally:
            reader.close()

    def _render_columns_for_table(self, full_name: str) -> None:
        self._updating_columns_ui = True
        try:
            sel = self._selections_map.get(full_name)
            cols = self._columns_cache.get(full_name, [])
            self.lbl_active_table.setText(f"جدول انتخاب‌شده: {full_name} ({len(cols)} ستون)")
            self.txt_table_where.setText(sel.where_clause if sel else "")

            selected_set = set(sel.selected_columns) if sel else set()
            key_set = set(sel.key_columns) if sel else set()

            self.tbl_source_columns.setRowCount(len(cols))
            for r_idx, col in enumerate(cols):
                chk_embed = QTableWidgetItem("")
                chk_embed.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                chk_embed.setCheckState(
                    Qt.CheckState.Checked
                    if col.column_name in selected_set
                    else Qt.CheckState.Unchecked
                )
                chk_embed.setData(Qt.ItemDataRole.UserRole, col.column_name)

                name_lbl = f"{col.column_name} (PK)" if col.is_primary_key else col.column_name
                item_name = QTableWidgetItem(name_lbl)
                item_name.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

                dtype_str = col.data_type
                if col.max_length is not None and col.max_length > 0:
                    dtype_str = f"{dtype_str}({col.max_length})"
                item_type = QTableWidgetItem(dtype_str)
                item_type.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)

                chk_key = QTableWidgetItem("")
                chk_key.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                chk_key.setCheckState(
                    Qt.CheckState.Checked if col.column_name in key_set else Qt.CheckState.Unchecked
                )
                chk_key.setData(Qt.ItemDataRole.UserRole, col.column_name)

                self.tbl_source_columns.setItem(r_idx, 0, chk_embed)
                self.tbl_source_columns.setItem(r_idx, 1, item_name)
                self.tbl_source_columns.setItem(r_idx, 2, item_type)
                self.tbl_source_columns.setItem(r_idx, 3, chk_key)
        finally:
            self._updating_columns_ui = False

    def _on_column_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_columns_ui or not self._active_table_key:
            return
        sel = self._selections_map.get(self._active_table_key)
        if sel is None:
            return
        col_name = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not col_name:
            return

        checked = item.checkState() == Qt.CheckState.Checked
        if item.column() == 0:
            if checked and col_name not in sel.selected_columns:
                sel.selected_columns.append(col_name)
                sel.enabled = True
            elif not checked and col_name in sel.selected_columns:
                sel.selected_columns.remove(col_name)
        elif item.column() == 3:
            if checked and col_name not in sel.key_columns:
                sel.key_columns.append(col_name)
            elif not checked and col_name in sel.key_columns:
                sel.key_columns.remove(col_name)

        self._sync_table_row_in_ui(self._active_table_key, sel)
        self._update_tables_summary_label()

    def _on_where_clause_changed(self) -> None:
        if not self._active_table_key:
            return
        sel = self._selections_map.get(self._active_table_key)
        if sel:
            sel.where_clause = self.txt_table_where.text().strip()

    def _select_columns_preset(self, mode: str) -> None:
        if not self._active_table_key:
            return
        sel = self._selections_map.get(self._active_table_key)
        cols = self._columns_cache.get(self._active_table_key, [])
        if not sel or not cols:
            return
        if mode == "all":
            sel.selected_columns = [c.column_name for c in cols]
            sel.enabled = True
        elif mode == "text":
            sel.selected_columns = [
                c.column_name for c in cols if c.data_type.lower() in TEXT_SQL_TYPES
            ]
            if sel.selected_columns:
                sel.enabled = True
        else:
            sel.selected_columns = []
        self._render_columns_for_table(self._active_table_key)
        self._sync_table_row_in_ui(self._active_table_key, sel)
        self._update_tables_summary_label()

    def _toggle_all_tables(self, enable: bool) -> None:
        for r in range(self.tbl_source_tables.rowCount()):
            item = self.tbl_source_tables.item(r, 0)
            if item is not None:
                item.setCheckState(Qt.CheckState.Checked if enable else Qt.CheckState.Unchecked)

    def _sync_table_row_in_ui(self, full_name: str, sel: TableSelectionConfig) -> None:
        self._updating_tables_ui = True
        try:
            for r in range(self.tbl_source_tables.rowCount()):
                item = self.tbl_source_tables.item(r, 0)
                if item and item.data(Qt.ItemDataRole.UserRole) == full_name:
                    item.setCheckState(
                        Qt.CheckState.Checked if sel.enabled else Qt.CheckState.Unchecked
                    )
                    self._refresh_table_row_counts_cell(r, sel)
                    break
        finally:
            self._updating_tables_ui = False

    def _refresh_table_row_counts_cell(self, row: int, sel: TableSelectionConfig) -> None:
        pk_item = self.tbl_source_tables.item(row, 2)
        if pk_item:
            pk_item.setText(", ".join(sel.key_columns) or "—")
        cnt_item = self.tbl_source_tables.item(row, 3)
        if cnt_item:
            cnt_item.setText(f"{len(sel.selected_columns)} ستون")

    def _update_tables_summary_label(self) -> None:
        active = [
            s for s in self._selections_map.values() if s.enabled and len(s.selected_columns) > 0
        ]
        total_cols = sum(len(s.selected_columns) for s in active)
        self.lbl_tables_summary.setText(
            f"{len(active)} جدول انتخاب شده ({total_cols} ستون برای امبد)"
        )

    # ------------------------------------------------------------------ Connection & Schema Actions
    def _browse_src_sqlite(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "انتخاب فایل SQLite منبع", "", "SQLite (*.sqlite3 *.db *.sqlite);;All (*)"
        )
        if path:
            self.txt_src_sqlite_path.setText(path)

    def _browse_st_model_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "انتخاب پوشه محلی مدل Sentence-Transformers")
        if folder:
            self.txt_st_dir.setText(folder)

    def _test_source_connection(self) -> None:
        cfg = self._collect_config_from_ui()
        reader = create_source_reader(cfg.source_sql)
        try:
            ok, msg = reader.test_connection()
            self._append_log("INFO" if ok else "ERROR", msg)
            if ok:
                QMessageBox.information(self, "تست اتصال منبع", msg)
            else:
                QMessageBox.warning(self, "خطا در اتصال منبع", msg)
        finally:
            reader.close()

    def _test_dest_connection(self) -> None:
        cfg = self._collect_config_from_ui()
        repo = create_repository(cfg.effective_dest_sql(), vector_dim=int(cfg.embedding.vector_dim))
        try:
            ok, msg = repo.test_connection()
            self._append_log("INFO" if ok else "ERROR", msg)
            if ok:
                QMessageBox.information(self, "تست اتصال مقصد", msg)
            else:
                QMessageBox.warning(self, "خطا در اتصال مقصد", msg)
        finally:
            repo.close()

    def _create_dest_tables(self) -> None:
        cfg = self._collect_config_from_ui()
        try:
            cfg.embedding.validate()
            repo = create_repository(cfg.effective_dest_sql(), vector_dim=int(cfg.embedding.vector_dim))
            try:
                repo.ensure_schema(vector_dim=int(cfg.embedding.vector_dim))
                msg = (
                    f"جداول برداری مقصد (SqlVectorRuns، SqlRowVectors، SqlRowChunks، "
                    f"v_SearchableSqlVectors، sp_SearchSqlVectors) با بُعد VECTOR({cfg.embedding.vector_dim}) "
                    "با موفقیت ایجاد یا بررسی شدند."
                )
                self._append_log("INFO", msg)
                QMessageBox.information(self, "ایجاد جداول برداری مقصد", msg)
            finally:
                repo.close()
        except Exception as exc:
            self._append_log("ERROR", f"خطا در ایجاد جداول مقصد: {exc}")
            QMessageBox.critical(self, "خطا در ایجاد جداول", str(exc))

    def _preview_ddl(self) -> None:
        cfg = self._collect_config_from_ui()
        try:
            cfg.embedding.validate()
            repo = SqlServer2025Repository(
                config=cfg.effective_dest_sql(),
                vector_dim=int(cfg.embedding.vector_dim),
            )
            ddl = repo.generate_ddl_script()
            dlg = SqlPreviewDialog(ddl, parent=self)
            dlg.exec()
        except Exception as exc:
            QMessageBox.warning(self, "خطا در تولید اسکریپت T-SQL", str(exc))

    def _test_vllm_models(self) -> None:
        cfg = self._collect_config_from_ui()
        try:
            emb = VllmEmbeddingGemma2Embedder(
                base_url=cfg.embedding.vllm_base_url,
                model=cfg.embedding.vllm_model,
                api_key=cfg.embedding.vllm_api_key,
                expected_dim=None,
                allow_lan=True,
            )
            models = emb.list_served_models()
            msg = "مدل‌های فعال روی سرور vLLM:\n" + ("\n".join(models) if models else "مدلی یافت نشد.")
            self._append_log("INFO", msg)
            QMessageBox.information(self, "سرور vLLM اوبونتو", msg)
        except Exception as exc:
            self._append_log("ERROR", f"خطا در بررسی سرور vLLM: {exc}")
            QMessageBox.warning(self, "خطا در اتصال به vLLM", str(exc))

    def _probe_embedder_dimension(self) -> None:
        cfg = self._collect_config_from_ui()
        try:
            embedder = create_text_embedder(cfg.embedding, enforce_expected_dim=False)
            dim = embedder.probe_dimension()
            self.spn_vector_dim.setValue(dim)
            msg = f"تست مدل موفق بود! بُعد بردار تشخیص‌داده‌شده: {dim} (مدل: {embedder.model_name})"
            self._append_log("INFO", msg)
            QMessageBox.information(self, "تشخیص بُعد بردار", msg)
        except Exception as exc:
            self._append_log("ERROR", f"خطا در تست مدل امبدینگ: {exc}")
            QMessageBox.warning(self, "خطا در تست مدل", str(exc))

    def _save_config_clicked(self) -> None:
        cfg = self._collect_config_from_ui()
        cfg.save(self.config_path)
        self._append_log("INFO", f"تنظیمات در {self.config_path} ذخیره شد.")
        self.statusBar().showMessage("تنظیمات ذخیره شد.", 4000)

    # ------------------------------------------------------------------ Pipeline Controls
    def _set_running_ui_state(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_resume.setEnabled(not running)
        self.btn_smart_restart.setEnabled(not running)
        self.btn_retry_failed.setEnabled(not running)
        self.btn_force_rebuild.setEnabled(not running)
        self.btn_banner_resume.setEnabled(not running)
        self.btn_load_tables.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_stop.setEnabled(running)

    def _confirm_force_rebuild(self) -> None:
        reply = QMessageBox.question(
            self,
            "تأیید بازسازی کامل",
            "در حالت بازسازی کامل، تمام بردارهای قبلی جداول انتخاب‌شده حذف و از نو تولید می‌شوند. ادامه می‌دهید؟",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._start_pipeline(RunMode.FORCE_REBUILD)

    def _start_pipeline(self, mode: RunMode) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        cfg = self._collect_config_from_ui()
        if not cfg.active_table_selections():
            QMessageBox.warning(
                self,
                "جدول یا ستون انتخاب نشده",
                "لطفاً ابتدا جداول منبع را بارگذاری کرده و حداقل یک جدول و یک ستون برای امبد انتخاب کنید.",
            )
            return

        cfg.save(self.config_path)
        self._progress_row_index.clear()
        self.tbl_progress.setRowCount(0)
        self.progress_bar.setValue(0)
        self._set_running_ui_state(True)

        self._worker = VectorizationWorker(config=cfg, mode=mode)
        self._worker.stats_updated.connect(self._on_stats_updated)
        self._worker.table_updated.connect(self._on_table_progress_updated)
        self._worker.log_emitted.connect(self._append_log)
        self._worker.finished_with_stats.connect(self._on_pipeline_finished)
        self._worker.failed_with_error.connect(self._on_pipeline_failed)
        self._worker.start()

    def _pause_pipeline(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_pause()
            self.btn_pause.setEnabled(False)

    def _stop_pipeline(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.btn_stop.setEnabled(False)

    def _on_stats_updated(self, stats: PipelineStats) -> None:
        self.kpi_total_rows.setText(f"{stats.total_rows:,}")
        self.kpi_processed.setText(f"{stats.processed_rows:,}")
        self.kpi_changed.setText(f"{stats.changed_rows:,}")
        self.kpi_skipped.setText(f"{stats.skipped_rows:,}")
        self.kpi_failed.setText(f"{stats.failed_rows:,}")
        self.kpi_chunks.setText(f"{stats.total_chunks_embedded:,}")
        self.kpi_speed.setText(f"{stats.chunks_per_second:.1f}")

        done = stats.processed_rows + stats.skipped_rows + stats.failed_rows
        pct = int((done / stats.total_rows) * 100) if stats.total_rows > 0 else 0
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.lbl_current_op.setText(stats.message)

    def _on_table_progress_updated(self, event: TableProgressEvent) -> None:
        row = self._progress_row_index.get(event.table_full_name)
        if row is None:
            row = self.tbl_progress.rowCount()
            self.tbl_progress.insertRow(row)
            self._progress_row_index[event.table_full_name] = row

        status_lbl, color_hex = STATUS_FA_MAP.get(event.status, (event.status, "#1E293B"))
        done = event.processed_rows + event.skipped_rows + event.failed_rows
        progress_str = f"{done:,} / {event.total_rows:,}"

        values = [
            event.table_full_name,
            event.selected_columns,
            event.key_columns,
            status_lbl,
            progress_str,
            f"{event.changed_rows:,}",
            f"{event.skipped_rows:,}",
            event.message,
        ]
        for col_idx, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            if col_idx == 3:
                item.setForeground(QColor(color_hex))
            self.tbl_progress.setItem(row, col_idx, item)

    def _on_pipeline_finished(self, stats: PipelineStats) -> None:
        self._set_running_ui_state(False)
        self._on_stats_updated(stats)
        self._refresh_checkpoint_banner()
        self.statusBar().showMessage(stats.message)

    def _on_pipeline_failed(self, err_msg: str) -> None:
        self._set_running_ui_state(False)
        self._refresh_checkpoint_banner()
        QMessageBox.critical(self, "خطا در پردازش", err_msg)

    def _refresh_checkpoint_banner(self) -> None:
        try:
            cp_mgr = LocalCheckpointManager(self.config.checkpoint_db_path)
            cp = cp_mgr.load_checkpoint()
        except Exception:
            cp = None

        if cp and cp.get("status") in (RunStatus.PAUSED.value, RunStatus.RUNNING.value):
            self.lbl_resume_banner.setText(
                f"جلسه ناتمام یافت شد (آخرین جدول: {cp.get('last_table') or '—'} | "
                f"کلید: {cp.get('last_row_key') or '—'} | "
                f"پردازش‌شده: {cp.get('processed_rows', 0)} از {cp.get('total_rows', 0)})"
            )
            self.resume_banner.setVisible(True)
        else:
            self.resume_banner.setVisible(False)

    # ------------------------------------------------------------------ Vector Search
    def _run_vector_search(self) -> None:
        query = self.txt_search_query.text().strip()
        if not query:
            return
        cfg = self._collect_config_from_ui()
        self.btn_search.setEnabled(False)
        self._search_worker = SearchWorker(
            config=cfg,
            query_text=query,
            top_k=int(self.spn_search_topk.value()),
            source_table=self.txt_search_table_filter.text().strip() or None,
        )
        self._search_worker.results_ready.connect(self._on_search_results)
        self._search_worker.failed_with_error.connect(self._on_search_failed)
        self._search_worker.start()

    def _on_search_results(self, results: list[SearchResult]) -> None:
        self.btn_search.setEnabled(True)
        self._search_results_cache = results
        self.tbl_search_results.setRowCount(len(results))
        for r_idx, res in enumerate(results):
            sim_pct = max(0.0, min(100.0, res.similarity_score * 100.0))
            preview = res.content_text.replace("\n", " ")[:160]
            vals = [
                f"{res.source_schema}.{res.source_table}",
                res.row_key,
                f"{sim_pct:.1f}%",
                f"{res.cosine_distance:.4f}",
                res.column_names,
                preview,
            ]
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.tbl_search_results.setItem(r_idx, c_idx, item)

    def _on_search_failed(self, err: str) -> None:
        self.btn_search.setEnabled(True)
        QMessageBox.warning(self, "خطا در جستجوی برداری", err)

    def _on_search_result_selected(self, row: int, _col: int, _pr: int, _pc: int) -> None:
        if 0 <= row < len(self._search_results_cache):
            res = self._search_results_cache[row]
            self.txt_search_detail.setPlainText(
                f"جدول: {res.source_schema}.{res.source_table} | کلید: {res.row_key} | "
                f"قطعه: {res.chunk_index} | شباهت: {res.similarity_score * 100:.2f}%\n"
                f"ستون‌ها: {res.column_names}\n"
                f"{'-' * 60}\n{res.content_text}"
            )

    # ------------------------------------------------------------------ Logs & Close
    def _append_log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_logs.appendPlainText(f"[{ts}] [{level}] {message}")

    def _export_logs(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "ذخیره فایل گزارش", "sql_rag_2025_log.txt", "Text (*.txt)")
        if path:
            Path(path).write_text(self.txt_logs.toPlainText(), encoding="utf-8")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_pause()
            self._worker.wait(5000)
        try:
            self._collect_config_from_ui().save(self.config_path)
        except Exception:
            pass
        event.accept()
