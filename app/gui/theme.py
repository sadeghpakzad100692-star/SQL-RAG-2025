"""Modern clean enterprise stylesheet for the Persian RTL PySide6 desktop app."""

from __future__ import annotations

APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #F4F7FA;
    color: #1E293B;
    font-family: "Vazirmatn", "IRANSans", "Segoe UI", "Tahoma", "DejaVu Sans", sans-serif;
    font-size: 10pt;
}

QFrame#OfflineBanner {
    background-color: #0F172A;
    border-radius: 8px;
    padding: 8px 14px;
}

QLabel#OfflineBannerTitle {
    color: #F8FAFC;
    font-size: 12pt;
    font-weight: 700;
}

QLabel#OfflineBadge {
    background-color: #059669;
    color: #FFFFFF;
    border-radius: 10px;
    padding: 4px 10px;
    font-weight: 700;
    font-size: 9pt;
}

QFrame#ResumeBanner {
    background-color: #FEF3C7;
    border: 1px solid #F59E0B;
    border-radius: 8px;
    padding: 8px 12px;
}

QLabel#ResumeBannerText {
    color: #92400E;
    font-weight: 600;
}

QTabWidget::pane {
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    background: #FFFFFF;
    padding: 8px;
}

QTabBar::tab {
    background: #E2E8F0;
    color: #334155;
    padding: 9px 18px;
    margin-left: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-bottom: 2px solid #2563EB;
}

QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px;
    font-weight: 700;
    color: #1E293B;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top right;
    padding: 0 8px;
    color: #1D4ED8;
}

QFrame.KpiCard {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 10px;
}

QLabel.KpiTitle {
    color: #64748B;
    font-size: 8.5pt;
    font-weight: 600;
}

QLabel.KpiValue {
    color: #0F172A;
    font-size: 14pt;
    font-weight: 800;
}

QPushButton {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #1D4ED8;
}

QPushButton:disabled {
    background-color: #CBD5E1;
    color: #64748B;
}

QPushButton#BtnPause {
    background-color: #D97706;
}
QPushButton#BtnPause:hover {
    background-color: #B45309;
}

QPushButton#BtnResume {
    background-color: #059669;
}
QPushButton#BtnResume:hover {
    background-color: #047857;
}

QPushButton#BtnSmartRestart {
    background-color: #0284C7;
}
QPushButton#BtnSmartRestart:hover {
    background-color: #0369A1;
}

QPushButton#BtnDanger {
    background-color: #DC2626;
}
QPushButton#BtnDanger:hover {
    background-color: #B91C1C;
}

QPushButton#BtnSecondary {
    background-color: #475569;
}
QPushButton#BtnSecondary:hover {
    background-color: #334155;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QPlainTextEdit, QListWidget {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 5px 8px;
    color: #0F172A;
}

QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #2563EB;
}

QProgressBar {
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    text-align: center;
    background-color: #E2E8F0;
    height: 22px;
    font-weight: 700;
    color: #0F172A;
}

QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 5px;
}

QTableWidget {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    gridline-color: #E2E8F0;
    alternate-background-color: #F8FAFC;
}

QHeaderView::section {
    background-color: #F1F5F9;
    color: #334155;
    padding: 6px;
    border: 1px solid #E2E8F0;
    font-weight: 700;
}
"""
