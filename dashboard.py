import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

DEFAULT_DASHBOARD_URL = "http://127.0.0.1:8000/api/dashboard/stats"


class StatCard(QFrame):
    def __init__(self, title: str, accent: str) -> None:
        super().__init__()
        self.setStyleSheet(
            f"""
            QFrame {{
                background-color: #162136;
                border: 1px solid #263656;
                border-left: 4px solid {accent};
                border-radius: 8px;
                padding: 10px;
            }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setSpacing(4)

        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("color: #94a3b8; font-size: 12px; border: none;")
        layout.addWidget(self.title_lbl)

        self.value_lbl = QLabel("0")
        self.value_lbl.setStyleSheet(
            f"color: {accent}; font-size: 26px; font-weight: bold; border: none;"
        )
        layout.addWidget(self.value_lbl)

    def set_value(self, value: int) -> None:
        self.value_lbl.setText(str(value))


class DashboardScreen(QWidget):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.api_client = kwargs.get("api_client")
        if self.api_client is None:
            for arg in args:
                if hasattr(arg, "get_dashboard_stats"):
                    self.api_client = arg
                    break
        if self.api_client is None and args:
            self.api_client = args[0]
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        # Header + Refresh button
        header = QHBoxLayout()
        title = QLabel("Face Recognition Dashboard")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #f8fafc;")
        header.addWidget(title)
        header.addStretch()

        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        header.addWidget(self.status_lbl)

        self.refresh_btn = QPushButton("Refresh Dashboard")
        self.refresh_btn.clicked.connect(self.refresh_data)
        header.addWidget(self.refresh_btn)
        root.addLayout(header)

        # Top KPI Cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        self.card_total = StatCard("Total Registered Faces", "#38bdf8")
        self.card_today = StatCard("Today's Registrations", "#a78bfa")
        self.card_recognized = StatCard("Recognized Faces (Authorized)", "#22c55e")
        self.card_unauthorized = StatCard("Unauthorized Scans", "#ef4444")

        cards_row.addWidget(self.card_total)
        cards_row.addWidget(self.card_today)
        cards_row.addWidget(self.card_recognized)
        cards_row.addWidget(self.card_unauthorized)
        root.addLayout(cards_row)

        # Graph Section (Matplotlib embedded in PyQt5)
        self.figure = Figure(figsize=(7.5, 2.7), facecolor="#10182b")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(230)
        root.addWidget(self.canvas)

        # Recent Scanned Faces Section
        recent_lbl = QLabel("Recent Scanned Faces")
        recent_lbl.setStyleSheet("font-size: 15px; font-weight: bold; color: #e2e8f0;")
        root.addWidget(recent_lbl)

        self.scans_table = QTableWidget(0, 5)
        self.scans_table.setHorizontalHeaderLabels(
            ["Capture", "Matched Identity", "Status", "Similarity", "Scanned At"]
        )
        self.scans_table.verticalHeader().setVisible(False)
        self.scans_table.verticalHeader().setDefaultSectionSize(52)
        self.scans_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.scans_table.setEditTriggers(QTableWidget.NoEditTriggers)
        root.addWidget(self.scans_table)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_data()

    def _fetch_stats(self) -> Dict[str, Any]:
        if self.api_client is not None and hasattr(self.api_client, "get_dashboard_stats"):
            result = self.api_client.get_dashboard_stats()
            if isinstance(result, dict) and result:
                return result

        base_url = getattr(self.api_client, "base_url", None) or "http://127.0.0.1:8000"
        url = f"{str(base_url).rstrip('/')}/api/dashboard/stats?recent_limit=15"
        with urllib.request.urlopen(url, timeout=5) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}

    def refresh_data(self) -> None:
        try:
            stats = self._fetch_stats()
        except Exception as exc:
            self.status_lbl.setText("Backend offline")
            print(f"[DashboardScreen] Failed to fetch dashboard stats: {exc}")
            return

        total_reg = int(stats.get("total_registered_faces", 0) or 0)
        today_reg = int(stats.get("today_registered_faces", 0) or 0)
        recognized = int(stats.get("recognized_faces_count", 0) or 0)
        unauthorized = int(stats.get("unauthorized_faces_count", 0) or 0)

        self.card_total.set_value(total_reg)
        self.card_today.set_value(today_reg)
        self.card_recognized.set_value(recognized)
        self.card_unauthorized.set_value(unauthorized)
        self.status_lbl.setText("Synced (Local Storage)")

        self._render_chart(
            total_reg,
            today_reg,
            recognized,
            unauthorized,
            stats.get("chart_series", []),
        )
        self._render_recent_scans(stats.get("recent_scans", []))

    def _render_chart(
        self,
        total_reg: int,
        today_reg: int,
        recognized: int,
        unauthorized: int,
        chart_series: List[Dict[str, Any]],
    ) -> None:
        self.figure.clear()

        # Left subplot: Overall Summary Bar Chart
        ax1 = self.figure.add_subplot(121)
        ax1.set_facecolor("#162136")
        labels = ["Total Reg.", "Today Reg.", "Authorized", "Unauthorized"]
        values = [total_reg, today_reg, recognized, unauthorized]
        colors = ["#38bdf8", "#a78bfa", "#22c55e", "#ef4444"]
        bars = ax1.bar(labels, values, color=colors, width=0.52)
        ax1.set_title("Face Registration & Scan Summary", color="#f8fafc", fontsize=10)
        ax1.tick_params(colors="#cbd5e1", labelsize=8)
        for bar, val in zip(bars, values):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.1,
                str(val),
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=8,
            )

        # Right subplot: Daily Authorized vs Unauthorized Scans
        ax2 = self.figure.add_subplot(122)
        ax2.set_facecolor("#162136")
        if chart_series:
            days = [str(row.get("date", ""))[5:] for row in chart_series]
            auth_vals = [int(row.get("authorized", 0) or 0) for row in chart_series]
            unauth_vals = [int(row.get("unauthorized", 0) or 0) for row in chart_series]
            x = range(len(days))
            ax2.bar(
                [i - 0.18 for i in x],
                auth_vals,
                width=0.36,
                label="Authorized",
                color="#22c55e",
            )
            ax2.bar(
                [i + 0.18 for i in x],
                unauth_vals,
                width=0.36,
                label="Unauthorized",
                color="#ef4444",
            )
            ax2.set_xticks(list(x))
            ax2.set_xticklabels(days)
            ax2.legend(
                facecolor="#10182b",
                edgecolor="#334155",
                labelcolor="#f8fafc",
                fontsize=8,
            )
        else:
            ax2.text(
                0.5,
                0.5,
                "No scan activity yet",
                ha="center",
                va="center",
                color="#94a3b8",
            )

        ax2.set_title("Daily Webcam Scan Activity", color="#f8fafc", fontsize=10)
        ax2.tick_params(colors="#cbd5e1", labelsize=8)
        self.figure.tight_layout()
        self.canvas.draw()

    def _render_recent_scans(self, scans: List[Dict[str, Any]]) -> None:
        self.scans_table.setRowCount(len(scans))
        for row_idx, item in enumerate(scans):
            # Column 0: Scanned Face Thumbnail
            thumb_lbl = QLabel("No Image")
            thumb_lbl.setAlignment(Qt.AlignCenter)
            scan_path = item.get("scan_image_path", "")
            if scan_path and Path(scan_path).exists():
                pix = QPixmap(scan_path).scaled(
                    44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                thumb_lbl.setPixmap(pix)
            self.scans_table.setCellWidget(row_idx, 0, thumb_lbl)

            # Column 1: Matched Identity
            identity = str(item.get("matched_name", "Unknown"))
            self.scans_table.setItem(row_idx, 1, QTableWidgetItem(identity))

            # Column 2: AUTHORIZED / UNAUTHORIZED badge text
            status_text = str(item.get("status", "UNAUTHORIZED"))
            status_item = QTableWidgetItem(status_text)
            status_item.setForeground(
                QColor("#22c55e") if status_text == "AUTHORIZED" else QColor("#ef4444")
            )
            self.scans_table.setItem(row_idx, 2, status_item)

            # Column 3: Similarity %
            sim_pct = f"{float(item.get('similarity_score', 0.0) or 0.0) * 100:.1f}%"
            self.scans_table.setItem(row_idx, 3, QTableWidgetItem(sim_pct))

            # Column 4: Timestamp
            ts = str(item.get("created_at", ""))[:19].replace("T", " ")
            self.scans_table.setItem(row_idx, 4, QTableWidgetItem(ts))