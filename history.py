from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from api_client import FaceApiClient


class HistoryScreen(QWidget):
    def __init__(self, client: FaceApiClient) -> None:
        super().__init__()
        self.client = client
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        title = QLabel("Recognition History")
        title.setStyleSheet("font-size: 22px; font-weight: bold;")
        layout.addWidget(title)

        btn_row = QHBoxLayout()
        refresh_btn = QPushButton("Refresh History")
        refresh_btn.clicked.connect(self.refresh_history)
        btn_row.addWidget(refresh_btn)

        clear_btn = QPushButton("Clear History")
        clear_btn.clicked.connect(self._clear_history)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.log_list = QListWidget()
        layout.addWidget(self.log_list)

        self.status_lbl = QLabel("Ready.")
        layout.addWidget(self.status_lbl)

    def refresh_history(self) -> None:
        self.log_list.clear()
        try:
            data = self.client.get_history()
            items = data.get("items", []) if isinstance(data, dict) else []
            for entry in items:
                status = entry.get("recognition_status", "unknown")
                score = entry.get("similarity_score", 0.0)
                matched_id = entry.get("matched_face_id") or "None"
                ts = entry.get("timestamp", entry.get("created_at", ""))
                self.log_list.addItem(
                    f"[{ts}] {status} | Score: {float(score):.4f} | Record: {matched_id}"
                )
            self.status_lbl.setText(f"Showing {len(items)} log entry(ies).")
        except Exception as exc:
            self.status_lbl.setText(f"Failed to load history: {exc}")

    def _clear_history(self) -> None:
        try:
            self.client.clear_history()
            self.log_list.clear()
            self.status_lbl.setText("Recognition history cleared.")
        except Exception as exc:
            self.status_lbl.setText(f"Clear failed: {exc}")
