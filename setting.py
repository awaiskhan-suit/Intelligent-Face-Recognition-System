from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from api_client import FaceApiClient


class SettingsScreen(QWidget):
    def __init__(self, client: FaceApiClient) -> None:
        super().__init__()
        self.client = client
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        title = QLabel("System Settings")
        title.setStyleSheet("font-size: 22px; font-weight: bold;")
        layout.addWidget(title)

        form = QFormLayout()

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.05, 0.99)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(0.50)
        form.addRow("Similarity Threshold:", self.threshold_spin)

        self.retention_spin = QSpinBox()
        self.retention_spin.setRange(1, 3650)
        self.retention_spin.setValue(90)
        form.addRow("History Retention (Days):", self.retention_spin)

        self.upload_mb_spin = QSpinBox()
        self.upload_mb_spin.setRange(1, 50)
        self.upload_mb_spin.setValue(10)
        form.addRow("Max Upload Size (MB):", self.upload_mb_spin)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        load_btn = QPushButton("Reload")
        load_btn.clicked.connect(self.load_from_backend)
        btn_row.addWidget(load_btn)

        save_btn = QPushButton("Save Settings")
        save_btn.clicked.connect(self._save_settings)
        btn_row.addWidget(save_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.status_lbl = QLabel("Ready.")
        layout.addWidget(self.status_lbl)
        layout.addStretch()

    def load_from_backend(self) -> None:
        try:
            cfg = self.client.get_settings()
            self.threshold_spin.setValue(float(cfg.get("similarity_threshold", 0.50)))
            self.retention_spin.setValue(int(cfg.get("history_retention_days", 90)))
            self.upload_mb_spin.setValue(int(cfg.get("max_upload_size_mb", 10)))
            self.status_lbl.setText("Loaded settings from backend.")
        except Exception as exc:
            self.status_lbl.setText(f"Could not load settings: {exc}")

    def _save_settings(self) -> None:
        payload = {
            "similarity_threshold": float(self.threshold_spin.value()),
            "history_retention_days": int(self.retention_spin.value()),
            "max_upload_size_mb": int(self.upload_mb_spin.value()),
        }
        try:
            self.client.update_settings(payload)
            self.status_lbl.setText("Settings saved.")
        except Exception as exc:
            self.status_lbl.setText(f"Save failed: {exc}")
