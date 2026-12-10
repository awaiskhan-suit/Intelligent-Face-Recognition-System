import os
from typing import Any, Dict, List, Optional

import requests
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class GalleryLoadThread(QThread):
    loaded = pyqtSignal(list, dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        client: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.base_url = base_url.rstrip("/")
        self.client = client

    def _fetch_items(self) -> List[Dict[str, Any]]:
        if self.client is not None:
            for attr in ("list_faces", "get_faces", "get_gallery", "get_registered_faces"):
                fn = getattr(self.client, attr, None)
                if callable(fn):
                    res = fn()
                    if isinstance(res, dict) and isinstance(res.get("items"), list):
                        return res["items"]
                    if isinstance(res, list):
                        return res

        resp = requests.get(f"{self.base_url}/api/faces", timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            return payload["items"]
        if isinstance(payload, list):
            return payload
        return []

    def _fetch_image_bytes(self, face_id: str, fallback_path: str = "") -> Optional[bytes]:
        if face_id:
            try:
                resp = requests.get(
                    f"{self.base_url}/api/faces/{face_id}/image",
                    timeout=10,
                )
                if resp.status_code == 200 and resp.content:
                    return resp.content
            except requests.RequestException:
                pass

        if fallback_path and os.path.isfile(fallback_path):
            try:
                with open(fallback_path, "rb") as f:
                    return f.read()
            except OSError:
                pass

        return None

    def run(self) -> None:
        try:
            items = self._fetch_items()
            thumbnails: Dict[str, bytes] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                face_id = str(item.get("id") or item.get("record_id") or "").strip()
                img_path = str(item.get("image_path") or "").strip()
                raw_bytes = self._fetch_image_bytes(face_id, img_path)
                if raw_bytes and face_id:
                    thumbnails[face_id] = raw_bytes
            self.loaded.emit(items, thumbnails)
        except requests.RequestException as exc:
            self.failed.emit(f"Failed to load gallery from backend: {exc}")
        except Exception as exc:
            self.failed.emit(f"Unexpected gallery error: {exc}")


class ImageGalleryScreen(QWidget):

    def __init__(
        self,
        client: Optional[Any] = None,
        parent: Optional[QWidget] = None,
        base_url: str = "http://127.0.0.1:8000",
    ) -> None:
        super().__init__(parent)
        self.client = client
        self.base_url = getattr(client, "base_url", base_url).rstrip("/")
        self._all_items: List[Dict[str, Any]] = []
        self._thumbnails: Dict[str, bytes] = {}
        self._loader: Optional[GalleryLoadThread] = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(14)

        # Header
        header_row = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Image Gallery")
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #F8FAFC;")
        subtitle = QLabel("Registered face records and stored photographs")
        subtitle.setStyleSheet("font-size: 13px; color: #94A3B8;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header_row.addLayout(title_box)
        header_row.addStretch()

        self.count_lbl = QLabel("Total: 0")
        self.count_lbl.setStyleSheet(
            "background-color: #10182B; color: #22D3EE; border: 1px solid #243454; "
            "border-radius: 6px; padding: 6px 12px; font-weight: 700;"
        )
        header_row.addWidget(self.count_lbl)
        root.addLayout(header_row)

        # Toolbar
        toolbar = QFrame()
        toolbar.setStyleSheet(
            "QFrame { background-color: #10182B; border: 1px solid #243454; border-radius: 8px; }"
        )
        bar_layout = QHBoxLayout(toolbar)
        bar_layout.setContentsMargins(12, 10, 12, 10)
        bar_layout.setSpacing(10)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search by Face ID, Name, or Filename...")
        self.search_input.setMinimumHeight(36)
        self.search_input.setStyleSheet(
            "background-color: #0B1120; color: #F8FAFC; border: 1px solid #2A3A5A; "
            "border-radius: 6px; padding: 0 10px;"
        )
        self.search_input.textChanged.connect(self._apply_filter)
        bar_layout.addWidget(self.search_input, 1)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setCursor(Qt.PointingHandCursor)
        self.refresh_btn.setMinimumHeight(36)
        self.refresh_btn.setStyleSheet(
            "background-color: #2563EB; color: #FFFFFF; border: none; "
            "border-radius: 6px; padding: 0 16px; font-weight: 700;"
        )
        self.refresh_btn.clicked.connect(self.refresh_gallery)
        bar_layout.addWidget(self.refresh_btn)

        self.delete_btn = QPushButton("Delete Selected")
        self.delete_btn.setCursor(Qt.PointingHandCursor)
        self.delete_btn.setMinimumHeight(36)
        self.delete_btn.setStyleSheet(
            "background-color: #7F1D1D; color: #FECACA; border: 1px solid #EF4444; "
            "border-radius: 6px; padding: 0 16px; font-weight: 700;"
        )
        self.delete_btn.clicked.connect(self._delete_selected)
        bar_layout.addWidget(self.delete_btn)

        root.addWidget(toolbar)

        # Status / empty banner
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #94A3B8; font-size: 13px;")
        root.addWidget(self.status_lbl)

        # Table with thumbnails
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Preview", "Face ID", "Name", "Filename", "Registered At"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setIconSize(self.table.iconSize())
        self.table.setStyleSheet(
            """
            QTableWidget {
                background-color: #0B1120;
                color: #E2E8F0;
                gridline-color: #1E293B;
                border: 1px solid #243454;
                border-radius: 8px;
                font-size: 13px;
            }
            QHeaderView::section {
                background-color: #10182B;
                color: #94A3B8;
                font-weight: 700;
                padding: 8px;
                border: none;
                border-bottom: 1px solid #243454;
            }
            QTableWidget::item:selected {
                background-color: #1E3A8A;
                color: #FFFFFF;
            }
            """
        )

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 110)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)

        root.addWidget(self.table, 1)

    def refresh_gallery(self) -> None:
        if self._loader is not None and self._loader.isRunning():
            return

        self.refresh_btn.setEnabled(False)
        self.status_lbl.setStyleSheet("color: #38BDF8; font-size: 13px;")
        self.status_lbl.setText("Loading registered face images...")

        self._loader = GalleryLoadThread(
            base_url=self.base_url,
            client=self.client,
            parent=self,
        )
        self._loader.loaded.connect(self._on_loaded)
        self._loader.failed.connect(self._on_failed)
        self._loader.finished.connect(lambda: self.refresh_btn.setEnabled(True))
        self._loader.start()

    def _on_loaded(self, items: List[Dict[str, Any]], thumbnails: Dict[str, bytes]) -> None:
        self._all_items = items
        self._thumbnails = thumbnails
        self.count_lbl.setText(f"Total: {len(items)}")
        self._apply_filter()

    def _on_failed(self, error_msg: str) -> None:
        self.status_lbl.setStyleSheet("color: #FCA5A5; font-size: 13px; font-weight: 600;")
        self.status_lbl.setText(error_msg)

    def _apply_filter(self) -> None:
        query = self.search_input.text().strip().lower()
        filtered: List[Dict[str, Any]] = []

        for item in self._all_items:
            if not isinstance(item, dict):
                continue
            face_id = str(item.get("id") or item.get("record_id") or "")
            name = str(item.get("name") or "")
            filename = str(item.get("filename") or "")
            created_at = str(item.get("created_at") or "")
            haystack = f"{face_id} {name} {filename} {created_at}".lower()
            if not query or query in haystack:
                filtered.append(item)

        self._populate_table(filtered)

    def _populate_table(self, items: List[Dict[str, Any]]) -> None:
        self.table.setRowCount(0)

        if not items:
            self.status_lbl.setStyleSheet("color: #94A3B8; font-size: 13px;")
            self.status_lbl.setText("No registered face images found.")
            return

        self.status_lbl.setStyleSheet("color: #4ADE80; font-size: 13px;")
        self.status_lbl.setText(f"Showing {len(items)} registered face image(s).")

        for row_idx, item in enumerate(items):
            self.table.insertRow(row_idx)
            self.table.setRowHeight(row_idx, 86)

            face_id = str(item.get("id") or item.get("record_id") or "")
            name = str(item.get("name") or "")
            filename = str(item.get("filename") or "")
            created_at = str(item.get("created_at") or "")

            thumb_label = QLabel()
            thumb_label.setAlignment(Qt.AlignCenter)
            thumb_label.setStyleSheet("background: transparent; padding: 4px;")

            raw_bytes = self._thumbnails.get(face_id)
            pixmap = QPixmap()
            if raw_bytes and pixmap.loadFromData(raw_bytes):
                scaled = pixmap.scaled(
                    88,
                    74,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
                thumb_label.setPixmap(scaled)
            else:
                thumb_label.setText("No Img")
                thumb_label.setStyleSheet("color: #64748B; font-size: 11px;")

            self.table.setCellWidget(row_idx, 0, thumb_label)

            id_item = QTableWidgetItem(face_id)
            id_item.setData(Qt.UserRole, face_id)

            self.table.setItem(row_idx, 1, id_item)
            self.table.setItem(row_idx, 2, QTableWidgetItem(name))
            self.table.setItem(row_idx, 3, QTableWidgetItem(filename))
            self.table.setItem(row_idx, 4, QTableWidgetItem(created_at))

    def _delete_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(
                self,
                "No Selection",
                "Select a face record in the table first.",
            )
            return

        id_item = self.table.item(row, 1)
        face_id = (
            id_item.data(Qt.UserRole)
            if id_item is not None and id_item.data(Qt.UserRole)
            else (id_item.text() if id_item is not None else "")
        )
        if not face_id:
            return

        confirm = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Delete face record '{face_id}'?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        try:
            deleted = False
            if self.client is not None:
                for attr in ("delete_face", "delete_image", "remove_face"):
                    fn = getattr(self.client, attr, None)
                    if callable(fn):
                        fn(face_id)
                        deleted = True
                        break

            if not deleted:
                resp = requests.delete(
                    f"{self.base_url}/api/faces/{face_id}",
                    timeout=10,
                )
                resp.raise_for_status()

            self.refresh_gallery()
        except requests.RequestException as exc:
            QMessageBox.critical(
                self,
                "Delete Failed",
                f"Could not delete record '{face_id}': {exc}",
            )