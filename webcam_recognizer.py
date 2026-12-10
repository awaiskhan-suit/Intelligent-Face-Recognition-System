import time
from typing import Any, Dict, Optional

import cv2
import requests

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class WebcamRecognitionThread(QThread):
    frame_ready = pyqtSignal(QPixmap, str, bool)
    scan_logged = pyqtSignal()
    status_message = pyqtSignal(str)

    def __init__(
        self,
        camera_index: int = 0,
        api_url: str = "http://127.0.0.1:8000/api/faces/recognize",
        poll_interval_sec: float = 0.9,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self.camera_index = camera_index
        self.api_url = api_url
        self.poll_interval_sec = poll_interval_sec

        self._running = False
        self._last_result: Optional[Dict[str, Any]] = None
        self._last_result_time = 0.0
        self._last_poll_time = 0.0

    def stop(self):
        self._running = False
        self.wait(2000)

    def _query_backend_recognize(self, frame):
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        )

        if not ok:
            return None

        files = {
            "file": (
                "webcam_frame.jpg",
                buf.tobytes(),
                "image/jpeg"
            )
        }

        response = requests.post(
            self.api_url,
            files=files,
            timeout=5
        )

        if response.status_code == 200:
            data = response.json()

            if isinstance(data, dict):
                self.scan_logged.emit()
                return data

        return None

    def _parse_recognition(self, result):
        payload = (
            result.get("data")
            if isinstance(result.get("data"), dict)
            else result
        )

        raw_status = str(
            payload.get("status")
            or payload.get("access_status")
            or payload.get("label")
            or ""
        ).strip().upper()

        if "UNAUTHORIZED" in raw_status or "DENIED" in raw_status:
            authorized = False

        elif "AUTHORIZED" in raw_status or "GRANTED" in raw_status:
            authorized = True

        elif isinstance(payload.get("authorized"), bool):
            authorized = payload["authorized"]

        elif isinstance(payload.get("is_authorized"), bool):
            authorized = payload["is_authorized"]

        elif isinstance(payload.get("match_found"), bool):
            authorized = payload["match_found"]

        elif isinstance(payload.get("matched"), bool):
            authorized = payload["matched"]

        else:
            matched = (
                payload.get("matched_name")
                or payload.get("name")
                or payload.get("person_name")
            )

            authorized = bool(
                matched
                and str(matched).strip().lower()
                not in {"", "unknown", "none", "unauthorized"}
            )

        matched_name = str(
            payload.get("matched_name")
            or payload.get("name")
            or payload.get("person_name")
            or ("Authorized User" if authorized else "Unknown")
        ).strip()

        raw_sim = (
            payload.get("similarity_percentage")
            if payload.get("similarity_percentage") is not None
            else payload.get(
                "similarity",
                payload.get("confidence", payload.get("score", 0.0))
            )
        )

        try:
            sim_val = float(raw_sim or 0.0)

            sim_pct = (
                sim_val * 100
                if 0.0 <= sim_val <= 1.0
                else sim_val
            )

        except (TypeError, ValueError):
            sim_pct = 0.0

        return authorized, matched_name, sim_pct

    def _draw_overlay(self, frame, result):
        h, w = frame.shape[:2]
        now = time.monotonic()

        if result is not None and now - self._last_result_time > 4.0:
            result = None
            self._last_result = None

        font = cv2.FONT_HERSHEY_SIMPLEX

        if result is None:
            status_word = "SCANNING"
            color = (245, 158, 11)

            details_text = (
                "SCANNING | Waiting for face recognition..."
            )

        else:
            authorized, name, confidence = (
                self._parse_recognition(result)
            )

            status_word = (
                "AUTHORIZED"
                if authorized
                else "UNAUTHORIZED"
            )

            color = (
                (34, 197, 94)
                if authorized
                else (68, 68, 239)
            )

            details_text = (
                f"{status_word} | Name: {name} | "
                f"Confidence: {confidence:.1f}%"
            )

        # Status banner on webcam.
        banner_height = max(64, int(h * 0.11))

        cv2.rectangle(
            frame,
            (0, 0),
            (w, banner_height),
            color,
            -1
        )

        font_scale = max(0.8, min(1.5, w / 900))
        thickness = max(2, int(font_scale * 2))

        (text_w, text_h), _ = cv2.getTextSize(
            status_word,
            font,
            font_scale,
            thickness
        )

        text_x = max(15, (w - text_w) // 2)
        text_y = (banner_height + text_h) // 2

        cv2.putText(
            frame,
            status_word,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        # Colored camera border.
        cv2.rectangle(
            frame,
            (3, 3),
            (w - 4, h - 4),
            color,
            4
        )

        return (
            frame,
            details_text,
            result is not None and status_word == "AUTHORIZED"
        )

    def run(self):
        cap = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            self.status_message.emit(
                f"Unable to open webcam (index {self.camera_index})."
            )
            return

        self._running = True

        self.status_message.emit(
            "Webcam active — automatic face recognition running."
        )

        try:
            while self._running:

                ret, frame = cap.read()

                if not ret or frame is None:
                    time.sleep(0.05)
                    continue

                now = time.monotonic()

                if now - self._last_poll_time >= self.poll_interval_sec:

                    self._last_poll_time = now

                    try:
                        result = self._query_backend_recognize(frame)

                        if result is not None:
                            self._last_result = result
                            self._last_result_time = time.monotonic()

                    except requests.RequestException:
                        self.status_message.emit(
                            "Backend unreachable on port 8000."
                        )

                rendered, summary, authorized = self._draw_overlay(
                    frame.copy(),
                    self._last_result
                )

                self.status_message.emit(summary)

                rgb = cv2.cvtColor(
                    rendered,
                    cv2.COLOR_BGR2RGB
                )

                h, w, ch = rgb.shape

                qimg = QImage(
                    rgb.data,
                    w,
                    h,
                    ch * w,
                    QImage.Format_RGB888
                )

                pixmap = QPixmap.fromImage(qimg)

                self.frame_ready.emit(
                    pixmap,
                    summary,
                    authorized
                )

                time.sleep(0.03)

        finally:
            cap.release()
            self.status_message.emit("Webcam stopped.")


class WebcamRecognizerWidget(QWidget):

    recognition_updated = pyqtSignal()

    def __init__(
        self,
        camera_index: int = 0,
        parent: Optional[QWidget] = None
    ):
        super().__init__(parent)

        self.camera_index = camera_index
        self.thread = None

        self._build_ui()

    def _build_ui(self):

        layout = QVBoxLayout(self)

        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # Styled camera controls bar.
        controls_card = QWidget()
        controls_card.setStyleSheet(
            """
            QWidget {
                background-color: #10182B;
                border: 1px solid #243454;
                border-radius: 10px;
            }
            """
        )

        controls = QHBoxLayout(controls_card)
        controls.setContentsMargins(14, 10, 14, 10)
        controls.setSpacing(12)

        self.start_btn = QPushButton(
            "▶  Start Webcam Auto-Recognition"
        )
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setMinimumHeight(42)
        self.start_btn.setStyleSheet(
            """
            QPushButton {
                background-color: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #2563EB, stop:1 #3985FF
                );
                color: #FFFFFF;
                border: 1px solid #60A5FA;
                border-radius: 8px;
                padding: 0 18px;
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.4px;
            }
            QPushButton:hover {
                background-color: #3985FF;
                border: 1px solid #22D3EE;
            }
            QPushButton:pressed {
                background-color: #1D4ED8;
            }
            QPushButton:disabled {
                background-color: #1C2942;
                color: #64748B;
                border: 1px solid #2A3A5A;
            }
            """
        )
        self.start_btn.clicked.connect(
            self.start_camera
        )

        controls.addWidget(self.start_btn)

        self.stop_btn = QPushButton(
            "■  Stop Webcam"
        )
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.setMinimumHeight(42)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #2A1622;
                color: #FDA4AF;
                border: 1px solid #F43F5E;
                border-radius: 8px;
                padding: 0 18px;
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.4px;
            }
            QPushButton:hover:!disabled {
                background-color: #E11D48;
                color: #FFFFFF;
                border: 1px solid #FDA4AF;
            }
            QPushButton:pressed:!disabled {
                background-color: #9F1239;
                color: #FFFFFF;
            }
            QPushButton:disabled {
                background-color: #152036;
                color: #52627E;
                border: 1px solid #243454;
            }
            """
        )
        self.stop_btn.clicked.connect(
            self.stop_camera
        )

        controls.addWidget(self.stop_btn)

        controls.addStretch()

        layout.addWidget(controls_card)

        # Large webcam preview.
        self.video_lbl = QLabel(
            "Webcam feed stopped"
        )

        self.video_lbl.setAlignment(Qt.AlignCenter)

        self.video_lbl.setMinimumSize(900, 540)

        self.video_lbl.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.video_lbl.setStyleSheet(
            """
            background-color: #0b1120;
            border: 2px solid #263656;
            border-radius: 10px;
            color: #94a3b8;
            font-size: 18px;
            font-weight: 600;
            """
        )

        layout.addWidget(self.video_lbl, 1)

        # Separate information section.
        info_title = QLabel(
            "RECOGNITION DETAILS"
        )

        info_title.setStyleSheet(
            """
            color: #94a3b8;
            font-size: 12px;
            font-weight: bold;
            letter-spacing: 1px;
            padding-top: 4px;
            """
        )

        layout.addWidget(info_title)

        self.badge_lbl = QLabel(
            "STATUS: IDLE"
        )

        self.badge_lbl.setAlignment(
            Qt.AlignLeft | Qt.AlignVCenter
        )

        self.badge_lbl.setWordWrap(True)

        self.badge_lbl.setMinimumHeight(64)

        self.badge_lbl.setStyleSheet(
            """
            background-color: #1e293b;
            color: #cbd5e1;
            font-size: 16px;
            font-weight: bold;
            padding: 14px 18px;
            border-radius: 8px;
            """
        )

        layout.addWidget(self.badge_lbl)

    def start_camera(self):

        if self.thread is not None and self.thread.isRunning():
            return

        self.badge_lbl.setText(
            "SCANNING: Waiting for a face..."
        )

        self.badge_lbl.setStyleSheet(
            """
            background-color: #1e293b;
            color: #38bdf8;
            font-size: 16px;
            font-weight: bold;
            padding: 14px 18px;
            border-radius: 8px;
            """
        )

        self.thread = WebcamRecognitionThread(
            camera_index=self.camera_index,
            parent=self
        )

        self.thread.frame_ready.connect(
            self._on_frame_ready
        )

        self.thread.scan_logged.connect(
            self.recognition_updated.emit
        )

        self.thread.status_message.connect(
            self._on_status_message
        )

        self.thread.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop_camera(self):

        if self.thread is not None:
            self.thread.stop()
            self.thread = None

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        self.badge_lbl.setText(
            "STATUS: STOPPED"
        )

        self.badge_lbl.setStyleSheet(
            """
            background-color: #1e293b;
            color: #cbd5e1;
            font-size: 16px;
            font-weight: bold;
            padding: 14px 18px;
            border-radius: 8px;
            """
        )

        self.video_lbl.setPixmap(QPixmap())
        self.video_lbl.setText("Webcam feed stopped")

    def _on_frame_ready(
        self,
        pixmap: QPixmap,
        summary_text: str,
        authorized: bool
    ):

        scaled = pixmap.scaled(
            self.video_lbl.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.video_lbl.setPixmap(scaled)

        if summary_text.startswith("SCANNING"):

            self.badge_lbl.setText(summary_text)

            self.badge_lbl.setStyleSheet(
                """
                background-color: #1e293b;
                color: #38bdf8;
                font-size: 16px;
                font-weight: bold;
                padding: 14px 18px;
                border-radius: 8px;
                """
            )

        elif authorized:

            self.badge_lbl.setText(summary_text)

            self.badge_lbl.setStyleSheet(
                """
                background-color: #14532d;
                color: #bbf7d0;
                border: 1px solid #22c55e;
                font-size: 16px;
                font-weight: bold;
                padding: 14px 18px;
                border-radius: 8px;
                """
            )

        else:

            self.badge_lbl.setText(summary_text)

            self.badge_lbl.setStyleSheet(
                """
                background-color: #7f1d1d;
                color: #fecaca;
                border: 1px solid #ef4444;
                font-size: 16px;
                font-weight: bold;
                padding: 14px 18px;
                border-radius: 8px;
                """
            )

    def _on_status_message(self, msg):

        if (
            msg.startswith("Unable")
            or msg.startswith("Backend unreachable")
        ):

            self.badge_lbl.setText(msg)

            self.badge_lbl.setStyleSheet(
                """
                background-color: #7f1d1d;
                color: #fecaca;
                font-size: 15px;
                font-weight: bold;
                padding: 14px 18px;
                border-radius: 8px;
                """
            )

    def hideEvent(self, event):
        super().hideEvent(event)
        self.stop_camera()

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)