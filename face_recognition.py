from typing import Optional
import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from api_client import FaceApiClient


class FaceRecognitionScreen(QWidget):
    def __init__(self, client: FaceApiClient) -> None:
        super().__init__()
        self.client = client
        self.selected_path: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.latest_frame = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        title = QLabel("Recognize Face")
        title.setStyleSheet("font-size: 22px; font-weight: bold;")
        layout.addWidget(title)

        controls = QHBoxLayout()
        pick_btn = QPushButton("Select Query Image")
        pick_btn.clicked.connect(self._choose_image)
        controls.addWidget(pick_btn)

        self.start_cam_btn = QPushButton("Start Webcam")
        self.start_cam_btn.clicked.connect(self._start_webcam)
        controls.addWidget(self.start_cam_btn)

        self.stop_cam_btn = QPushButton("Stop Webcam")
        self.stop_cam_btn.setEnabled(False)
        self.stop_cam_btn.clicked.connect(self._stop_webcam)
        controls.addWidget(self.stop_cam_btn)

        self.capture_rec_btn = QPushButton("Capture & Recognize")
        self.capture_rec_btn.setEnabled(False)
        self.capture_rec_btn.clicked.connect(self._capture_and_recognize)
        controls.addWidget(self.capture_rec_btn)

        controls.addWidget(QLabel("Threshold:"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.05, 0.99)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(0.50)
        controls.addWidget(self.threshold_spin)

        self.recognize_btn = QPushButton("Run Recognition")
        self.recognize_btn.setEnabled(False)
        self.recognize_btn.clicked.connect(self._run_recognition)
        controls.addWidget(self.recognize_btn)

        controls.addStretch()
        layout.addLayout(controls)

        self.preview_lbl = QLabel("No image or webcam feed active")
        self.preview_lbl.setAlignment(Qt.AlignCenter)
        self.preview_lbl.setMinimumSize(480, 360)
        self.preview_lbl.setStyleSheet("border: 1px solid #444;")
        layout.addWidget(self.preview_lbl)

        self.result_lbl = QLabel("Status: Ready")
        self.result_lbl.setStyleSheet("font-size: 14px;")
        layout.addWidget(self.result_lbl)
        layout.addStretch()

    def _start_webcam(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            return
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.result_lbl.setText("Webcam error: Could not open camera index 0.")
            return

        self.cap = cap
        self.timer.start(33)
        self.start_cam_btn.setEnabled(False)
        self.stop_cam_btn.setEnabled(True)
        self.capture_rec_btn.setEnabled(True)
        self.result_lbl.setText("Status: Webcam live — align a single face and click Capture & Recognize.")

    def _stop_webcam(self) -> None:
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.latest_frame = None
        self.start_cam_btn.setEnabled(True)
        self.stop_cam_btn.setEnabled(False)
        self.capture_rec_btn.setEnabled(False)
        if not self.selected_path:
            self.preview_lbl.setText("Webcam stopped")

    def _update_frame(self) -> None:
        if self.cap is None or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return
        self.latest_frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_lbl.width(),
            self.preview_lbl.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.preview_lbl.setPixmap(pix)

    def _capture_and_recognize(self) -> None:
        if self.latest_frame is None:
            self.result_lbl.setText("Webcam error: No frame captured yet.")
            return
        ok, buf = cv2.imencode(".jpg", self.latest_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            self.result_lbl.setText("Webcam error: Failed to encode frame as JPEG.")
            return
        self._display_recognition_result(buf.tobytes())

    def _choose_image(self) -> None:
        self._stop_webcam()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Face Image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not path:
            return
        self.selected_path = path
        pix = QPixmap(path)
        if not pix.isNull():
            self.preview_lbl.setPixmap(
                pix.scaled(
                    self.preview_lbl.width(),
                    self.preview_lbl.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.recognize_btn.setEnabled(True)
        self.result_lbl.setText(f"Selected: {path}")

    def _run_recognition(self) -> None:
        if not self.selected_path:
            return
        try:
            res = self.client.recognize_face(
                self.selected_path,
                threshold=float(self.threshold_spin.value()),
            )
            self._render_response(res)
        except Exception as exc:
            self.result_lbl.setText(f"Recognition error: {exc}")

    def _display_recognition_result(self, jpg_bytes: bytes) -> None:
        try:
            res = self.client.recognize_face_bytes(
                jpg_bytes,
                threshold=float(self.threshold_spin.value()),
            )
            self._render_response(res)
        except Exception as exc:
            self.result_lbl.setText(f"Recognition error: {exc}")

    def _render_response(self, res: dict) -> None:
        matched = res.get("match_found", False)
        status = res.get("recognition_status", "unknown_person")
        pct = res.get("similarity_percentage", 0.0)
        face_id = res.get("matched_face_id") or "None"
        self.result_lbl.setText(
            f"Match: {matched} | Status: {status} | Similarity: {pct}% | Record ID: {face_id}"
        )

    def hideEvent(self, event) -> None:
        self._stop_webcam()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._stop_webcam()
        super().closeEvent(event)
