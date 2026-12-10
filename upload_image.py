
import os
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QMessageBox,
    QSizePolicy,
)

from api_client import FaceApiClient


class UploadImageScreen(QWidget):

    def __init__(self, client: FaceApiClient) -> None:
        super().__init__()

        self.client = client
        self.selected_path: Optional[str] = None

        self._build_ui()

    # =========================================================
    # BUILD USER INTERFACE
    # =========================================================

    def _build_ui(self) -> None:

        main_layout = QVBoxLayout(self)

        main_layout.setContentsMargins(30, 28, 30, 28)
        main_layout.setSpacing(18)

        # -----------------------------------------------------
        # PAGE HEADER
        # -----------------------------------------------------

        title = QLabel("Register Face Image")
        title.setStyleSheet("""
            font-size: 25px;
            font-weight: bold;
            color: #FFFFFF;
        """)

        subtitle = QLabel(
            "Upload a person's photograph to register their face "
            "in the biometric recognition system."
        )

        subtitle.setStyleSheet("""
            font-size: 13px;
            color: #A8B3C7;
        """)

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        # -----------------------------------------------------
        # IMAGE UPLOAD CARD
        # -----------------------------------------------------

        upload_card = QFrame()
        upload_card.setObjectName("UploadCard")

        upload_card.setStyleSheet("""
            QFrame#UploadCard {
                background-color: #172238;
                border: 1px solid #293852;
                border-radius: 14px;
            }
        """)

        card_layout = QVBoxLayout(upload_card)

        card_layout.setContentsMargins(24, 24, 24, 24)
        card_layout.setSpacing(18)

        # Card heading
        card_title = QLabel("Face Image")
        card_title.setStyleSheet("""
            font-size: 17px;
            font-weight: bold;
            color: #FFFFFF;
        """)

        card_layout.addWidget(card_title)

        # -----------------------------------------------------
        # IMAGE PREVIEW
        # -----------------------------------------------------

        self.preview_lbl = QLabel(
            "No image selected\n\n"
            "Choose a clear photograph of one person."
        )

        self.preview_lbl.setAlignment(Qt.AlignCenter)

        self.preview_lbl.setMinimumSize(400, 300)

        self.preview_lbl.setMaximumHeight(380)

        self.preview_lbl.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )

        self.preview_lbl.setStyleSheet("""
            QLabel {
                background-color: #10192B;
                color: #8FA3C1;
                border: 2px dashed #3A5275;
                border-radius: 12px;
                font-size: 14px;
                padding: 10px;
            }
        """)

        card_layout.addWidget(self.preview_lbl)

        # -----------------------------------------------------
        # SELECTED IMAGE PATH
        # -----------------------------------------------------

        self.file_lbl = QLabel("No file selected")

        self.file_lbl.setWordWrap(True)

        self.file_lbl.setStyleSheet("""
            font-size: 12px;
            color: #A8B3C7;
        """)

        card_layout.addWidget(self.file_lbl)

        # -----------------------------------------------------
        # BUTTONS
        # -----------------------------------------------------

        button_layout = QHBoxLayout()

        self.choose_btn = QPushButton("Choose Image")

        self.choose_btn.setMinimumHeight(44)

        self.choose_btn.setCursor(Qt.PointingHandCursor)

        self.choose_btn.setStyleSheet("""
            QPushButton {
                background-color: #263B5D;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #34527D;
            }
        """)

        self.choose_btn.clicked.connect(self._choose_file)

        button_layout.addWidget(self.choose_btn)

        self.upload_btn = QPushButton("Register Face")

        self.upload_btn.setMinimumHeight(44)

        self.upload_btn.setCursor(Qt.PointingHandCursor)

        self.upload_btn.setEnabled(False)

        self.upload_btn.setStyleSheet("""
            QPushButton {
                background-color: #2878F0;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #1765D5;
            }

            QPushButton:disabled {
                background-color: #35445C;
                color: #8190A8;
            }
        """)

        self.upload_btn.clicked.connect(self._upload_file)

        button_layout.addWidget(self.upload_btn)

        self.reset_btn = QPushButton("Reset")

        self.reset_btn.setMinimumHeight(44)

        self.reset_btn.setCursor(Qt.PointingHandCursor)

        self.reset_btn.setStyleSheet("""
            QPushButton {
                background-color: #29364D;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 18px;
                font-size: 13px;
            }

            QPushButton:hover {
                background-color: #3B4B65;
            }
        """)

        self.reset_btn.clicked.connect(self._reset_form)

        button_layout.addWidget(self.reset_btn)

        card_layout.addLayout(button_layout)

        main_layout.addWidget(upload_card)

        # -----------------------------------------------------
        # STATUS CARD
        # -----------------------------------------------------

        status_card = QFrame()

        status_card.setStyleSheet("""
            QFrame {
                background-color: #172238;
                border: 1px solid #293852;
                border-radius: 10px;
            }
        """)

        status_layout = QVBoxLayout(status_card)

        status_layout.setContentsMargins(18, 15, 18, 15)

        status_title = QLabel("Registration Status")

        status_title.setStyleSheet("""
            color: #FFFFFF;
            font-size: 14px;
            font-weight: bold;
        """)

        status_layout.addWidget(status_title)

        self.status_lbl = QLabel(
            "Select a single-face image to extract its "
            "512-dimensional face embedding."
        )

        self.status_lbl.setWordWrap(True)

        self.status_lbl.setStyleSheet("""
            color: #A8B3C7;
            font-size: 12px;
        """)

        status_layout.addWidget(self.status_lbl)

        main_layout.addWidget(status_card)

        main_layout.addStretch()

    # =========================================================
    # CHOOSE IMAGE
    # =========================================================

    def _choose_file(self) -> None:

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Face Image",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
        )

        if not path:
            return

        if not os.path.isfile(path):
            self._show_error("The selected image does not exist.")
            return

        pixmap = QPixmap(path)

        if pixmap.isNull():
            self._show_error(
                "Unable to open this image. Please select a valid image."
            )
            return

        self.selected_path = path

        self._show_preview(pixmap)

        filename = os.path.basename(path)

        self.file_lbl.setText(
            f"Selected file: {filename}"
        )

        self.upload_btn.setEnabled(True)

        self.status_lbl.setText(
            "Image selected successfully. Ready for face registration."
        )

    # =========================================================
    # IMAGE PREVIEW
    # =========================================================

    def _show_preview(self, pixmap: QPixmap) -> None:

        scaled_pixmap = pixmap.scaled(
            self.preview_lbl.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.preview_lbl.setPixmap(scaled_pixmap)

        self.preview_lbl.setText("")

    # =========================================================
    # UPLOAD IMAGE TO FASTAPI
    # =========================================================

    def _upload_file(self) -> None:

        if not self.selected_path:

            self._show_error(
                "Please select an image before registration."
            )

            return

        if not os.path.isfile(self.selected_path):

            self._show_error(
                "The selected image file is no longer available."
            )

            return

        self.upload_btn.setEnabled(False)
        self.choose_btn.setEnabled(False)

        self.status_lbl.setText(
            "Processing image and extracting face embedding..."
        )

        self.status_lbl.setStyleSheet("""
            color: #38BDF8;
            font-size: 12px;
        """)

        QApplication = __import__(
            "PyQt5.QtWidgets",
            fromlist=["QApplication"]
        ).QApplication

        QApplication.processEvents()

        try:

            # Send image to FastAPI
            response = self.client.upload_face(
                self.selected_path
            )

            if not isinstance(response, dict):
                raise ValueError("Invalid response received from API.")

            record_id = response.get(
                "id",
                response.get("_id", "unknown")
            )

            dimension = response.get(
                "embedding_dimension",
                512
            )

            self.status_lbl.setText(
                "Face registered successfully!\n"
                f"Record ID: {record_id}\n"
                f"Embedding Dimension: {dimension}-D"
            )

            self.status_lbl.setStyleSheet("""
                color: #22C55E;
                font-size: 13px;
                font-weight: bold;
            """)

            QMessageBox.information(
                self,
                "Registration Successful",
                "Face image has been registered successfully."
            )

        except Exception as error:

            self.status_lbl.setText(
                f"Registration failed: {error}"
            )

            self.status_lbl.setStyleSheet("""
                color: #EF4444;
                font-size: 12px;
            """)

            QMessageBox.critical(
                self,
                "Registration Failed",
                str(error)
            )

        finally:

            self.upload_btn.setEnabled(
                self.selected_path is not None
            )

            self.choose_btn.setEnabled(True)

    # =========================================================
    # RESET FORM
    # =========================================================

    def _reset_form(self) -> None:

        self.selected_path = None

        self.preview_lbl.clear()

        self.preview_lbl.setText(
            "No image selected\n\n"
            "Choose a clear photograph of one person."
        )

        self.file_lbl.setText("No file selected")

        self.status_lbl.setText(
            "Select a single-face image to register."
        )

        self.status_lbl.setStyleSheet("""
            color: #A8B3C7;
            font-size: 12px;
        """)

        self.upload_btn.setEnabled(False)

    # =========================================================
    # ERROR MESSAGE
    # =========================================================

    def _show_error(self, message: str) -> None:

        QMessageBox.warning(
            self,
            "Face Recognition System",
            message
        )
