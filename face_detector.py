import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FaceDetectionError(Exception):
    """Raised when face detection fails or does not return a single clear face."""


class FaceDetectorService:
    def __init__(self) -> None:
        self._app: Any = None
        self.model_loaded: bool = False

    def load_model(self, model_name: str = "buffalo_l", ctx_id: int = -1, det_size: tuple[int, int] = (640, 640)) -> None:
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=ctx_id, det_size=det_size)
            self._app = app
            self.model_loaded = True
            logger.info("InsightFace model '%s' initialized.", model_name)
        except Exception as exc:
            self._app = None
            self.model_loaded = False
            logger.warning("InsightFace model initialization failed: %s", exc)

    def detect_single_face(self, bgr_image: np.ndarray) -> Any:
        if bgr_image is None or not isinstance(bgr_image, np.ndarray) or bgr_image.size == 0:
            raise FaceDetectionError("Invalid image buffer for face detection.")

        if self._app is None or not self.model_loaded:
            self.load_model()

        if self._app is None:
            raise FaceDetectionError("Face detection model is not available.")

        try:
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            faces = self._app.get(rgb_image)
        except Exception as exc:
            raise FaceDetectionError(f"Face detection execution failed: {exc}") from exc

        if not faces:
            raise FaceDetectionError("No human face detected in the provided image.")

        if len(faces) > 1:
            raise FaceDetectionError(f"Multiple faces ({len(faces)}) detected; provide an image with a single face.")

        return faces[0]


face_detector = FaceDetectorService()


