import logging
import os
from typing import Any, Tuple
from bson import ObjectId
import cv2
import numpy as np
from config import settings
from database.mongodb import mongo_manager

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/webp",
}


class ImageValidationError(Exception):
    """Raised when an uploaded image fails format, size, or decoding checks."""


class ImageStorageService:
    def validate_and_decode(
        self,
        filename: str,
        content_type: str | None,
        raw_bytes: bytes,
    ) -> np.ndarray:
        if not raw_bytes:
            raise ImageValidationError("Uploaded file is empty.")

        max_bytes = int(getattr(settings, "MAX_UPLOAD_SIZE_MB", 10)) * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            raise ImageValidationError(
                f"Image exceeds maximum allowed size of {getattr(settings, 'MAX_UPLOAD_SIZE_MB', 10)} MB."
            )

        ext = os.path.splitext(filename or "")[1].lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise ImageValidationError(f"Unsupported image extension '{ext}'.")

        if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise ImageValidationError(f"Unsupported content type '{content_type}'.")

        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ImageValidationError("Unable to decode image bytes.")

        return bgr

    def save_original(
        self,
        raw_bytes: bytes,
        filename: str,
        content_type: str = "image/jpeg",
    ) -> ObjectId:
        fs = mongo_manager.get_fs()
        if fs is None:
            raise RuntimeError("GridFS bucket is not initialized.")
        return fs.put(raw_bytes, filename=filename, contentType=content_type)

    def read_original(self, image_id: Any) -> Tuple[bytes, str]:
        fs = mongo_manager.get_fs()
        if fs is None:
            raise RuntimeError("GridFS bucket is not initialized.")

        oid = image_id if isinstance(image_id, ObjectId) else ObjectId(str(image_id))
        if not fs.exists(oid):
            raise FileNotFoundError(f"Image with id '{oid}' not found in GridFS.")

        grid_out = fs.get(oid)
        data = grid_out.read()
        content_type = getattr(grid_out, "contentType", None) or "image/jpeg"
        return data, content_type


image_storage = ImageStorageService()


