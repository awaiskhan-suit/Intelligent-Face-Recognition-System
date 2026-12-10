
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import requests


class ApiClientError(Exception):
    """Raised when a backend request fails or returns an error payload."""


class FaceApiClient:
    """HTTP client communicating with the local FastAPI backend."""

    SETTINGS_FILE = os.path.join(
        os.path.expanduser("~"),
        ".face_recognition_desktop_config.json"
    )

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout: int = 30
    ) -> None:

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        self._load_saved_config()

    # =========================================================
    # CONFIGURATION
    # =========================================================

    def _load_saved_config(self) -> None:

        if not os.path.exists(self.SETTINGS_FILE):
            return

        try:
            with open(self.SETTINGS_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

            if (
                isinstance(data, dict)
                and isinstance(data.get("base_url"), str)
                and data["base_url"].strip()
            ):
                self.base_url = data["base_url"].strip().rstrip("/")

        except (OSError, ValueError):
            pass

    def save_base_url(self, url: str) -> None:

        cleaned = url.strip().rstrip("/")

        if not cleaned.startswith(("http://", "https://")):
            raise ApiClientError("Please enter a valid HTTP or HTTPS URL.")

        self.base_url = cleaned

        try:
            with open(self.SETTINGS_FILE, "w", encoding="utf-8") as file:
                json.dump(
                    {"base_url": cleaned},
                    file,
                    indent=2
                )

        except OSError as exc:
            raise ApiClientError(
                f"Failed to save client configuration: {exc}"
            ) from exc

    # =========================================================
    # CENTRAL REQUEST HANDLER
    # =========================================================

    def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any
    ) -> Any:

        url = f"{self.base_url}{path}"

        kwargs.setdefault("timeout", self.timeout)

        try:

            response = requests.request(
                method,
                url,
                **kwargs
            )

        except requests.RequestException as exc:

            raise ApiClientError(
                f"Cannot reach FastAPI backend at "
                f"{self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:

            detail = f"HTTP {response.status_code}"

            try:
                body = response.json()

                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])

            except ValueError:

                if response.text:
                    detail = response.text[:300]

            raise ApiClientError(detail)

        if response.status_code == 204 or not response.content:
            return {}

        if "application/json" in response.headers.get(
            "content-type", ""
        ).lower():

            try:
                return response.json()

            except ValueError as exc:
                raise ApiClientError(
                    "Backend returned invalid JSON."
                ) from exc

        return response.content

    # =========================================================
    # HEALTH CHECK
    # =========================================================

    def health(self) -> Dict[str, Any]:

        return self._request(
            "GET",
            "/api/health"
        )

    # =========================================================
    # DASHBOARD
    # =========================================================

    def dashboard_stats(self) -> Dict[str, Any]:

        return self._request(
            "GET",
            "/api/dashboard/stats"
        )

    # =========================================================
    # IMAGE MIME TYPE
    # =========================================================

    @staticmethod
    def _get_mime_type(file_path: str) -> str:

        mime_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }

        extension = os.path.splitext(file_path)[1].lower()

        mime = mime_map.get(extension)

        if not mime:
            raise ApiClientError(
                f"Unsupported image format: {extension}"
            )

        return mime

    # =========================================================
    # REGISTER FACE IMAGE
    # =========================================================

    def upload_face(
        self,
        file_path: str
    ) -> Dict[str, Any]:

        if not os.path.isfile(file_path):
            raise ApiClientError("Selected image file does not exist.")

        mime = self._get_mime_type(file_path)

        with open(file_path, "rb") as file:

            files = {
                "file": (
                    os.path.basename(file_path),
                    file,
                    mime
                )
            }

            return self._request(
                "POST",
                "/api/faces/upload",
                files=files
            )

    def upload_face_bytes(
        self,
        image_bytes: bytes,
        filename: str = "webcam_register.jpg",
        mime_type: str = "image/jpeg"
    ) -> Dict[str, Any]:

        if not image_bytes:
            raise ApiClientError("Image data is empty.")

        files = {
            "file": (
                filename,
                image_bytes,
                mime_type
            )
        }

        return self._request(
            "POST",
            "/api/faces/upload",
            files=files
        )

    # =========================================================
    # FACE RECOGNITION
    # =========================================================

    def recognize_face(
        self,
        file_path: str,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:

        if not os.path.isfile(file_path):
            raise ApiClientError("Selected image file does not exist.")

        mime = self._get_mime_type(file_path)

        params: Dict[str, Any] = {}

        if threshold is not None:
            params["threshold"] = threshold

        with open(file_path, "rb") as file:

            files = {
                "file": (
                    os.path.basename(file_path),
                    file,
                    mime
                )
            }

            return self._request(
                "POST",
                "/api/faces/recognize",
                files=files,
                params=params
            )

    def recognize_face_bytes(
        self,
        image_bytes: bytes,
        threshold: Optional[float] = None,
        filename: str = "webcam_capture.jpg",
        mime_type: str = "image/jpeg"
    ) -> Dict[str, Any]:

        if not image_bytes:
            raise ApiClientError("Image data is empty.")

        params: Dict[str, Any] = {}

        if threshold is not None:
            params["threshold"] = threshold

        files = {
            "file": (
                filename,
                image_bytes,
                mime_type
            )
        }

        return self._request(
            "POST",
            "/api/faces/recognize",
            files=files,
            params=params
        )

    # =========================================================
    # FACE GALLERY
    # =========================================================

    def list_faces(
        self,
        record_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:

        params = {}

        if record_id and record_id.strip():
            params["record_id"] = record_id.strip()

        data = self._request(
            "GET",
            "/api/faces",
            params=params
        )

        if isinstance(data, dict):
            return data.get("items", [])

        return []

    # =========================================================
    # GET STORED FACE IMAGE
    # =========================================================

    def get_face_image_bytes(
        self,
        face_id: str
    ) -> Tuple[bytes, str]:

        url = f"{self.base_url}/api/faces/{face_id}/image"

        try:

            response = requests.get(
                url,
                timeout=self.timeout
            )

        except requests.RequestException as exc:

            raise ApiClientError(
                f"Failed to fetch stored image: {exc}"
            ) from exc

        if response.status_code >= 400:

            raise ApiClientError(
                f"Image fetch failed (HTTP {response.status_code})"
            )

        return (
            response.content,
            response.headers.get("content-type", "image/jpeg")
        )

    # =========================================================
    # DELETE FACE RECORD
    # =========================================================

    def delete_face(
        self,
        face_id: str
    ) -> Dict[str, Any]:

        return self._request(
            "DELETE",
            f"/api/faces/{face_id}"
        )

    # =========================================================
    # RECOGNITION HISTORY
    # =========================================================

    def get_history(
        self,
        limit: int = 100
    ) -> List[Dict[str, Any]]:

        data = self._request(
            "GET",
            "/api/recognition/history",
            params={"limit": limit}
        )

        if isinstance(data, dict):
            return data.get("items", [])

        return []

    # =========================================================
    # GET SETTINGS
    # =========================================================

    def get_settings(self) -> Dict[str, Any]:

        return self._request(
            "GET",
            "/api/settings"
        )

    # =========================================================
    # UPDATE SETTINGS
    # =========================================================

    def update_settings(
        self,
        payload: Dict[str, Any]
    ) -> Dict[str, Any]:

        return self._request(
            "PUT",
            "/api/settings",
            json=payload
        )
