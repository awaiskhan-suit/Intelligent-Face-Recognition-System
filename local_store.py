import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BACKEND_DIR / "storage"
REGISTERED_DIR = STORAGE_DIR / "registered_faces"
SCANS_DIR = STORAGE_DIR / "scan_captures"
FACES_INDEX_FILE = STORAGE_DIR / "faces_index.json"
LOGS_FILE = STORAGE_DIR / "recognition_logs.json"


class LocalFaceStore:
    def __init__(self) -> None:
        self.ensure_storage()

    def ensure_storage(self) -> None:
        REGISTERED_DIR.mkdir(parents=True, exist_ok=True)
        SCANS_DIR.mkdir(parents=True, exist_ok=True)
        if not FACES_INDEX_FILE.exists():
            FACES_INDEX_FILE.write_text("[]", encoding="utf-8")
        if not LOGS_FILE.exists():
            LOGS_FILE.write_text("[]", encoding="utf-8")

    def _read_json(self, path: Path) -> List[Dict[str, Any]]:
        self.ensure_storage()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_json(self, path: Path, rows: List[Dict[str, Any]]) -> None:
        self.ensure_storage()
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def save_registered_face(
        self,
        name: str,
        image_bytes: bytes,
        ext: str,
        embedding: np.ndarray,
    ) -> Dict[str, Any]:
        face_id = uuid.uuid4().hex[:12]
        clean_name = "".join(
            ch for ch in name.strip() if ch.isalnum() or ch in ("_", "-")
        ) or "registered_face"
        safe_ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        filename = f"{clean_name}_{face_id}{safe_ext}"
        file_path = REGISTERED_DIR / filename
        file_path.write_bytes(image_bytes)

        now_iso = datetime.now().astimezone().isoformat()
        record = {
            "id": face_id,
            "name": clean_name,
            "filename": filename,
            "image_path": str(file_path),
            "embedding": np.asarray(embedding, dtype=np.float32).astype(float).tolist(),
            "created_at": now_iso,
        }

        rows = self._read_json(FACES_INDEX_FILE)
        rows.append(record)
        self._write_json(FACES_INDEX_FILE, rows)
        return {k: v for k, v in record.items() if k != "embedding"}

    def list_faces(self, include_embeddings: bool = False) -> List[Dict[str, Any]]:
        rows = self._read_json(FACES_INDEX_FILE)
        valid_rows: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            img_path = Path(str(row.get("image_path", "")))
            if not img_path.exists():
                continue
            if include_embeddings:
                valid_rows.append(row)
            else:
                valid_rows.append({k: v for k, v in row.items() if k != "embedding"})
        return valid_rows

    def get_all_embeddings(self) -> List[Dict[str, Any]]:
        rows = self._read_json(FACES_INDEX_FILE)
        result: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            img_path = Path(str(row.get("image_path", "")))
            emb = row.get("embedding")
            if img_path.exists() and isinstance(emb, list) and len(emb) > 0:
                result.append(
                    {
                        "id": row.get("id"),
                        "name": row.get("name"),
                        "embedding": np.asarray(emb, dtype=np.float32),
                    }
                )
        return result

    def get_face_by_id(self, face_id: str) -> Optional[Dict[str, Any]]:
        for row in self._read_json(FACES_INDEX_FILE):
            if str(row.get("id")) == str(face_id):
                return row
        return None

    def delete_face_by_id(self, face_id: str) -> bool:
        rows = self._read_json(FACES_INDEX_FILE)
        remaining: List[Dict[str, Any]] = []
        deleted = False
        for row in rows:
            if str(row.get("id")) == str(face_id):
                deleted = True
                img_path = Path(str(row.get("image_path", "")))
                if img_path.exists():
                    try:
                        img_path.unlink()
                    except OSError:
                        pass
            else:
                remaining.append(row)
        if deleted:
            self._write_json(FACES_INDEX_FILE, remaining)
        return deleted

    def log_scan(
        self,
        authorized: bool,
        matched_name: Optional[str],
        matched_face_id: Optional[str],
        similarity: float,
        threshold: float,
        scan_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        scan_id = uuid.uuid4().hex[:12]
        scan_path_str = ""
        if scan_bytes:
            scan_file = SCANS_DIR / f"scan_{scan_id}.jpg"
            scan_file.write_bytes(scan_bytes)
            scan_path_str = str(scan_file)

        now_iso = datetime.now().astimezone().isoformat()
        entry = {
            "id": scan_id,
            "authorized": bool(authorized),
            "status": "AUTHORIZED" if authorized else "UNAUTHORIZED",
            "recognition_status": "match_found" if authorized else "unknown_person",
            "matched_name": matched_name or "Unknown",
            "matched_face_id": matched_face_id or "",
            "similarity_score": round(float(similarity), 4),
            "threshold": round(float(threshold), 4),
            "scan_image_path": scan_path_str,
            "created_at": now_iso,
        }

        logs = self._read_json(LOGS_FILE)
        logs.insert(0, entry)
        self._write_json(LOGS_FILE, logs[:500])
        return entry

    def list_scan_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self._read_json(LOGS_FILE)[:limit]

    def clear_scan_logs(self) -> int:
        logs = self._read_json(LOGS_FILE)
        count = len(logs)
        self._write_json(LOGS_FILE, [])
        for scan_file in SCANS_DIR.iterdir():
            if scan_file.is_file():
                try:
                    scan_file.unlink()
                except OSError:
                    pass
        return count

    def get_dashboard_stats(self) -> Dict[str, Any]:
        faces = self.list_faces(include_embeddings=False)
        logs = self._read_json(LOGS_FILE)
        today_str = datetime.now().astimezone().date().isoformat()

        today_registered = sum(
            1 for f in faces if str(f.get("created_at", "")).startswith(today_str)
        )
        recognized_count = sum(1 for log in logs if log.get("authorized") is True)
        unauthorized_count = sum(1 for log in logs if log.get("authorized") is False)

        daily_counts: Dict[str, Dict[str, int]] = {}
        for log in logs:
            day = str(log.get("created_at", ""))[:10]
            if not day:
                continue
            bucket = daily_counts.setdefault(day, {"authorized": 0, "unauthorized": 0})
            if log.get("authorized") is True:
                bucket["authorized"] += 1
            else:
                bucket["unauthorized"] += 1

        chart_days = sorted(daily_counts.keys())[-7:]
        chart_series = [
            {
                "date": d,
                "authorized": daily_counts[d]["authorized"],
                "unauthorized": daily_counts[d]["unauthorized"],
            }
            for d in chart_days
        ]

        return {
            "total_registered_faces": len(faces),
            "today_registered_faces": today_registered,
            "recognized_faces_count": recognized_count,
            "unauthorized_faces_count": unauthorized_count,
            "total_scans": len(logs),
            "summary_chart": {
                "labels": [
                    "Total Registered",
                    "Today Registered",
                    "Recognized (Authorized)",
                    "Unauthorized",
                ],
                "values": [
                    len(faces),
                    today_registered,
                    recognized_count,
                    unauthorized_count,
                ],
            },
            "chart_series": chart_series,
            "recent_scans": logs[:15],
            "recent_uploads": list(reversed(faces[-10:])),
        }


local_store = LocalFaceStore()