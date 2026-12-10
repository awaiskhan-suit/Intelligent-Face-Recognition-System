from datetime import datetime
from typing import Any, Dict, List

from fastapi import APIRouter, Query
from services.local_store import local_store

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


def _build_default_response() -> Dict[str, Any]:
    today_str = datetime.now().astimezone().date().isoformat()
    return {
        "success": True,
        "storage_mode": "local_filesystem",
        "date": today_str,
        "total_registered_faces": 0,
        "today_registered_faces": 0,
        "recognized_faces_count": 0,
        "unauthorized_faces_count": 0,
        "total_scans": 0,
        "summary_chart": {
            "labels": [
                "Total Registered",
                "Today Registered",
                "Recognized (Authorized)",
                "Unauthorized",
            ],
            "values": [0, 0, 0, 0],
        },
        "chart_series": [],
        "recent_scans": [],
        "recent_uploads": [],
    }


def _normalize_dashboard_payload(
    raw_stats: Dict[str, Any],
    recent_limit: int = 15,
) -> Dict[str, Any]:
    base = _build_default_response()
    if not isinstance(raw_stats, dict):
        return base

    total_registered = int(
        raw_stats.get(
            "total_registered_faces",
            raw_stats.get("total_stored_faces", 0),
        )
        or 0
    )
    today_registered = int(
        raw_stats.get("today_registered_faces", 0) or 0
    )
    recognized_count = int(
        raw_stats.get(
            "recognized_faces_count",
            raw_stats.get("successful_matches", 0),
        )
        or 0
    )
    unauthorized_count = int(
        raw_stats.get(
            "unauthorized_faces_count",
            raw_stats.get("unknown_face_attempts", 0),
        )
        or 0
    )

    raw_scans: List[Dict[str, Any]] = list(
        raw_stats.get("recent_scans")
        or raw_stats.get("recent_recognition_activity")
        or []
    )

    normalized_scans: List[Dict[str, Any]] = []
    for entry in raw_scans[:recent_limit]:
        if not isinstance(entry, dict):
            continue
        is_authorized = bool(
            entry.get("authorized")
            if "authorized" in entry
            else entry.get("recognition_status") == "match_found"
            or entry.get("status") == "AUTHORIZED"
        )
        normalized_scans.append(
            {
                "id": entry.get("id", ""),
                "authorized": is_authorized,
                "status": "AUTHORIZED" if is_authorized else "UNAUTHORIZED",
                "matched_name": entry.get("matched_name") or "Unknown",
                "matched_face_id": entry.get("matched_face_id") or "",
                "similarity_score": float(entry.get("similarity_score", 0.0) or 0.0),
                "threshold": float(entry.get("threshold", 0.5) or 0.5),
                "scan_image_path": entry.get("scan_image_path") or "",
                "created_at": entry.get("created_at") or "",
            }
        )

    total_scans = int(
        raw_stats.get("total_scans")
        if raw_stats.get("total_scans") is not None
        else len(raw_scans)
    )

    chart_series = list(raw_stats.get("chart_series") or [])
    recent_uploads = list(raw_stats.get("recent_uploads") or [])

    return {
        "success": True,
        "storage_mode": "local_filesystem",
        "date": raw_stats.get("date") or base["date"],
        "total_registered_faces": total_registered,
        "today_registered_faces": today_registered,
        "recognized_faces_count": recognized_count,
        "unauthorized_faces_count": unauthorized_count,
        "total_scans": total_scans,
        "summary_chart": {
            "labels": [
                "Total Registered",
                "Today Registered",
                "Recognized (Authorized)",
                "Unauthorized",
            ],
            "values": [
                total_registered,
                today_registered,
                recognized_count,
                unauthorized_count,
            ],
        },
        "chart_series": chart_series,
        "recent_scans": normalized_scans,
        "recent_uploads": recent_uploads,
    }


@router.get("/stats")
def get_dashboard_stats(
    recent_limit: int = Query(default=15, ge=1, le=100),
) -> Dict[str, Any]:
    """
    Return face registration counts, today's registration count,
    authorized/recognized face count, graph series, and recent scanned faces
    from local storage.
    """
    get_stats_fn = getattr(local_store, "get_dashboard_stats", None)
    raw_stats = get_stats_fn() if callable(get_stats_fn) else {}
    return _normalize_dashboard_payload(raw_stats, recent_limit=recent_limit)


@router.get("/recent-scans")
def get_recent_scans(
    limit: int = Query(default=15, ge=1, le=100),
) -> Dict[str, Any]:
    """
    Return recent scanned faces with AUTHORIZED / UNAUTHORIZED status.
    """
    payload = get_dashboard_stats(recent_limit=limit)
    return {
        "success": True,
        "count": len(payload["recent_scans"]),
        "recent_scans": payload["recent_scans"],
    }