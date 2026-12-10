from fastapi import APIRouter, Query
from services.local_store import local_store

router = APIRouter(prefix="/api/history", tags=["Recognition History"])


@router.get("")
async def get_recognition_history(limit: int = Query(default=100, ge=1, le=1000)) -> dict:
    items = local_store.list_scan_logs(limit=limit)
    return {"count": len(items), "items": items}


@router.delete("")
async def clear_recognition_history() -> dict:
    deleted_count = local_store.clear_scan_logs()
    return {"cleared": True, "deleted_count": deleted_count}