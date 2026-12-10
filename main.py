import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from api.routes.dashboard_routes import router as dashboard_router
from api.routes.face_routes import router as face_router
from api.routes.recognition_routes import router as recognition_router
from config import settings
from services.face_detector import face_detector
from services.local_store import local_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _check_face_model_loaded() -> bool:
    loaded = getattr(face_detector, "is_loaded", None)
    if callable(loaded):
        return bool(loaded())
    if loaded is not None:
        return bool(loaded)

    for attr in ("app", "model", "_model", "_app", "face_app", "detector", "_detector"):
        if getattr(face_detector, attr, None) is not None:
            return True
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown using local disk storage."""
    logger.info("Starting Face Recognition System (Local Storage Mode)...")
    local_store.ensure_storage()

    load_fn = getattr(face_detector, "load_model", None) or getattr(
        face_detector, "initialize", None
    )
    if callable(load_fn):
        load_fn()
        logger.info("Face detection model initialized.")

    logger.info("Face Recognition System ready on local storage.")
    yield

    close_fn = getattr(face_detector, "close", None) or getattr(face_detector, "release", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            logger.exception("Error while releasing face detector resources.")

    logger.info("Face Recognition System stopped.")


app = FastAPI(
    title=getattr(settings, "APP_NAME", "Face Recognition System API"),
    description="API for local face image storage, detection, and webcam authorization.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "success": True,
        "storage_mode": "local_filesystem",
        "message": "Face Recognition System API is running.",
    }


@app.get("/api/health")
async def health():
    model_loaded = _check_face_model_loaded()
    registered_faces = len(local_store.list_faces(include_embeddings=False))
    return {
        "success": True,
        "status": "healthy" if model_loaded else "degraded",
        "storage_mode": "local_filesystem",
        "model_loaded": model_loaded,
        "registered_faces_count": registered_faces,
        "service": "Face Recognition System API",
    }


app.include_router(dashboard_router)
app.include_router(face_router)
app.include_router(recognition_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=getattr(settings, "HOST", "127.0.0.1"),
        port=int(getattr(settings, "PORT", 8000)),
        reload=False,
    )