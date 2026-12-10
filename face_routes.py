from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel

from config import settings
from services.face_detector import FaceDetectionError, face_detector
from services.face_embedding import FaceEmbeddingError, face_embedding_service
from services.face_recognizer import face_recognizer_service
from services.image_storage import ImageValidationError, image_storage
from services.local_store import local_store

router = APIRouter(prefix="/api/faces", tags=["Faces"])


class UploadFaceResponse(BaseModel):
    id: str
    image_id: str
    name: str
    created_at: str
    embedding_dimension: int
    message: str


class RecognizeFaceResponse(BaseModel):
    authorized: bool
    status: str
    match_found: bool
    recognition_status: str
    matched_name: Optional[str] = None
    similarity_score: float
    similarity_percentage: float
    threshold_used: float
    matched_face_id: Optional[str] = None
    log_id: str


@router.post("/upload", response_model=UploadFaceResponse, status_code=status.HTTP_201_CREATED)
async def upload_and_register_face(
    file: UploadFile = File(...),
    name: Optional[str] = Query(default=None),
) -> UploadFaceResponse:
    raw_bytes = await file.read()
    filename = file.filename or "upload.jpg"
    try:
        bgr = image_storage.validate_and_decode(
            filename=filename,
            content_type=file.content_type,
            raw_bytes=raw_bytes,
        )
        face = face_detector.detect_single_face(bgr)
        raw_embedding = face_embedding_service.extract_normalized_embedding(face)
        emb_array = np.asarray(raw_embedding, dtype=np.float32)
    except ImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FaceDetectionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except FaceEmbeddingError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    existing = local_store.get_all_embeddings()
    dup_threshold = getattr(settings, "DUPLICATE_SIMILARITY_THRESHOLD", 0.75)
    is_dup, dup_id, dup_score = face_recognizer_service.find_best_match(
        emb_array, existing, threshold=dup_threshold
    )
    if is_dup:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Duplicate face detected (matches existing record {dup_id} "
                f"with similarity {dup_score * 100:.2f}%)."
            ),
        )

    person_label = (name or Path(filename).stem or "registered_face").strip()
    ext = Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        ext = ".jpg"

    record = local_store.save_registered_face(
        name=person_label,
        image_bytes=raw_bytes,
        ext=ext,
        embedding=emb_array,
    )
    return UploadFaceResponse(
        id=record["id"],
        image_id=record["filename"],
        name=record["name"],
        created_at=record["created_at"],
        embedding_dimension=int(emb_array.shape[0]),
        message="Face embedding and original image saved locally.",
    )


@router.post("/recognize", response_model=RecognizeFaceResponse)
async def recognize_face(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
) -> RecognizeFaceResponse:
    raw_bytes = await file.read()
    filename = file.filename or "query.jpg"
    try:
        bgr = image_storage.validate_and_decode(
            filename=filename,
            content_type=file.content_type,
            raw_bytes=raw_bytes,
        )
        face = face_detector.detect_single_face(bgr)
        raw_query_emb = face_embedding_service.extract_normalized_embedding(face)
        query_emb = np.asarray(raw_query_emb, dtype=np.float32)
    except ImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FaceDetectionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except FaceEmbeddingError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    default_thresh = getattr(settings, "SIMILARITY_THRESHOLD", 0.50)
    active_threshold = float(threshold) if threshold is not None else float(default_thresh)

    stored = local_store.get_all_embeddings()
    name_lookup = {
        str(item.get("id")): str(item.get("name") or item.get("filename") or item.get("id"))
        for item in local_store.list_faces(include_embeddings=False)
    }

    matched, matched_id, best_score = face_recognizer_service.find_best_match(
        query_embedding=query_emb,
        stored_records=stored,
        threshold=active_threshold,
    )
    is_authorized = bool(matched and matched_id)
    status_badge = "AUTHORIZED" if is_authorized else "UNAUTHORIZED"
    status_label = "match_found" if is_authorized else "unknown_person"
    matched_name = name_lookup.get(str(matched_id), str(matched_id)) if is_authorized else None

    log_doc = local_store.log_scan(
        authorized=is_authorized,
        matched_name=matched_name,
        matched_face_id=str(matched_id) if is_authorized else None,
        similarity=max(0.0, float(best_score)),
        threshold=active_threshold,
        scan_bytes=raw_bytes,
    )

    clamped_score = max(0.0, float(best_score))
    return RecognizeFaceResponse(
        authorized=is_authorized,
        status=status_badge,
        match_found=is_authorized,
        recognition_status=status_label,
        matched_name=matched_name,
        similarity_score=round(clamped_score, 6),
        similarity_percentage=round(clamped_score * 100.0, 2),
        threshold_used=active_threshold,
        matched_face_id=str(matched_id) if is_authorized else None,
        log_id=log_doc["id"],
    )


@router.get("")
async def get_stored_faces(record_id: Optional[str] = Query(default=None)) -> dict:
    items = local_store.list_faces(include_embeddings=False)
    if record_id:
        items = [item for item in items if str(item.get("id")) == record_id]
    return {"count": len(items), "items": items}


@router.get("/{face_id}/image")
async def get_face_image(face_id: str) -> Response:
    record = local_store.get_face_by_id(face_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Face record not found.")

    img_path = Path(str(record.get("image_path", "")))
    if not img_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Local image file missing.")

    suffix = img_path.suffix.lower()
    media_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }
    return Response(content=img_path.read_bytes(), media_type=media_map.get(suffix, "image/jpeg"))


@router.delete("/{face_id}")
async def delete_face_record(face_id: str) -> dict:
    removed = local_store.delete_face_by_id(face_id)
    if not removed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Face record not found.")
    return {"deleted": True, "id": face_id}