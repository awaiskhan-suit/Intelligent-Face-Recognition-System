import logging
from typing import Any, List
import numpy as np

logger = logging.getLogger(__name__)


class FaceEmbeddingError(Exception):
    """Raised when extracting or normalizing a 512-D face embedding fails."""


class FaceEmbeddingService:
    def extract_normalized_embedding(self, face: Any) -> List[float]:
        if face is None:
            raise FaceEmbeddingError("No face object provided for embedding extraction.")

        raw_emb = getattr(face, "normed_embedding", None)
        if raw_emb is None:
            raw_emb = getattr(face, "embedding", None)

        if raw_emb is None:
            raise FaceEmbeddingError("Face object does not contain an embedding vector.")

        vec = np.asarray(raw_emb, dtype=np.float32).flatten()
        if vec.size == 0:
            raise FaceEmbeddingError("Extracted embedding vector is empty.")

        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12 or not np.isfinite(norm):
            raise FaceEmbeddingError("Embedding vector norm is invalid or zero.")

        normalized = vec / norm
        return [float(x) for x in normalized.tolist()]


face_embedding_service = FaceEmbeddingService()
