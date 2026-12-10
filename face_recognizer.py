
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class FaceRecognizerService:

    def compute_cosine_similarity(
        self,
        emb_a: List[float],
        emb_b: List[float]
    ) -> float:

        a = np.asarray(emb_a, dtype=np.float32).flatten()
        b = np.asarray(emb_b, dtype=np.float32).flatten()

        if a.size == 0 or b.size == 0 or a.size != b.size:
            return -1.0

        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            return -1.0

        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))

        if norm_a <= 1e-12 or norm_b <= 1e-12:
            return -1.0

        score = float(np.dot(a / norm_a, b / norm_b))

        return max(-1.0, min(1.0, score))

    def find_best_match(
        self,
        query_embedding: List[float],
        stored_records: List[Dict[str, Any]],
        threshold: float = 0.50,
    ) -> Tuple[bool, Optional[str], float]:

        best_score = -1.0
        best_id: Optional[str] = None

        for rec in stored_records:

            candidate_emb = rec.get("embedding")

            # Correctly handle None, lists, and NumPy arrays.
            if candidate_emb is None:
                continue

            candidate_array = np.asarray(candidate_emb)

            if candidate_array.size == 0:
                continue

            score = self.compute_cosine_similarity(
                query_embedding,
                candidate_array
            )

            if score > best_score:

                best_score = score

                rec_id = rec.get("id") or rec.get("_id")

                best_id = (
                    str(rec_id)
                    if rec_id is not None
                    else None
                )

        is_match = bool(
            best_id is not None and best_score >= threshold
        )

        logger.info(
            "Face matching completed. Match: %s, Score: %.4f",
            is_match,
            best_score
        )

        return (
            is_match,
            best_id if is_match else None,
            best_score
        )


face_recognizer_service = FaceRecognizerService()
