"""Embedding wrapper — sentence-transformers + offline hash fallback."""
from __future__ import annotations

import hashlib
import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    _HAS_ST = True
except Exception:  # pragma: no cover
    _HAS_ST = False


class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 device="cpu", batch_size=32):
        self.model_name = model_name
        self.batch_size = batch_size
        if _HAS_ST:
            try:
                self.model: Optional[SentenceTransformer] = SentenceTransformer(model_name, device=device)
                self.dim = int(self.model.get_sentence_embedding_dimension())
                self.online = True
                logger.info("Embedder online: %s dim=%d", model_name, self.dim)
                return
            except Exception as e:  # pragma: no cover
                logger.warning("ST load failed (%s) — using hash stub.", e)
        self.model = None
        self.online = False
        self.dim = 256

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.online and self.model is not None:
            v = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return v.astype(np.float32)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in (t or "").lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i]) + 1e-8
            out[i] /= n
        return out
