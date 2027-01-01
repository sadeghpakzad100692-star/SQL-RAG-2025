"""Deterministic 100% offline local test embedder (for dry-run & pipeline testing)."""

from __future__ import annotations

import hashlib
import math
import re

from app.embedders.base import BaseTextEmbedder, validate_and_normalize_vector

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


class DeterministicLocalTestEmbedder(BaseTextEmbedder):
    """Zero-dependency offline test embedder producing deterministic normalized float32 vectors."""

    def __init__(self, dim: int = 384, normalize: bool = True) -> None:
        if not (8 <= int(dim) <= 1998):
            raise ValueError("بُعد بردار تست باید بین 8 تا 1998 باشد.")
        self._dim = int(dim)
        self._normalize = normalize

    @property
    def model_name(self) -> str:
        return f"offline_test_hash:{self._dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _TOKEN_RE.findall((text or "").lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"g:{tok[i : i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            vec[0] = 1.0
        return validate_and_normalize_vector(
            vec,
            expected_dim=self._dim,
            normalize=self._normalize,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]
