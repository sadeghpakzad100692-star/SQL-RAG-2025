"""Base abstractions and vector normalization utilities for offline text embedders."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod


def validate_and_normalize_vector(
    vec: list[float],
    expected_dim: int | None = None,
    normalize: bool = True,
) -> list[float]:
    """Ensure every vector element is finite float32-safe and optionally L2-normalized."""
    if not vec:
        raise ValueError("بردار خروجی مدل خالی است.")

    cleaned: list[float] = []
    for val in vec:
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"مقدار نامعتبر (NaN/Inf) در بردار تولیدشده مشاهده شد: {val!r}")
        cleaned.append(fval)

    if expected_dim is not None and len(cleaned) != expected_dim:
        raise ValueError(
            f"عدم تطابق بُعد بردار: مدل بُعد {len(cleaned)} برگرداند اما جدول SQL Server "
            f"برای بُعد {expected_dim} تنظیم شده است."
        )

    if normalize:
        norm = math.sqrt(sum(x * x for x in cleaned))
        if norm > 1e-12:
            cleaned = [x / norm for x in cleaned]

    return cleaned


class BaseTextEmbedder(ABC):
    """Abstract base class for strictly offline text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical model identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this embedder."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate numeric embedding vectors for a batch of text chunks."""

    def embed_query(self, query: str) -> list[float]:
        """Generate a numeric embedding vector for a search query."""
        return self.embed_documents([query])[0]

    def probe_dimension(self) -> int:
        """Run a lightweight offline test embedding and return detected dimension."""
        vec = self.embed_query("تست بررسی بُعد بردار")
        return len(vec)
