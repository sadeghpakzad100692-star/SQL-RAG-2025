"""100% offline local Ollama text embedder using stdlib HTTP."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from app.embedders.base import BaseTextEmbedder, validate_and_normalize_vector
from app.offline_guard import validate_offline_endpoint


def _post_local_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"خطای HTTP از Ollama محلی ({exc.code}): {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"امکان اتصال به سرویس محلی Ollama در آدرس {url} وجود ندارد: {exc.reason}. "
            "مطمئن شوید سرویس Ollama به صورت آفلاین در حال اجرا است."
        ) from exc


class LocalOllamaEmbedder(BaseTextEmbedder):
    """Calls a strictly local/LAN Ollama instance (/api/embed with /api/embeddings fallback)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        expected_dim: int | None = None,
        normalize: bool = True,
        timeout_sec: int = 120,
        allow_lan: bool = False,
    ) -> None:
        self._base_url = validate_offline_endpoint(base_url, allow_lan=allow_lan)
        self._model = model.strip()
        if not self._model:
            raise ValueError("نام مدل Ollama نباید خالی باشد.")
        self._expected_dim = expected_dim
        self._normalize = normalize
        self._timeout = max(10, int(timeout_sec))
        self._detected_dim: int | None = expected_dim

    @property
    def model_name(self) -> str:
        return f"ollama:{self._model}"

    @property
    def dimension(self) -> int:
        if self._detected_dim is None:
            self._detected_dim = self.probe_dimension()
        return self._detected_dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            resp = _post_local_json(
                f"{self._base_url}/api/embed",
                {"model": self._model, "input": texts},
                timeout=self._timeout,
            )
            raw_embeddings = resp.get("embeddings")
            if isinstance(raw_embeddings, list) and len(raw_embeddings) == len(texts):
                vectors = [
                    validate_and_normalize_vector(
                        vec,
                        expected_dim=self._expected_dim,
                        normalize=self._normalize,
                    )
                    for vec in raw_embeddings
                ]
                self._detected_dim = len(vectors[0])
                return vectors
        except RuntimeError as exc:
            if "404" not in str(exc):
                raise

        vectors = []
        for text in texts:
            resp = _post_local_json(
                f"{self._base_url}/api/embeddings",
                {"model": self._model, "prompt": text},
                timeout=self._timeout,
            )
            raw_vec = resp.get("embedding")
            if not isinstance(raw_vec, list):
                raise RuntimeError(f"پاسخ نامعتبر از Ollama /api/embeddings: {resp!r}")
            vec = validate_and_normalize_vector(
                raw_vec,
                expected_dim=self._expected_dim,
                normalize=self._normalize,
            )
            self._detected_dim = len(vec)
            vectors.append(vec)
        return vectors
