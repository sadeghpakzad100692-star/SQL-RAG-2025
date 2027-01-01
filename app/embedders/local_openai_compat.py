"""100% offline local OpenAI-compatible embeddings client (llama.cpp server / LM Studio / vLLM)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from app.embedders.base import BaseTextEmbedder, validate_and_normalize_vector
from app.offline_guard import validate_offline_endpoint


class LocalOpenAICompatEmbedder(BaseTextEmbedder):
    """Calls a strictly local/LAN OpenAI-compatible /v1/embeddings endpoint offline."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local-offline",
        expected_dim: int | None = None,
        normalize: bool = True,
        timeout_sec: int = 120,
        allow_lan: bool = False,
    ) -> None:
        self._base_url = validate_offline_endpoint(base_url, allow_lan=allow_lan)
        self._model = model.strip() or "local-model"
        self._api_key = api_key
        self._expected_dim = expected_dim
        self._normalize = normalize
        self._timeout = max(10, int(timeout_sec))
        self._detected_dim: int | None = expected_dim

    @property
    def model_name(self) -> str:
        return f"local_api:{self._model}"

    @property
    def dimension(self) -> int:
        if self._detected_dim is None:
            self._detected_dim = self.probe_dimension()
        return self._detected_dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        endpoint = (
            self._base_url
            if self._base_url.endswith("/embeddings")
            else f"{self._base_url}/v1/embeddings"
        )
        payload = json.dumps({"model": self._model, "input": texts}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"امکان اتصال به سرور محلی {endpoint} وجود ندارد: {exc}"
            ) from exc

        items = sorted(body.get("data", []), key=lambda item: int(item.get("index", 0)))
        if len(items) != len(texts):
            raise RuntimeError("تعداد بردارهای بازگشتی از سرور محلی با تعداد ورودی‌ها مطابقت ندارد.")

        vectors = [
            validate_and_normalize_vector(
                item["embedding"],
                expected_dim=self._expected_dim,
                normalize=self._normalize,
            )
            for item in items
        ]
        self._detected_dim = len(vectors[0])
        return vectors
