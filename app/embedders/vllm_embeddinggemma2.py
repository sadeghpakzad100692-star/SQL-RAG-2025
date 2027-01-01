"""100% offline/intranet client for Google EmbeddingGemma 2 served via vLLM on Ubuntu Linux."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from app.embedders.base import BaseTextEmbedder, validate_and_normalize_vector
from app.offline_guard import validate_offline_endpoint

EMBEDDINGGEMMA2_NATIVE_DIM = 768
EMBEDDINGGEMMA2_VALID_MRL_DIMS = (768, 512, 256, 128)
DEFAULT_QUERY_PREFIX = "task: search result | query: "
DEFAULT_DOC_PREFIX = "title: none | text: "


class VllmEmbeddingGemma2Embedder(BaseTextEmbedder):
    """Client for `embeddinggemma-2` hosted on an offline/LAN Ubuntu Linux vLLM server."""

    def __init__(
        self,
        base_url: str,
        model: str = "embeddinggemma-2",
        api_key: str = "",
        expected_dim: int | None = EMBEDDINGGEMMA2_NATIVE_DIM,
        normalize: bool = True,
        timeout_sec: int = 120,
        allow_lan: bool = True,
        use_task_prompts: bool = True,
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        document_prefix: str = DEFAULT_DOC_PREFIX,
    ) -> None:
        self._base_url = validate_offline_endpoint(base_url, allow_lan=allow_lan)
        self._model = model.strip() or "embeddinggemma-2"
        self._api_key = api_key.strip()
        self._expected_dim = int(expected_dim) if expected_dim is not None else None
        self._normalize = normalize
        self._timeout = max(10, int(timeout_sec))
        self._use_task_prompts = use_task_prompts
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._detected_dim: int | None = self._expected_dim

    @property
    def model_name(self) -> str:
        return f"vllm:{self._model}"

    @property
    def dimension(self) -> int:
        if self._detected_dim is None:
            self._detected_dim = self.probe_dimension()
        return self._detected_dim

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _request_json(
        self,
        url: str,
        payload: dict[str, Any] | None = None,
        method: str = "POST",
    ) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._build_headers(),
            method=method,
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"خطای HTTP از سرور vLLM اوبونتو ({exc.code}) در {url}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"امکان اتصال به سرور vLLM اوبونتو در آدرس {url} وجود ندارد: {exc.reason}. "
                "مطمئن شوید سرویس vLLM روی سرور اوبونتو فعال است و پورت آن در شبکه داخلی باز می‌باشد."
            ) from exc

    def _embeddings_endpoint(self) -> str:
        if self._base_url.endswith("/v1/embeddings") or self._base_url.endswith("/embeddings"):
            return self._base_url
        if self._base_url.endswith("/v1"):
            return f"{self._base_url}/embeddings"
        return f"{self._base_url}/v1/embeddings"

    def _models_endpoint(self) -> str:
        base = self._base_url
        for suffix in ("/v1/embeddings", "/embeddings"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        if base.endswith("/v1"):
            return f"{base}/models"
        return f"{base}/v1/models"

    def list_served_models(self) -> list[str]:
        resp = self._request_json(self._models_endpoint(), payload=None, method="GET")
        items = resp.get("data", [])
        if not isinstance(items, list):
            return []
        return [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]

    def _format_document_text(self, text: str, title: str | None = None) -> str:
        if not self._use_task_prompts:
            return text
        if title and title.strip():
            if self._document_prefix == DEFAULT_DOC_PREFIX:
                return f"title: {title.strip()} | text: {text}"
        return f"{self._document_prefix}{text}"

    def _format_query_text(self, query: str) -> str:
        if not self._use_task_prompts:
            return query
        return f"{self._query_prefix}{query}"

    def _postprocess_mrl(self, raw_vec: list[float]) -> list[float]:
        vec = raw_vec
        if self._expected_dim is not None and len(vec) > self._expected_dim:
            vec = vec[: self._expected_dim]
        return validate_and_normalize_vector(
            vec,
            expected_dim=self._expected_dim,
            normalize=self._normalize,
        )

    def _call_embeddings_with_mrl_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = self._embeddings_endpoint()
        send_payload = dict(payload)

        request_truncated_dim = (
            self._expected_dim is not None
            and self._expected_dim < EMBEDDINGGEMMA2_NATIVE_DIM
        )
        if request_truncated_dim:
            send_payload["dimensions"] = self._expected_dim

        try:
            return self._request_json(endpoint, send_payload, method="POST")
        except RuntimeError as exc:
            if request_truncated_dim and ("400" in str(exc) or "dimension" in str(exc).lower()):
                send_payload.pop("dimensions", None)
                return self._request_json(endpoint, send_payload, method="POST")
            raise

    def embed_documents(
        self,
        texts: list[str],
        titles: list[str | None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        if titles is not None and len(titles) == len(texts):
            formatted = [self._format_document_text(t, title) for t, title in zip(texts, titles)]
        else:
            formatted = [self._format_document_text(t) for t in texts]

        body = self._call_embeddings_with_mrl_fallback(
            {
                "model": self._model,
                "input": formatted,
                "encoding_format": "float",
            }
        )
        items = sorted(body.get("data", []), key=lambda item: int(item.get("index", 0)))
        if len(items) != len(texts):
            raise RuntimeError(
                f"تعداد بردارهای برگشتی از vLLM ({len(items)}) با تعداد قطعات ارسالی ({len(texts)}) مطابقت ندارد."
            )

        vectors = [self._postprocess_mrl(item["embedding"]) for item in items]
        self._detected_dim = len(vectors[0])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        formatted = self._format_query_text(query)
        body = self._call_embeddings_with_mrl_fallback(
            {
                "model": self._model,
                "input": [formatted],
                "encoding_format": "float",
            }
        )
        items = body.get("data", [])
        if not items or "embedding" not in items[0]:
            raise RuntimeError(f"پاسخ نامعتبر از vLLM /v1/embeddings: {body!r}")
        vec = self._postprocess_mrl(items[0]["embedding"])
        self._detected_dim = len(vec)
        return vec
