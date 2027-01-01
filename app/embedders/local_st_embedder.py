"""100% offline local Sentence-Transformers / HuggingFace folder embedder."""

from __future__ import annotations

from pathlib import Path

from app.embedders.base import BaseTextEmbedder, validate_and_normalize_vector
from app.offline_guard import enforce_offline_environment


class LocalSentenceTransformerEmbedder(BaseTextEmbedder):
    """Loads a pre-downloaded embedding model strictly from a local folder (zero internet access)."""

    def __init__(
        self,
        model_dir: str,
        device: str = "auto",
        expected_dim: int | None = None,
        normalize: bool = True,
        passage_prefix: str = "",
        query_prefix: str = "",
    ) -> None:
        enforce_offline_environment()

        local_path = Path(model_dir).expanduser()
        if not model_dir.strip() or not local_path.exists() or not local_path.is_dir():
            raise FileNotFoundError(
                f"پوشه مدل آفلاین یافت نشد: {model_dir!r}. "
                "در حالت کاملاً آفلاین، مسیر پوشه محلی مدل (شامل config.json و وزن‌ها) باید وجود داشته باشد."
            )

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "بسته sentence-transformers نصب نیست. برای استفاده از پوشه مدل محلی، "
                "requirements-optional-ml.txt را نصب کنید یا از Ollama محلی استفاده نمایید."
            ) from exc

        resolved_device = None if device == "auto" else device
        self._model_dir = str(local_path.resolve())
        self._model_id = f"st_local:{local_path.name}"
        self._normalize = normalize
        self._passage_prefix = passage_prefix
        self._query_prefix = query_prefix
        self._expected_dim = expected_dim

        self._model = SentenceTransformer(
            self._model_dir,
            device=resolved_device,
            local_files_only=True,
        )
        dim = self._model.get_sentence_embedding_dimension()
        self._dim = int(dim) if dim is not None else int(expected_dim or 0)
        if expected_dim is not None and self._dim and self._dim != expected_dim:
            raise ValueError(
                f"بُعد مدل محلی ({self._dim}) با بُعد تنظیم‌شده در SQL Server ({expected_dim}) متفاوت است."
            )

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        if self._dim <= 0:
            self._dim = self.probe_dimension()
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [f"{self._passage_prefix}{t}" for t in texts] if self._passage_prefix else texts
        matrix = self._model.encode(
            prefixed,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [
            validate_and_normalize_vector(
                row.tolist(),
                expected_dim=self._expected_dim,
                normalize=self._normalize,
            )
            for row in matrix
        ]

    def embed_query(self, query: str) -> list[float]:
        prefixed = f"{self._query_prefix}{query}" if self._query_prefix else query
        vec = self._model.encode(
            [prefixed],
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return validate_and_normalize_vector(
            vec.tolist(),
            expected_dim=self._expected_dim,
            normalize=self._normalize,
        )
