"""Factory functions for creating configured strictly offline text embedders."""

from __future__ import annotations

from app.config import EmbeddingConfig
from app.embedders.base import BaseTextEmbedder
from app.embedders.local_ollama_embedder import LocalOllamaEmbedder
from app.embedders.local_openai_compat import LocalOpenAICompatEmbedder
from app.embedders.local_st_embedder import LocalSentenceTransformerEmbedder
from app.embedders.test_embedder import DeterministicLocalTestEmbedder
from app.embedders.vllm_embeddinggemma2 import VllmEmbeddingGemma2Embedder


def create_text_embedder(
    cfg: EmbeddingConfig,
    enforce_expected_dim: bool = True,
) -> BaseTextEmbedder:
    """Instantiate the configured offline text embedder."""
    expected_dim = int(cfg.vector_dim) if enforce_expected_dim else None

    if cfg.provider == "ollama_local":
        return LocalOllamaEmbedder(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
            expected_dim=expected_dim,
            normalize=cfg.normalize_vectors,
            timeout_sec=cfg.ollama_timeout_sec,
            allow_lan=cfg.allow_lan_endpoints,
        )

    if cfg.provider == "vllm_embeddinggemma2":
        return VllmEmbeddingGemma2Embedder(
            base_url=cfg.vllm_base_url,
            model=cfg.vllm_model,
            api_key=cfg.vllm_api_key,
            expected_dim=expected_dim,
            normalize=cfg.normalize_vectors,
            timeout_sec=cfg.vllm_timeout_sec,
            allow_lan=True,
            use_task_prompts=cfg.vllm_use_task_prompts,
            query_prefix=cfg.vllm_query_prefix,
            document_prefix=cfg.vllm_document_prefix,
        )

    if cfg.provider == "sentence_transformers_local":
        return LocalSentenceTransformerEmbedder(
            model_dir=cfg.st_model_dir,
            device=cfg.st_device,
            expected_dim=expected_dim,
            normalize=cfg.normalize_vectors,
            passage_prefix=cfg.st_passage_prefix,
            query_prefix=cfg.st_query_prefix,
        )

    if cfg.provider == "openai_compat_local":
        return LocalOpenAICompatEmbedder(
            base_url=cfg.openai_compat_url,
            model=cfg.openai_compat_model,
            api_key=cfg.openai_compat_api_key,
            expected_dim=expected_dim,
            normalize=cfg.normalize_vectors,
            timeout_sec=cfg.ollama_timeout_sec,
            allow_lan=cfg.allow_lan_endpoints,
        )

    if cfg.provider == "offline_test_hash":
        return DeterministicLocalTestEmbedder(
            dim=int(cfg.vector_dim),
            normalize=cfg.normalize_vectors,
        )

    raise ValueError(f"تأمین‌کننده مدل ناشناخته است: {cfg.provider!r}")
