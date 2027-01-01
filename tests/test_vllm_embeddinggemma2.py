"""Unit tests for offline guard and vLLM EmbeddingGemma-2 client."""

from __future__ import annotations

import pytest

from app.embedders.vllm_embeddinggemma2 import VllmEmbeddingGemma2Embedder
from app.offline_guard import OfflinePolicyViolationError, validate_offline_endpoint


def test_offline_guard_blocks_public_internet() -> None:
    assert validate_offline_endpoint("http://127.0.0.1:11434", allow_lan=False) == "http://127.0.0.1:11434"
    assert validate_offline_endpoint("http://192.168.1.50:8000", allow_lan=True) == "http://192.168.1.50:8000"

    with pytest.raises(OfflinePolicyViolationError):
        validate_offline_endpoint("https://api.openai.com/v1", allow_lan=True)

    with pytest.raises(OfflinePolicyViolationError):
        validate_offline_endpoint("http://192.168.1.50:8000", allow_lan=False)


def test_vllm_embeddinggemma2_task_prompts_and_mrl() -> None:
    client = VllmEmbeddingGemma2Embedder(
        base_url="http://192.168.1.100:8000",
        model="embeddinggemma-2",
        expected_dim=256,
        allow_lan=True,
    )
    assert client._format_document_text("سلام دنیا", title="dbo.Patients#1") == "title: dbo.Patients#1 | text: سلام دنیا"
    assert client._format_query_text("درد قفسه سینه") == "task: search result | query: درد قفسه سینه"

    raw_768 = [float(i + 1) for i in range(768)]
    truncated = client._postprocess_mrl(raw_768)
    assert len(truncated) == 256
    norm = sum(x * x for x in truncated) ** 0.5
    assert abs(norm - 1.0) < 1e-5
