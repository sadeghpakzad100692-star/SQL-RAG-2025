"""Abstract repository interface for SQL Server 2025 vector storage & SQLite test storage."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from app.models import ChunkPayload, RowVectorRecord, SearchResult


def format_vector_json(vec: list[float]) -> str:
    """Serialize float vector to compact JSON array accepted by SQL Server 2025 CAST(... AS VECTOR(n))."""
    return json.dumps([round(float(x), 7) for x in vec], separators=(",", ":"))


class VectorStoreRepository(ABC):
    """Abstract destination storage contract for SQL table row embeddings."""

    @abstractmethod
    def test_connection(self) -> tuple[bool, str]:
        """Verify destination DB connectivity (and native VECTOR support on SQL Server 2025)."""

    @abstractmethod
    def ensure_schema(self, vector_dim: int) -> None:
        """Create or validate vector tables, view, and search stored procedure."""

    def generate_ddl_script(self) -> str:
        """Return full T-SQL DDL script for review / SSMS execution."""
        return ""

    @abstractmethod
    def create_run(
        self,
        run_id: str,
        source_server: str,
        source_database: str,
        selected_tables_json: str,
        embedding_provider: str,
        embedding_model: str,
        vector_dim: int,
        chunk_size: int,
        chunk_overlap: int,
        total_rows: int,
        notes: str = "",
    ) -> None:
        ...

    @abstractmethod
    def update_run(
        self,
        run_id: str,
        status: str,
        total_rows: int | None = None,
        processed_rows: int | None = None,
        skipped_rows: int | None = None,
        changed_rows: int | None = None,
        failed_rows: int | None = None,
        notes: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def get_latest_resumable_run(self) -> dict[str, Any] | None:
        ...

    @abstractmethod
    def get_row_record(
        self,
        source_schema: str,
        source_table: str,
        row_key: str,
        embedding_model: str,
    ) -> RowVectorRecord | None:
        ...

    @abstractmethod
    def get_table_row_map(
        self,
        source_schema: str,
        source_table: str,
        embedding_model: str,
    ) -> dict[str, RowVectorRecord]:
        """Bulk-load all existing tracking records for one table & model keyed by row_key."""

    @abstractmethod
    def upsert_row_record(self, rec: RowVectorRecord) -> int:
        ...

    @abstractmethod
    def delete_row_chunks(self, row_vector_id: int) -> None:
        ...

    @abstractmethod
    def save_chunk_batch_and_checkpoint(
        self,
        row_vector_id: int,
        source_schema: str,
        source_table: str,
        row_key: str,
        chunks: list[ChunkPayload],
        embedding_model: str,
        new_last_chunk_index: int,
        embedded_chunks_count: int,
        total_chunks: int,
        status: str,
        source_metadata_json: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def mark_row_status(
        self,
        row_vector_id: int,
        status: str,
        error_message: str | None = None,
        source_metadata_json: str | None = None,
        total_chunks: int | None = None,
        embedded_chunks: int | None = None,
        last_chunk_index: int | None = None,
    ) -> None:
        ...

    @abstractmethod
    def mark_missing_rows_deleted(
        self,
        source_schema: str,
        source_table: str,
        embedding_model: str,
        active_row_keys: set[str],
    ) -> int:
        ...

    @abstractmethod
    def list_rows_by_status(
        self,
        embedding_model: str,
        statuses: list[str],
    ) -> list[RowVectorRecord]:
        ...

    @abstractmethod
    def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        source_table: str | None = None,
        source_schema: str | None = None,
        max_distance: float | None = None,
    ) -> list[SearchResult]:
        ...

    @abstractmethod
    def get_summary_counts(self, embedding_model: str | None = None) -> dict[str, int]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...
