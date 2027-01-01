"""Core domain models and enums for the SQL Server table vectorization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class RowStatus(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    DELETED = "DELETED"


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class RunMode(str, Enum):
    """Execution modes matching RAG-2025 operational controls."""

    START_NEW = "start_new"  # Normal start (skips unchanged completed rows)
    RESUME = "resume"  # Resume strictly from paused/interrupted checkpoint
    SMART_RESTART = "smart_restart"  # Delta scan: embed only new or changed rows
    RETRY_FAILED = "retry_failed"  # Retry only FAILED rows
    FORCE_REBUILD = "force_rebuild"  # Explicit full re-embed of all selected rows


@dataclass
class TableMetadata:
    """Metadata of a source SQL Server table or view."""

    schema_name: str
    table_name: str
    table_type: str = "BASE TABLE"
    approx_row_count: int = 0
    primary_key_columns: list[str] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.schema_name}.{self.table_name}" if self.schema_name else self.table_name


@dataclass
class ColumnMetadata:
    """Metadata of a column in a source SQL Server table."""

    column_name: str
    data_type: str
    is_nullable: bool = True
    is_primary_key: bool = False
    max_length: int | None = None
    ordinal_position: int = 0


@dataclass
class SourceRowData:
    """A single row fetched from a source SQL Server table."""

    source_schema: str
    source_table: str
    row_key: str
    column_values: dict[str, Any]
    row_hash: str
    selected_columns: list[str]
    key_columns: list[str]


@dataclass
class RowVectorRecord:
    """Destination tracking record for one source table row."""

    row_vector_id: int | None
    source_schema: str
    source_table: str
    row_key: str
    selected_columns_json: str
    row_hash: str
    embedding_model: str
    vector_dim: int
    status: str = RowStatus.PENDING.value
    total_chunks: int = 0
    embedded_chunks: int = 0
    last_chunk_index: int = -1
    source_metadata_json: str | None = None
    error_message: str | None = None
    last_run_id: str | None = None


@dataclass
class ChunkPayload:
    """A single text chunk derived from a SQL row, ready to embed and persist."""

    chunk_index: int
    chunk_hash: str
    column_names: str
    content_text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class SearchResult:
    """Vector similarity search result returned from Destination SQL Server."""

    chunk_id: int
    row_vector_id: int
    source_schema: str
    source_table: str
    row_key: str
    chunk_index: int
    column_names: str
    content_text: str
    cosine_distance: float
    similarity_score: float
    source_metadata_json: str | None = None
    chunk_metadata_json: str | None = None


@dataclass
class PipelineStats:
    """Live telemetry counters emitted to the desktop GUI."""

    run_id: str = ""
    run_status: str = RunStatus.RUNNING.value
    total_tables: int = 0
    completed_tables: int = 0
    total_rows: int = 0
    processed_rows: int = 0
    skipped_rows: int = 0
    changed_rows: int = 0
    failed_rows: int = 0
    paused_rows: int = 0
    pending_rows: int = 0
    total_chunks_embedded: int = 0
    current_table: str = ""
    current_row_key: str = ""
    current_chunk: int = 0
    current_row_total_chunks: int = 0
    chunks_per_second: float = 0.0
    message: str = ""


@dataclass
class TableProgressEvent:
    """Per-table progress event for the live operations status table."""

    table_full_name: str
    selected_columns: str
    key_columns: str
    status: str
    total_rows: int = 0
    processed_rows: int = 0
    skipped_rows: int = 0
    changed_rows: int = 0
    failed_rows: int = 0
    message: str = ""
