"""Abstract base interface for reading schemas, tables, columns, and rows from a Source DB."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from app.config import TableSelectionConfig
from app.models import ColumnMetadata, SourceRowData, TableMetadata


def build_row_key(key_columns: list[str], row_dict: dict[str, Any], fallback_index: int) -> str:
    """Build a deterministic canonical string key for a source SQL row."""
    if not key_columns:
        return f"__row_{fallback_index}"
    if len(key_columns) == 1:
        val = row_dict.get(key_columns[0])
        return "" if val is None else str(val)
    parts = [f"{col}={'' if row_dict.get(col) is None else row_dict.get(col)}" for col in key_columns]
    return "|".join(parts)


class SqlSourceReader(ABC):
    """Abstract reader for discovering and streaming rows from a Source SQL database."""

    @abstractmethod
    def test_connection(self) -> tuple[bool, str]:
        """Verify connectivity to the source database."""

    @abstractmethod
    def list_tables(self, include_views: bool = False) -> list[TableMetadata]:
        """List user tables (and optionally views) with approximate row counts and PK columns."""

    @abstractmethod
    def list_columns(self, schema_name: str, table_name: str) -> list[ColumnMetadata]:
        """List all columns of a given table with data types and primary-key flags."""

    @abstractmethod
    def count_rows(self, selection: TableSelectionConfig) -> int:
        """Count total rows matching a table selection (including optional WHERE clause)."""

    @abstractmethod
    def iter_rows(
        self,
        selection: TableSelectionConfig,
        batch_size: int = 500,
    ) -> Iterator[SourceRowData]:
        """Stream rows deterministically from the source table."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying DB connections cleanly."""
