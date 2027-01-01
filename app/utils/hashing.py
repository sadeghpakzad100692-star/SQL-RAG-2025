"""Deterministic SHA-256 hashing utilities for SQL rows and text chunks."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    return str(value)


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_row_hash(
    source_schema: str,
    source_table: str,
    selected_columns: list[str],
    column_values: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 hash of a SQL row's selected columns and values.

    Used to detect modified rows or column-selection changes for incremental/delta embedding.
    """
    ordered_cols = list(selected_columns)
    payload = {
        "schema": source_schema,
        "table": source_table,
        "columns": ordered_cols,
        "values": [column_values.get(col) for col in ordered_cols],
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=False,
        separators=(",", ":"),
        default=_json_default,
    )
    return sha256_text(serialized)
