"""Persian/Arabic text normalization, SQL row formatting, and deterministic smart chunking."""

from __future__ import annotations

import re
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from app.models import ChunkPayload
from app.utils.hashing import sha256_text

_PERSIAN_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh -> Persian Yeh
        "\u0649": "\u06cc",  # Alef Maksura -> Persian Yeh
        "\u0643": "\u06a9",  # Arabic Kaf -> Persian Kaf
        "\u06c0": "\u0647",  # Heh with Yeh above -> Heh
        "\u00a0": " ",       # NBSP -> regular space
    }
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_SPLIT_DELIMITERS = ("\n\n", "\n", "۔", ".", "؟", "?", "!", "؛", ";", "،", ",", " ")


def normalize_text(text: str, normalize_persian: bool = True) -> str:
    """Clean control chars, normalize line endings, and unify Persian/Arabic glyphs."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    if normalize_persian:
        cleaned = cleaned.translate(_PERSIAN_CHAR_MAP)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def format_cell_value(value: Any) -> str:
    """Convert a SQL column value into clean readable text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "بله" if value else "خیر"
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            return raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            return f"[binary:{len(raw)} bytes]"
    return str(value).strip()


def format_row_to_text(
    source_schema: str,
    source_table: str,
    row_key: str,
    selected_columns: list[str],
    column_values: dict[str, Any],
    *,
    include_table_header: bool = True,
    include_column_labels: bool = True,
    normalize_persian: bool = True,
) -> str:
    """Render selected SQL row columns into structured text suitable for RAG embedding."""
    lines: list[str] = []
    has_content = False

    for col in selected_columns:
        val_str = format_cell_value(column_values.get(col))
        val_str = normalize_text(val_str, normalize_persian=normalize_persian)
        if not val_str:
            continue
        has_content = True
        if include_column_labels:
            lines.append(f"{col}: {val_str}")
        else:
            lines.append(val_str)

    if not has_content:
        return ""

    if include_table_header:
        table_label = f"{source_schema}.{source_table}" if source_schema else source_table
        header = f"جدول: {table_label} | شناسه رکورد: {row_key}"
        lines.insert(0, header)

    return "\n".join(lines).strip()


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    normalize_persian: bool = True,
) -> list[str]:
    """Deterministically split text into overlapping semantic chunks."""
    cleaned = normalize_text(text, normalize_persian=normalize_persian)
    if not cleaned:
        return []

    chunk_size = max(100, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            min_cut = start + max(chunk_size // 2, 1)
            chosen_cut = -1
            for delim in _SPLIT_DELIMITERS:
                idx = cleaned.rfind(delim, min_cut, end)
                if idx != -1:
                    chosen_cut = idx + len(delim)
                    break
            if chosen_cut > start:
                end = chosen_cut

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def build_chunks_for_row(
    source_schema: str,
    source_table: str,
    row_key: str,
    selected_columns: list[str],
    column_values: dict[str, Any],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    normalize_persian: bool = True,
    include_table_header: bool = True,
    include_column_labels: bool = True,
) -> list[ChunkPayload]:
    """Format a SQL row and split into deterministic ChunkPayload objects."""
    rendered = format_row_to_text(
        source_schema=source_schema,
        source_table=source_table,
        row_key=row_key,
        selected_columns=selected_columns,
        column_values=column_values,
        include_table_header=include_table_header,
        include_column_labels=include_column_labels,
        normalize_persian=normalize_persian,
    )
    if not rendered:
        return []

    pieces = split_text_into_chunks(
        rendered,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        normalize_persian=normalize_persian,
    )
    col_names_str = ", ".join(selected_columns)
    payloads: list[ChunkPayload] = []
    for idx, piece in enumerate(pieces):
        payloads.append(
            ChunkPayload(
                chunk_index=idx,
                chunk_hash=sha256_text(f"{source_schema}.{source_table}:{row_key}:{idx}\n{piece}"),
                column_names=col_names_str,
                content_text=piece,
                metadata={
                    "source_schema": source_schema,
                    "source_table": source_table,
                    "row_key": row_key,
                    "columns": list(selected_columns),
                    "sub_chunk_index": idx,
                    "char_length": len(piece),
                },
            )
        )
    return payloads
