"""Factory for creating source SQL readers."""

from __future__ import annotations

from app.config import SqlConnectionConfig
from app.source.base import SqlSourceReader
from app.source.sqlite_reader import SqliteSourceReader
from app.source.sqlserver_reader import SqlServerSourceReader


def create_source_reader(config: SqlConnectionConfig) -> SqlSourceReader:
    """Instantiate either SQLite local test source reader or production SQL Server source reader."""
    if config.use_sqlite_local_test:
        return SqliteSourceReader(db_path=config.sqlite_db_path)
    return SqlServerSourceReader(config=config)


__all__ = [
    "SqlSourceReader",
    "SqlServerSourceReader",
    "SqliteSourceReader",
    "create_source_reader",
]
