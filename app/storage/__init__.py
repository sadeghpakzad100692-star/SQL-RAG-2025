"""Storage repository factory and exports."""

from __future__ import annotations

from app.config import DestinationSqlConfig
from app.storage.base import VectorStoreRepository, format_vector_json
from app.storage.sqlite_store import LocalCheckpointManager, SqliteVectorRepository
from app.storage.sqlserver2025_repo import SqlServer2025Repository, build_sqlserver2025_ddl


def create_repository(
    config: DestinationSqlConfig,
    vector_dim: int,
) -> VectorStoreRepository:
    """Instantiate either SQLite local test repository or production SQL Server 2025 repository."""
    if config.use_sqlite_local_test:
        return SqliteVectorRepository(
            db_path=config.sqlite_db_path,
            vector_dim=int(vector_dim),
        )
    return SqlServer2025Repository(
        config=config,
        vector_dim=int(vector_dim),
    )


__all__ = [
    "VectorStoreRepository",
    "SqlServer2025Repository",
    "SqliteVectorRepository",
    "LocalCheckpointManager",
    "build_sqlserver2025_ddl",
    "format_vector_json",
    "create_repository",
]
