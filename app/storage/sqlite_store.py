"""Local SQLite checkpoint manager and offline SQLite vector repository (for local test mode)."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from app.models import ChunkPayload, RowStatus, RowVectorRecord, SearchResult, utc_now
from app.storage.base import VectorStoreRepository, format_vector_json


class LocalCheckpointManager:
    """Persists UI session checkpoints locally so Resume works seamlessly across app restarts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_checkpoints (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    run_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    selected_tables_json TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    vector_dim INTEGER NOT NULL,
                    last_table TEXT,
                    last_row_key TEXT,
                    last_chunk_index INTEGER DEFAULT -1,
                    processed_rows INTEGER DEFAULT 0,
                    skipped_rows INTEGER DEFAULT 0,
                    changed_rows INTEGER DEFAULT 0,
                    failed_rows INTEGER DEFAULT 0,
                    total_rows INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_checkpoint(
        self,
        run_id: str,
        status: str,
        selected_tables: list[str],
        embedding_model: str,
        vector_dim: int,
        last_table: str = "",
        last_row_key: str = "",
        last_chunk_index: int = -1,
        processed_rows: int = 0,
        skipped_rows: int = 0,
        changed_rows: int = 0,
        failed_rows: int = 0,
        total_rows: int = 0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_checkpoints (
                    id, run_id, status, selected_tables_json, embedding_model, vector_dim,
                    last_table, last_row_key, last_chunk_index, processed_rows, skipped_rows,
                    changed_rows, failed_rows, total_rows, updated_at
                )
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    run_id = excluded.run_id,
                    status = excluded.status,
                    selected_tables_json = excluded.selected_tables_json,
                    embedding_model = excluded.embedding_model,
                    vector_dim = excluded.vector_dim,
                    last_table = excluded.last_table,
                    last_row_key = excluded.last_row_key,
                    last_chunk_index = excluded.last_chunk_index,
                    processed_rows = excluded.processed_rows,
                    skipped_rows = excluded.skipped_rows,
                    changed_rows = excluded.changed_rows,
                    failed_rows = excluded.failed_rows,
                    total_rows = excluded.total_rows,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    status,
                    json.dumps(selected_tables, ensure_ascii=False),
                    embedding_model,
                    int(vector_dim),
                    last_table,
                    last_row_key,
                    int(last_chunk_index),
                    int(processed_rows),
                    int(skipped_rows),
                    int(changed_rows),
                    int(failed_rows),
                    int(total_rows),
                    utc_now().isoformat(),
                ),
            )
            conn.commit()

    def load_checkpoint(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM session_checkpoints WHERE id = 1").fetchone()
            if row is None:
                return None
            return {
                "run_id": row["run_id"],
                "status": row["status"],
                "selected_tables": json.loads(row["selected_tables_json"]),
                "embedding_model": row["embedding_model"],
                "vector_dim": int(row["vector_dim"]),
                "last_table": row["last_table"] or "",
                "last_row_key": row["last_row_key"] or "",
                "last_chunk_index": int(row["last_chunk_index"]),
                "processed_rows": int(row["processed_rows"]),
                "skipped_rows": int(row["skipped_rows"]),
                "changed_rows": int(row["changed_rows"]),
                "failed_rows": int(row["failed_rows"]),
                "total_rows": int(row["total_rows"]),
                "updated_at": row["updated_at"],
            }


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return 1.0 - sim


class SqliteVectorRepository(VectorStoreRepository):
    """Full VectorStoreRepository backed by local SQLite (mirrors SQL Server 2025 tables)."""

    def __init__(self, db_path: str | Path, vector_dim: int) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_dim = int(vector_dim)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")

    def test_connection(self) -> tuple[bool, str]:
        try:
            self._conn.execute("SELECT 1").fetchone()
            return True, f"اتصال موفق به پایگاه‌داده تست مقصد SQLite ({self.db_path})"
        except Exception as exc:
            return False, f"خطای SQLite مقصد: {exc}"

    def ensure_schema(self, vector_dim: int) -> None:
        self.vector_dim = int(vector_dim)
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS SqlVectorRuns (
                run_id TEXT PRIMARY KEY,
                source_server TEXT NOT NULL,
                source_database TEXT NOT NULL,
                selected_tables_json TEXT NOT NULL,
                embedding_provider TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                vector_dim INTEGER NOT NULL,
                chunk_size INTEGER NOT NULL,
                chunk_overlap INTEGER NOT NULL,
                status TEXT NOT NULL,
                total_rows INTEGER NOT NULL DEFAULT 0,
                processed_rows INTEGER NOT NULL DEFAULT 0,
                skipped_rows INTEGER NOT NULL DEFAULT 0,
                changed_rows INTEGER NOT NULL DEFAULT 0,
                failed_rows INTEGER NOT NULL DEFAULT 0,
                notes TEXT,
                started_at TEXT NOT NULL,
                paused_at TEXT,
                completed_at TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS SqlRowVectors (
                row_vector_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_schema TEXT NOT NULL,
                source_table TEXT NOT NULL,
                row_key TEXT NOT NULL,
                selected_columns_json TEXT NOT NULL,
                row_hash TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                vector_dim INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                total_chunks INTEGER NOT NULL DEFAULT 0,
                embedded_chunks INTEGER NOT NULL DEFAULT 0,
                last_chunk_index INTEGER NOT NULL DEFAULT -1,
                source_metadata_json TEXT,
                error_message TEXT,
                last_run_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                UNIQUE(source_schema, source_table, row_key, embedding_model)
            );

            CREATE TABLE IF NOT EXISTS SqlRowChunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                row_vector_id INTEGER NOT NULL REFERENCES SqlRowVectors(row_vector_id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                chunk_hash TEXT NOT NULL,
                source_schema TEXT NOT NULL,
                source_table TEXT NOT NULL,
                row_key TEXT NOT NULL,
                column_names TEXT,
                content_text TEXT NOT NULL,
                metadata_json TEXT,
                embedding_json TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(row_vector_id, chunk_index)
            );

            CREATE INDEX IF NOT EXISTS IX_SqlRowVectors_Table_Model
                ON SqlRowVectors (source_schema, source_table, embedding_model, status);
            CREATE INDEX IF NOT EXISTS IX_SqlRowChunks_RowId
                ON SqlRowChunks (row_vector_id, chunk_index);
            """
        )
        self._conn.commit()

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
        now = utc_now().isoformat()
        self._conn.execute(
            """
            INSERT INTO SqlVectorRuns (
                run_id, source_server, source_database, selected_tables_json,
                embedding_provider, embedding_model, vector_dim, chunk_size,
                chunk_overlap, status, total_rows, notes, started_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)
            """,
            (
                run_id,
                source_server,
                source_database,
                selected_tables_json,
                embedding_provider,
                embedding_model,
                int(vector_dim),
                int(chunk_size),
                int(chunk_overlap),
                int(total_rows),
                notes,
                now,
                now,
            ),
        )
        self._conn.commit()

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
        now = utc_now().isoformat()
        sets = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, now]
        if total_rows is not None:
            sets.append("total_rows = ?")
            params.append(int(total_rows))
        if processed_rows is not None:
            sets.append("processed_rows = ?")
            params.append(int(processed_rows))
        if skipped_rows is not None:
            sets.append("skipped_rows = ?")
            params.append(int(skipped_rows))
        if changed_rows is not None:
            sets.append("changed_rows = ?")
            params.append(int(changed_rows))
        if failed_rows is not None:
            sets.append("failed_rows = ?")
            params.append(int(failed_rows))
        if notes is not None:
            sets.append("notes = ?")
            params.append(notes)
        if status == "PAUSED":
            sets.append("paused_at = ?")
            params.append(now)
        elif status == "COMPLETED":
            sets.append("completed_at = ?")
            params.append(now)
        params.append(run_id)
        self._conn.execute(
            f"UPDATE SqlVectorRuns SET {', '.join(sets)} WHERE run_id = ?",
            tuple(params),
        )
        self._conn.commit()

    def get_latest_resumable_run(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT * FROM SqlVectorRuns
            WHERE status IN ('PAUSED', 'RUNNING')
            ORDER BY updated_at DESC LIMIT 1
            """
        ).fetchone()
        return dict(row) if row else None

    def _row_to_record(self, row: sqlite3.Row) -> RowVectorRecord:
        return RowVectorRecord(
            row_vector_id=int(row["row_vector_id"]),
            source_schema=str(row["source_schema"]),
            source_table=str(row["source_table"]),
            row_key=str(row["row_key"]),
            selected_columns_json=str(row["selected_columns_json"]),
            row_hash=str(row["row_hash"]),
            embedding_model=str(row["embedding_model"]),
            vector_dim=int(row["vector_dim"]),
            status=str(row["status"]),
            total_chunks=int(row["total_chunks"]),
            embedded_chunks=int(row["embedded_chunks"]),
            last_chunk_index=int(row["last_chunk_index"]),
            source_metadata_json=row["source_metadata_json"],
            error_message=row["error_message"],
            last_run_id=row["last_run_id"],
        )

    def get_row_record(
        self,
        source_schema: str,
        source_table: str,
        row_key: str,
        embedding_model: str,
    ) -> RowVectorRecord | None:
        row = self._conn.execute(
            """
            SELECT * FROM SqlRowVectors
            WHERE source_schema = ? AND source_table = ? AND row_key = ? AND embedding_model = ?
            """,
            (source_schema, source_table, row_key, embedding_model),
        ).fetchone()
        return self._row_to_record(row) if row else None

    def get_table_row_map(
        self,
        source_schema: str,
        source_table: str,
        embedding_model: str,
    ) -> dict[str, RowVectorRecord]:
        rows = self._conn.execute(
            """
            SELECT * FROM SqlRowVectors
            WHERE source_schema = ? AND source_table = ? AND embedding_model = ?
            """,
            (source_schema, source_table, embedding_model),
        ).fetchall()
        return {str(r["row_key"]): self._row_to_record(r) for r in rows}

    def upsert_row_record(self, rec: RowVectorRecord) -> int:
        now = utc_now().isoformat()
        self._conn.execute(
            """
            INSERT INTO SqlRowVectors (
                source_schema, source_table, row_key, selected_columns_json,
                row_hash, embedding_model, vector_dim, status,
                total_chunks, embedded_chunks, last_chunk_index,
                source_metadata_json, error_message, last_run_id, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_schema, source_table, row_key, embedding_model) DO UPDATE SET
                selected_columns_json = excluded.selected_columns_json,
                row_hash = excluded.row_hash,
                vector_dim = excluded.vector_dim,
                status = excluded.status,
                total_chunks = excluded.total_chunks,
                embedded_chunks = excluded.embedded_chunks,
                last_chunk_index = excluded.last_chunk_index,
                source_metadata_json = COALESCE(excluded.source_metadata_json, SqlRowVectors.source_metadata_json),
                error_message = excluded.error_message,
                last_run_id = excluded.last_run_id,
                updated_at = excluded.updated_at
            """,
            (
                rec.source_schema,
                rec.source_table,
                rec.row_key,
                rec.selected_columns_json,
                rec.row_hash,
                rec.embedding_model,
                int(rec.vector_dim),
                rec.status,
                int(rec.total_chunks),
                int(rec.embedded_chunks),
                int(rec.last_chunk_index),
                rec.source_metadata_json,
                rec.error_message,
                rec.last_run_id,
                now,
                now,
            ),
        )
        self._conn.commit()
        row = self._conn.execute(
            """
            SELECT row_vector_id FROM SqlRowVectors
            WHERE source_schema = ? AND source_table = ? AND row_key = ? AND embedding_model = ?
            """,
            (rec.source_schema, rec.source_table, rec.row_key, rec.embedding_model),
        ).fetchone()
        assert row is not None
        rec.row_vector_id = int(row["row_vector_id"])
        return rec.row_vector_id

    def delete_row_chunks(self, row_vector_id: int) -> None:
        self._conn.execute(
            "DELETE FROM SqlRowChunks WHERE row_vector_id = ?",
            (int(row_vector_id),),
        )
        self._conn.commit()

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
        now = utc_now().isoformat()
        with self._conn:
            for ch in chunks:
                if ch.embedding is None:
                    raise ValueError(f"قطعه شماره {ch.chunk_index} بردار عددی ندارد.")
                self._conn.execute(
                    """
                    INSERT INTO SqlRowChunks (
                        row_vector_id, chunk_index, chunk_hash, source_schema, source_table,
                        row_key, column_names, content_text, metadata_json, embedding_json,
                        embedding_model, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(row_vector_id, chunk_index) DO UPDATE SET
                        chunk_hash = excluded.chunk_hash,
                        source_schema = excluded.source_schema,
                        source_table = excluded.source_table,
                        row_key = excluded.row_key,
                        column_names = excluded.column_names,
                        content_text = excluded.content_text,
                        metadata_json = excluded.metadata_json,
                        embedding_json = excluded.embedding_json,
                        embedding_model = excluded.embedding_model
                    """,
                    (
                        int(row_vector_id),
                        int(ch.chunk_index),
                        ch.chunk_hash,
                        source_schema,
                        source_table,
                        row_key,
                        ch.column_names,
                        ch.content_text,
                        json.dumps(ch.metadata, ensure_ascii=False),
                        format_vector_json(ch.embedding),
                        embedding_model,
                        now,
                    ),
                )

            completed_at = now if status == RowStatus.COMPLETED.value else None
            self._conn.execute(
                """
                UPDATE SqlRowVectors
                SET last_chunk_index = ?,
                    embedded_chunks = ?,
                    total_chunks = ?,
                    status = ?,
                    source_metadata_json = COALESCE(?, source_metadata_json),
                    error_message = NULL,
                    updated_at = ?,
                    completed_at = COALESCE(?, completed_at)
                WHERE row_vector_id = ?
                """,
                (
                    int(new_last_chunk_index),
                    int(embedded_chunks_count),
                    int(total_chunks),
                    status,
                    source_metadata_json,
                    now,
                    completed_at,
                    int(row_vector_id),
                ),
            )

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
        now = utc_now().isoformat()
        sets = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, now]
        if error_message is not None:
            sets.append("error_message = ?")
            params.append(error_message)
        if source_metadata_json is not None:
            sets.append("source_metadata_json = ?")
            params.append(source_metadata_json)
        if total_chunks is not None:
            sets.append("total_chunks = ?")
            params.append(int(total_chunks))
        if embedded_chunks is not None:
            sets.append("embedded_chunks = ?")
            params.append(int(embedded_chunks))
        if last_chunk_index is not None:
            sets.append("last_chunk_index = ?")
            params.append(int(last_chunk_index))
        if status == RowStatus.COMPLETED.value:
            sets.append("completed_at = ?")
            params.append(now)
        params.append(int(row_vector_id))
        self._conn.execute(
            f"UPDATE SqlRowVectors SET {', '.join(sets)} WHERE row_vector_id = ?",
            tuple(params),
        )
        self._conn.commit()

    def mark_missing_rows_deleted(
        self,
        source_schema: str,
        source_table: str,
        embedding_model: str,
        active_row_keys: set[str],
    ) -> int:
        existing_map = self.get_table_row_map(source_schema, source_table, embedding_model)
        missing_ids = [
            rec.row_vector_id
            for key, rec in existing_map.items()
            if key not in active_row_keys
            and rec.status != RowStatus.DELETED.value
            and rec.row_vector_id is not None
        ]
        if not missing_ids:
            return 0
        now = utc_now().isoformat()
        with self._conn:
            for rid in missing_ids:
                self._conn.execute("DELETE FROM SqlRowChunks WHERE row_vector_id = ?", (int(rid),))
                self._conn.execute(
                    "UPDATE SqlRowVectors SET status = 'DELETED', updated_at = ? WHERE row_vector_id = ?",
                    (now, int(rid)),
                )
        return len(missing_ids)

    def list_rows_by_status(
        self,
        embedding_model: str,
        statuses: list[str],
    ) -> list[RowVectorRecord]:
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        rows = self._conn.execute(
            f"""
            SELECT * FROM SqlRowVectors
            WHERE embedding_model = ? AND status IN ({placeholders})
            ORDER BY source_schema, source_table, row_vector_id
            """,
            (embedding_model, *statuses),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        source_table: str | None = None,
        source_schema: str | None = None,
        max_distance: float | None = None,
    ) -> list[SearchResult]:
        sql = """
            SELECT
                c.chunk_id, c.row_vector_id, c.source_schema, c.source_table,
                c.row_key, c.chunk_index, c.column_names, c.content_text,
                c.embedding_json, r.source_metadata_json, c.metadata_json
            FROM SqlRowChunks AS c
            INNER JOIN SqlRowVectors AS r ON r.row_vector_id = c.row_vector_id
            WHERE r.status = 'COMPLETED'
        """
        params: list[Any] = []
        if source_table:
            sql += " AND c.source_table = ?"
            params.append(source_table)
        if source_schema:
            sql += " AND c.source_schema = ?"
            params.append(source_schema)

        scored: list[SearchResult] = []
        for r in self._conn.execute(sql, tuple(params)).fetchall():
            vec = json.loads(r["embedding_json"])
            dist = _cosine_distance(query_vector, vec)
            if max_distance is not None and dist > max_distance:
                continue
            scored.append(
                SearchResult(
                    chunk_id=int(r["chunk_id"]),
                    row_vector_id=int(r["row_vector_id"]),
                    source_schema=str(r["source_schema"]),
                    source_table=str(r["source_table"]),
                    row_key=str(r["row_key"]),
                    chunk_index=int(r["chunk_index"]),
                    column_names=str(r["column_names"] or ""),
                    content_text=str(r["content_text"]),
                    cosine_distance=dist,
                    similarity_score=1.0 - dist,
                    source_metadata_json=r["source_metadata_json"],
                    chunk_metadata_json=r["metadata_json"],
                )
            )
        scored.sort(key=lambda item: item.cosine_distance)
        return scored[: int(top_k)]

    def get_summary_counts(self, embedding_model: str | None = None) -> dict[str, int]:
        counts = {"COMPLETED": 0, "PAUSED": 0, "PENDING": 0, "IN_PROGRESS": 0, "FAILED": 0, "CHUNKS": 0}
        if embedding_model:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM SqlRowVectors WHERE embedding_model = ? GROUP BY status",
                (embedding_model,),
            ).fetchall()
            ch = self._conn.execute(
                "SELECT COUNT(*) FROM SqlRowChunks WHERE embedding_model = ?",
                (embedding_model,),
            ).fetchone()
        else:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM SqlRowVectors GROUP BY status"
            ).fetchall()
            ch = self._conn.execute("SELECT COUNT(*) FROM SqlRowChunks").fetchone()

        for r in rows:
            counts[str(r["status"])] = int(r["cnt"])
        counts["CHUNKS"] = int(ch[0]) if ch else 0
        return counts

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
