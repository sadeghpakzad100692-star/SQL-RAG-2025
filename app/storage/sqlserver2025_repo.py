"""SQL Server 2025 native VECTOR(n) repository using pyodbc for SQL table row embeddings."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.config import DestinationSqlConfig, SQLSERVER_2025_MAX_FLOAT32_DIM
from app.models import ChunkPayload, RowStatus, RowVectorRecord, SearchResult
from app.storage.base import VectorStoreRepository, format_vector_json

logger = logging.getLogger(__name__)


def build_sqlserver2025_ddl(
    schema: str,
    runs_table: str,
    rows_table: str,
    chunks_table: str,
    view_name: str,
    proc_name: str,
    vector_dim: int,
) -> list[str]:
    """Generate idempotent T-SQL DDL batches for SQL Server 2025 native VECTOR(n)."""
    if not (1 <= int(vector_dim) <= SQLSERVER_2025_MAX_FLOAT32_DIM):
        raise ValueError(
            f"بُعد بردار {vector_dim} خارج از محدوده مجاز SQL Server 2025 float32 "
            f"(1..{SQLSERVER_2025_MAX_FLOAT32_DIM}) است."
        )

    batches: list[str] = [
        # 1. Ensure schema exists
        f"""
IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = N'{schema}')
BEGIN
    EXEC(N'CREATE SCHEMA [{schema}]');
END
""".strip(),
        # 2. SqlVectorRuns table
        f"""
IF OBJECT_ID(N'[{schema}].[{runs_table}]', N'U') IS NULL
BEGIN
    CREATE TABLE [{schema}].[{runs_table}] (
        run_id UNIQUEIDENTIFIER NOT NULL PRIMARY KEY,
        source_server NVARCHAR(255) NOT NULL,
        source_database NVARCHAR(255) NOT NULL,
        selected_tables_json NVARCHAR(MAX) NOT NULL,
        embedding_provider NVARCHAR(100) NOT NULL,
        embedding_model NVARCHAR(255) NOT NULL,
        vector_dim INT NOT NULL,
        chunk_size INT NOT NULL,
        chunk_overlap INT NOT NULL,
        status NVARCHAR(32) NOT NULL,
        total_rows INT NOT NULL DEFAULT 0,
        processed_rows INT NOT NULL DEFAULT 0,
        skipped_rows INT NOT NULL DEFAULT 0,
        changed_rows INT NOT NULL DEFAULT 0,
        failed_rows INT NOT NULL DEFAULT 0,
        notes NVARCHAR(MAX) NULL,
        started_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        paused_at DATETIME2(3) NULL,
        completed_at DATETIME2(3) NULL,
        updated_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME()
    );
    CREATE INDEX [IX_{runs_table}_Status_Updated]
        ON [{schema}].[{runs_table}] (status, updated_at DESC);
END
""".strip(),
        # 3. SqlRowVectors table (tracks source table, row_key, row_hash, status & chunk checkpoint)
        f"""
IF OBJECT_ID(N'[{schema}].[{rows_table}]', N'U') IS NULL
BEGIN
    CREATE TABLE [{schema}].[{rows_table}] (
        row_vector_id BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        source_schema NVARCHAR(128) NOT NULL,
        source_table NVARCHAR(128) NOT NULL,
        row_key NVARCHAR(450) NOT NULL,
        selected_columns_json NVARCHAR(MAX) NOT NULL,
        row_hash CHAR(64) NOT NULL,
        embedding_model NVARCHAR(255) NOT NULL,
        vector_dim INT NOT NULL,
        status NVARCHAR(32) NOT NULL DEFAULT N'PENDING',
        total_chunks INT NOT NULL DEFAULT 0,
        embedded_chunks INT NOT NULL DEFAULT 0,
        last_chunk_index INT NOT NULL DEFAULT -1,
        source_metadata_json NVARCHAR(MAX) NULL,
        error_message NVARCHAR(MAX) NULL,
        last_run_id UNIQUEIDENTIFIER NULL,
        created_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        updated_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        completed_at DATETIME2(3) NULL,
        CONSTRAINT [UQ_{rows_table}_Table_Key_Model]
            UNIQUE (source_schema, source_table, row_key, embedding_model)
    );
    CREATE INDEX [IX_{rows_table}_Table_Model_Status]
        ON [{schema}].[{rows_table}] (source_schema, source_table, embedding_model, status);
    CREATE INDEX [IX_{rows_table}_Hash]
        ON [{schema}].[{rows_table}] (row_hash, embedding_model);
END
""".strip(),
        # 4. SqlRowChunks table with SQL Server 2025 native VECTOR(n)
        f"""
IF OBJECT_ID(N'[{schema}].[{chunks_table}]', N'U') IS NULL
BEGIN
    CREATE TABLE [{schema}].[{chunks_table}] (
        chunk_id BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        row_vector_id BIGINT NOT NULL
            CONSTRAINT [FK_{chunks_table}_RowVectors]
            FOREIGN KEY REFERENCES [{schema}].[{rows_table}](row_vector_id)
            ON DELETE CASCADE,
        chunk_index INT NOT NULL,
        chunk_hash CHAR(64) NOT NULL,
        source_schema NVARCHAR(128) NOT NULL,
        source_table NVARCHAR(128) NOT NULL,
        row_key NVARCHAR(450) NOT NULL,
        column_names NVARCHAR(1000) NULL,
        content_text NVARCHAR(MAX) NOT NULL,
        metadata_json NVARCHAR(MAX) NULL,
        embedding VECTOR({int(vector_dim)}) NOT NULL,
        embedding_model NVARCHAR(255) NOT NULL,
        created_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        CONSTRAINT [UQ_{chunks_table}_Row_Idx] UNIQUE (row_vector_id, chunk_index)
    );
    CREATE INDEX [IX_{chunks_table}_RowVectorId]
        ON [{schema}].[{chunks_table}] (row_vector_id, chunk_index);
    CREATE INDEX [IX_{chunks_table}_SourceTable]
        ON [{schema}].[{chunks_table}] (source_schema, source_table, embedding_model);
END
""".strip(),
        # 5. View exposing completed searchable SQL row vectors
        f"""
CREATE OR ALTER VIEW [{schema}].[{view_name}] AS
SELECT
    c.chunk_id,
    c.row_vector_id,
    c.source_schema,
    c.source_table,
    c.row_key,
    c.chunk_index,
    c.column_names,
    c.content_text,
    c.metadata_json AS chunk_metadata_json,
    r.source_metadata_json,
    r.row_hash,
    c.embedding,
    c.embedding_model,
    c.created_at
FROM [{schema}].[{chunks_table}] AS c
INNER JOIN [{schema}].[{rows_table}] AS r
    ON r.row_vector_id = c.row_vector_id
WHERE r.status = N'COMPLETED';
""".strip(),
        # 6. Stored procedure for cosine similarity search via VECTOR_DISTANCE
        f"""
CREATE OR ALTER PROCEDURE [{schema}].[{proc_name}]
    @QueryVectorJson VARCHAR(MAX),
    @TopK INT = 10,
    @SourceTable NVARCHAR(128) = NULL,
    @SourceSchema NVARCHAR(128) = NULL,
    @MaxDistance FLOAT = NULL
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @qvec VECTOR({int(vector_dim)}) = CAST(@QueryVectorJson AS VECTOR({int(vector_dim)}));

    SELECT TOP (@TopK)
        c.chunk_id,
        c.row_vector_id,
        c.source_schema,
        c.source_table,
        c.row_key,
        c.chunk_index,
        c.column_names,
        c.content_text,
        VECTOR_DISTANCE('cosine', c.embedding, @qvec) AS cosine_distance,
        (1.0 - VECTOR_DISTANCE('cosine', c.embedding, @qvec)) AS similarity_score,
        r.source_metadata_json,
        c.metadata_json AS chunk_metadata_json
    FROM [{schema}].[{chunks_table}] AS c
    INNER JOIN [{schema}].[{rows_table}] AS r
        ON r.row_vector_id = c.row_vector_id
    WHERE r.status = N'COMPLETED'
      AND (@SourceTable IS NULL OR c.source_table = @SourceTable)
      AND (@SourceSchema IS NULL OR c.source_schema = @SourceSchema)
      AND (@MaxDistance IS NULL OR VECTOR_DISTANCE('cosine', c.embedding, @qvec) <= @MaxDistance)
    ORDER BY cosine_distance ASC;
END
""".strip(),
    ]
    return batches


class SqlServer2025Repository(VectorStoreRepository):
    """Production SQL Server 2025 destination repository over pyodbc."""

    def __init__(self, config: DestinationSqlConfig, vector_dim: int) -> None:
        self.config = config
        self.vector_dim = int(vector_dim)

        self.schema = config.validated_schema()
        self.runs_table = config.table_name("SqlVectorRuns")
        self.rows_table = config.table_name("SqlRowVectors")
        self.chunks_table = config.table_name("SqlRowChunks")
        self.view_name = config.table_name("v_SearchableSqlVectors")
        self.proc_name = config.table_name("sp_SearchSqlVectors")

        self._conn: Any = None
        self._pyodbc: Any = None

    def _import_pyodbc(self) -> Any:
        if self._pyodbc is None:
            try:
                import pyodbc  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "بسته pyodbc نصب نیست. برای اتصال به SQL Server 2025 باید pyodbc "
                    "و Microsoft ODBC Driver 18 for SQL Server نصب باشند."
                ) from exc
            self._pyodbc = pyodbc
        return self._pyodbc

    def _get_conn(self) -> Any:
        if self._conn is not None:
            try:
                cur = self._conn.cursor()
                cur.execute("SELECT 1")
                cur.close()
                return self._conn
            except Exception:
                self.close()

        pyodbc = self._import_pyodbc()
        conn_str = self.config.build_odbc_connection_string()
        self._conn = pyodbc.connect(conn_str, autocommit=False)
        return self._conn

    def generate_ddl_script(self) -> str:
        batches = build_sqlserver2025_ddl(
            schema=self.schema,
            runs_table=self.runs_table,
            rows_table=self.rows_table,
            chunks_table=self.chunks_table,
            view_name=self.view_name,
            proc_name=self.proc_name,
            vector_dim=self.vector_dim,
        )
        return "\nGO\n\n".join(batches) + "\nGO\n"

    def test_connection(self) -> tuple[bool, str]:
        try:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute(
                "SELECT @@VERSION, CAST(SERVERPROPERTY('ProductMajorVersion') AS INT), DB_NAME()"
            )
            row = cur.fetchone()
            version_str = str(row[0]).splitlines()[0] if row else "Unknown"
            major_ver = int(row[1]) if row and row[1] is not None else 0
            db_name = str(row[2]) if row and row[2] else self.config.database

            try:
                cur.execute(
                    "SELECT VECTOR_DISTANCE('cosine', CAST('[1,0,0]' AS VECTOR(3)), CAST('[1,0,0]' AS VECTOR(3)))"
                )
                cur.fetchone()
            except Exception as vec_exc:
                cur.close()
                return (
                    False,
                    f"اتصال به پایگاه‌داده مقصد {db_name} برقرار شد ({version_str})، "
                    f"اما نوع داده بومی VECTOR پشتیبانی نمی‌شود: {vec_exc}. "
                    "لطفاً از SQL Server 2025 (نسخه 17 به بالا) استفاده کنید.",
                )

            cur.close()
            return (
                True,
                f"اتصال موفق به مقصد {db_name} | نسخه: {version_str} (Major: {major_ver}) | "
                "پشتیبانی بومی VECTOR و VECTOR_DISTANCE تأیید شد",
            )
        except Exception as exc:
            return False, f"خطا در اتصال به سیکوئل‌سرور مقصد: {exc}"

    def ensure_schema(self, vector_dim: int) -> None:
        self.vector_dim = int(vector_dim)
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT c.max_length, t.name
                FROM sys.columns AS c
                INNER JOIN sys.types AS t ON c.user_type_id = t.user_type_id
                WHERE c.object_id = OBJECT_ID(?)
                  AND c.name = N'embedding'
                """,
                (f"[{self.schema}].[{self.chunks_table}]",),
            )
            existing = cur.fetchone()
            if existing is not None:
                max_len = int(existing[0])
                type_name = str(existing[1]).lower()
                if type_name == "vector" and max_len >= 8:
                    existing_dim = (max_len - 8) // 4
                    if existing_dim != self.vector_dim:
                        raise ValueError(
                            f"جدول [{self.schema}].[{self.chunks_table}] قبلاً با بُعد بردار "
                            f"VECTOR({existing_dim}) ساخته شده است اما مدل فعلی بُعد {self.vector_dim} دارد. "
                            "لطفاً بُعد بردار را هماهنگ کنید یا پیشوند جدول جدید انتخاب نمایید."
                        )

            batches = build_sqlserver2025_ddl(
                schema=self.schema,
                runs_table=self.runs_table,
                rows_table=self.rows_table,
                chunks_table=self.chunks_table,
                view_name=self.view_name,
                proc_name=self.proc_name,
                vector_dim=self.vector_dim,
            )
            for sql in batches:
                cur.execute(sql)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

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
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                f"""
                INSERT INTO [{self.schema}].[{self.runs_table}] (
                    run_id, source_server, source_database, selected_tables_json,
                    embedding_provider, embedding_model, vector_dim, chunk_size,
                    chunk_overlap, status, total_rows, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, N'RUNNING', ?, ?)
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
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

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
        conn = self._get_conn()
        cur = conn.cursor()
        sets = ["status = ?", "updated_at = SYSUTCDATETIME()"]
        params: list[Any] = [status]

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
            sets.append("paused_at = SYSUTCDATETIME()")
        elif status == "COMPLETED":
            sets.append("completed_at = SYSUTCDATETIME()")

        params.append(run_id)
        try:
            cur.execute(
                f"UPDATE [{self.schema}].[{self.runs_table}] SET {', '.join(sets)} WHERE run_id = ?",
                tuple(params),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def get_latest_resumable_run(self) -> dict[str, Any] | None:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                f"""
                SELECT TOP 1
                    CAST(run_id AS NVARCHAR(64)), source_server, source_database,
                    selected_tables_json, embedding_provider, embedding_model,
                    vector_dim, chunk_size, chunk_overlap, status,
                    total_rows, processed_rows, skipped_rows, changed_rows,
                    failed_rows, updated_at
                FROM [{self.schema}].[{self.runs_table}]
                WHERE status IN (N'PAUSED', N'RUNNING')
                ORDER BY updated_at DESC
                """
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "run_id": str(row[0]),
                "source_server": str(row[1]),
                "source_database": str(row[2]),
                "selected_tables_json": str(row[3]),
                "embedding_provider": str(row[4]),
                "embedding_model": str(row[5]),
                "vector_dim": int(row[6]),
                "chunk_size": int(row[7]),
                "chunk_overlap": int(row[8]),
                "status": str(row[9]),
                "total_rows": int(row[10]),
                "processed_rows": int(row[11]),
                "skipped_rows": int(row[12]),
                "changed_rows": int(row[13]),
                "failed_rows": int(row[14]),
                "updated_at": str(row[15]),
            }
        finally:
            cur.close()

    def _row_to_record(self, row: Any) -> RowVectorRecord:
        return RowVectorRecord(
            row_vector_id=int(row[0]),
            source_schema=str(row[1]),
            source_table=str(row[2]),
            row_key=str(row[3]),
            selected_columns_json=str(row[4]),
            row_hash=str(row[5]).strip(),
            embedding_model=str(row[6]),
            vector_dim=int(row[7]),
            status=str(row[8]),
            total_chunks=int(row[9]),
            embedded_chunks=int(row[10]),
            last_chunk_index=int(row[11]),
            source_metadata_json=row[12],
            error_message=row[13],
            last_run_id=str(row[14]) if row[14] is not None else None,
        )

    def get_row_record(
        self,
        source_schema: str,
        source_table: str,
        row_key: str,
        embedding_model: str,
    ) -> RowVectorRecord | None:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                f"""
                SELECT
                    row_vector_id, source_schema, source_table, row_key,
                    selected_columns_json, row_hash, embedding_model, vector_dim,
                    status, total_chunks, embedded_chunks, last_chunk_index,
                    source_metadata_json, error_message, CAST(last_run_id AS NVARCHAR(64))
                FROM [{self.schema}].[{self.rows_table}]
                WHERE source_schema = ? AND source_table = ? AND row_key = ? AND embedding_model = ?
                """,
                (source_schema, source_table, row_key, embedding_model),
            )
            row = cur.fetchone()
            return self._row_to_record(row) if row else None
        finally:
            cur.close()

    def get_table_row_map(
        self,
        source_schema: str,
        source_table: str,
        embedding_model: str,
    ) -> dict[str, RowVectorRecord]:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                f"""
                SELECT
                    row_vector_id, source_schema, source_table, row_key,
                    selected_columns_json, row_hash, embedding_model, vector_dim,
                    status, total_chunks, embedded_chunks, last_chunk_index,
                    source_metadata_json, error_message, CAST(last_run_id AS NVARCHAR(64))
                FROM [{self.schema}].[{self.rows_table}]
                WHERE source_schema = ? AND source_table = ? AND embedding_model = ?
                """,
                (source_schema, source_table, embedding_model),
            )
            result: dict[str, RowVectorRecord] = {}
            for row in cur.fetchall():
                rec = self._row_to_record(row)
                result[rec.row_key] = rec
            return result
        finally:
            cur.close()

    def upsert_row_record(self, rec: RowVectorRecord) -> int:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                f"""
                MERGE [{self.schema}].[{self.rows_table}] AS target
                USING (
                    SELECT ? AS source_schema, ? AS source_table, ? AS row_key, ? AS embedding_model
                ) AS src
                   ON target.source_schema = src.source_schema
                  AND target.source_table = src.source_table
                  AND target.row_key = src.row_key
                  AND target.embedding_model = src.embedding_model
                WHEN MATCHED THEN
                    UPDATE SET
                        selected_columns_json = ?,
                        row_hash = ?,
                        vector_dim = ?,
                        status = ?,
                        total_chunks = ?,
                        embedded_chunks = ?,
                        last_chunk_index = ?,
                        source_metadata_json = COALESCE(?, target.source_metadata_json),
                        error_message = ?,
                        last_run_id = ?,
                        updated_at = SYSUTCDATETIME()
                WHEN NOT MATCHED THEN
                    INSERT (
                        source_schema, source_table, row_key, selected_columns_json,
                        row_hash, embedding_model, vector_dim, status,
                        total_chunks, embedded_chunks, last_chunk_index,
                        source_metadata_json, error_message, last_run_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                OUTPUT INSERTED.row_vector_id;
                """,
                (
                    rec.source_schema,
                    rec.source_table,
                    rec.row_key,
                    rec.embedding_model,
                    # UPDATE
                    rec.selected_columns_json,
                    rec.row_hash,
                    int(rec.vector_dim),
                    rec.status,
                    int(rec.total_chunks),
                    int(rec.embedded_chunks),
                    int(rec.last_chunk_index),
                    rec.source_metadata_json,
                    rec.error_message,
                    rec.last_run_id,
                    # INSERT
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
                ),
            )
            row = cur.fetchone()
            conn.commit()
            if not row:
                raise RuntimeError("ثبت یا به‌روزرسانی رکورد برداری شناسه بازنگرداند.")
            rec_id = int(row[0])
            rec.row_vector_id = rec_id
            return rec_id
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def delete_row_chunks(self, row_vector_id: int) -> None:
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                f"DELETE FROM [{self.schema}].[{self.chunks_table}] WHERE row_vector_id = ?",
                (int(row_vector_id),),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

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
        """Atomically MERGE embedded row chunks into SQL Server 2025 VECTOR(n) and update checkpoint."""
        pyodbc = self._import_pyodbc()
        conn = self._get_conn()
        cur = conn.cursor()

        merge_sql = f"""
        MERGE [{self.schema}].[{self.chunks_table}] AS target
        USING (SELECT ? AS row_vector_id, ? AS chunk_index) AS src
           ON target.row_vector_id = src.row_vector_id
          AND target.chunk_index = src.chunk_index
        WHEN MATCHED THEN
            UPDATE SET
                chunk_hash = ?,
                source_schema = ?,
                source_table = ?,
                row_key = ?,
                column_names = ?,
                content_text = ?,
                metadata_json = ?,
                embedding = CAST(? AS VECTOR({self.vector_dim})),
                embedding_model = ?
        WHEN NOT MATCHED THEN
            INSERT (
                row_vector_id, chunk_index, chunk_hash, source_schema, source_table,
                row_key, column_names, content_text, metadata_json, embedding, embedding_model
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                CAST(? AS VECTOR({self.vector_dim})),
                ?
            );
        """

        try:
            for ch in chunks:
                if ch.embedding is None:
                    raise ValueError(f"قطعه شماره {ch.chunk_index} بردار عددی ندارد.")
                vec_json = format_vector_json(ch.embedding)
                chunk_meta_str = json.dumps(ch.metadata, ensure_ascii=False)

                cur.setinputsizes(
                    [
                        (pyodbc.SQL_BIGINT, 0, 0),
                        (pyodbc.SQL_INTEGER, 0, 0),
                        (pyodbc.SQL_CHAR, 64, 0),
                        (pyodbc.SQL_WVARCHAR, 128, 0),
                        (pyodbc.SQL_WVARCHAR, 128, 0),
                        (pyodbc.SQL_WVARCHAR, 450, 0),
                        (pyodbc.SQL_WVARCHAR, 1000, 0),
                        (pyodbc.SQL_WVARCHAR, 0, 0),
                        (pyodbc.SQL_WVARCHAR, 0, 0),
                        (pyodbc.SQL_VARCHAR, 0, 0),
                        (pyodbc.SQL_WVARCHAR, 255, 0),
                        (pyodbc.SQL_BIGINT, 0, 0),
                        (pyodbc.SQL_INTEGER, 0, 0),
                        (pyodbc.SQL_CHAR, 64, 0),
                        (pyodbc.SQL_WVARCHAR, 128, 0),
                        (pyodbc.SQL_WVARCHAR, 128, 0),
                        (pyodbc.SQL_WVARCHAR, 450, 0),
                        (pyodbc.SQL_WVARCHAR, 1000, 0),
                        (pyodbc.SQL_WVARCHAR, 0, 0),
                        (pyodbc.SQL_WVARCHAR, 0, 0),
                        (pyodbc.SQL_VARCHAR, 0, 0),
                        (pyodbc.SQL_WVARCHAR, 255, 0),
                    ]
                )
                cur.execute(
                    merge_sql,
                    (
                        int(row_vector_id),
                        int(ch.chunk_index),
                        ch.chunk_hash,
                        source_schema[:128],
                        source_table[:128],
                        row_key[:450],
                        ch.column_names[:1000],
                        ch.content_text,
                        chunk_meta_str,
                        vec_json,
                        embedding_model,
                        int(row_vector_id),
                        int(ch.chunk_index),
                        ch.chunk_hash,
                        source_schema[:128],
                        source_table[:128],
                        row_key[:450],
                        ch.column_names[:1000],
                        ch.content_text,
                        chunk_meta_str,
                        vec_json,
                        embedding_model,
                    ),
                )

            cur.setinputsizes([])
            completed_clause = (
                ", completed_at = SYSUTCDATETIME()"
                if status == RowStatus.COMPLETED.value
                else ""
            )
            cur.execute(
                f"""
                UPDATE [{self.schema}].[{self.rows_table}]
                SET
                    last_chunk_index = ?,
                    embedded_chunks = ?,
                    total_chunks = ?,
                    status = ?,
                    source_metadata_json = COALESCE(?, source_metadata_json),
                    error_message = NULL,
                    updated_at = SYSUTCDATETIME()
                    {completed_clause}
                WHERE row_vector_id = ?
                """,
                (
                    int(new_last_chunk_index),
                    int(embedded_chunks_count),
                    int(total_chunks),
                    status,
                    source_metadata_json,
                    int(row_vector_id),
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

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
        conn = self._get_conn()
        cur = conn.cursor()
        sets = ["status = ?", "updated_at = SYSUTCDATETIME()"]
        params: list[Any] = [status]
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
            sets.append("completed_at = SYSUTCDATETIME()")
        params.append(int(row_vector_id))
        try:
            cur.execute(
                f"UPDATE [{self.schema}].[{self.rows_table}] SET {', '.join(sets)} WHERE row_vector_id = ?",
                tuple(params),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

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
        conn = self._get_conn()
        cur = conn.cursor()
        try:
            for rid in missing_ids:
                cur.execute(
                    f"DELETE FROM [{self.schema}].[{self.chunks_table}] WHERE row_vector_id = ?",
                    (int(rid),),
                )
                cur.execute(
                    f"""
                    UPDATE [{self.schema}].[{self.rows_table}]
                    SET status = N'DELETED', updated_at = SYSUTCDATETIME()
                    WHERE row_vector_id = ?
                    """,
                    (int(rid),),
                )
            conn.commit()
            return len(missing_ids)
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def list_rows_by_status(
        self,
        embedding_model: str,
        statuses: list[str],
    ) -> list[RowVectorRecord]:
        if not statuses:
            return []
        conn = self._get_conn()
        cur = conn.cursor()
        placeholders = ",".join("?" for _ in statuses)
        try:
            cur.execute(
                f"""
                SELECT
                    row_vector_id, source_schema, source_table, row_key,
                    selected_columns_json, row_hash, embedding_model, vector_dim,
                    status, total_chunks, embedded_chunks, last_chunk_index,
                    source_metadata_json, error_message, CAST(last_run_id AS NVARCHAR(64))
                FROM [{self.schema}].[{self.rows_table}]
                WHERE embedding_model = ? AND status IN ({placeholders})
                ORDER BY source_schema, source_table, row_vector_id
                """,
                (embedding_model, *statuses),
            )
            return [self._row_to_record(r) for r in cur.fetchall()]
        finally:
            cur.close()

    def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 10,
        source_table: str | None = None,
        source_schema: str | None = None,
        max_distance: float | None = None,
    ) -> list[SearchResult]:
        pyodbc = self._import_pyodbc()
        conn = self._get_conn()
        cur = conn.cursor()
        vec_json = format_vector_json(query_vector)
        try:
            cur.setinputsizes([(pyodbc.SQL_VARCHAR, 0, 0)])
            cur.execute(
                f"""
                DECLARE @qvec VECTOR({self.vector_dim}) = CAST(? AS VECTOR({self.vector_dim}));
                SELECT TOP ({int(top_k)})
                    c.chunk_id,
                    c.row_vector_id,
                    c.source_schema,
                    c.source_table,
                    c.row_key,
                    c.chunk_index,
                    c.column_names,
                    c.content_text,
                    VECTOR_DISTANCE('cosine', c.embedding, @qvec) AS cosine_distance,
                    (1.0 - VECTOR_DISTANCE('cosine', c.embedding, @qvec)) AS similarity_score,
                    r.source_metadata_json,
                    c.metadata_json
                FROM [{self.schema}].[{self.chunks_table}] AS c
                INNER JOIN [{self.schema}].[{self.rows_table}] AS r
                    ON r.row_vector_id = c.row_vector_id
                WHERE r.status = N'COMPLETED'
                  AND (? IS NULL OR c.source_table = ?)
                  AND (? IS NULL OR c.source_schema = ?)
                  AND (? IS NULL OR VECTOR_DISTANCE('cosine', c.embedding, @qvec) <= ?)
                ORDER BY cosine_distance ASC
                """,
                (
                    vec_json,
                    source_table,
                    source_table,
                    source_schema,
                    source_schema,
                    max_distance,
                    max_distance,
                ),
            )
            results: list[SearchResult] = []
            for r in cur.fetchall():
                results.append(
                    SearchResult(
                        chunk_id=int(r[0]),
                        row_vector_id=int(r[1]),
                        source_schema=str(r[2]),
                        source_table=str(r[3]),
                        row_key=str(r[4]),
                        chunk_index=int(r[5]),
                        column_names=str(r[6] or ""),
                        content_text=str(r[7]),
                        cosine_distance=float(r[8]),
                        similarity_score=float(r[9]),
                        source_metadata_json=r[10],
                        chunk_metadata_json=r[11],
                    )
                )
            return results
        finally:
            cur.close()

    def get_summary_counts(self, embedding_model: str | None = None) -> dict[str, int]:
        conn = self._get_conn()
        cur = conn.cursor()
        counts = {"COMPLETED": 0, "PAUSED": 0, "PENDING": 0, "IN_PROGRESS": 0, "FAILED": 0, "CHUNKS": 0}
        try:
            if embedding_model:
                cur.execute(
                    f"""
                    SELECT status, COUNT(*) FROM [{self.schema}].[{self.rows_table}]
                    WHERE embedding_model = ? GROUP BY status
                    """,
                    (embedding_model,),
                )
            else:
                cur.execute(
                    f"SELECT status, COUNT(*) FROM [{self.schema}].[{self.rows_table}] GROUP BY status"
                )
            for row in cur.fetchall():
                counts[str(row[0])] = int(row[1])

            if embedding_model:
                cur.execute(
                    f"SELECT COUNT(*) FROM [{self.schema}].[{self.chunks_table}] WHERE embedding_model = ?",
                    (embedding_model,),
                )
            else:
                cur.execute(f"SELECT COUNT(*) FROM [{self.schema}].[{self.chunks_table}]")
            ch_row = cur.fetchone()
            counts["CHUNKS"] = int(ch_row[0]) if ch_row else 0
            return counts
        finally:
            cur.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
