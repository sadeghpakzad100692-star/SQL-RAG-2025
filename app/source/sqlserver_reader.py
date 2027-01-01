"""Production SQL Server source reader using pyodbc."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from app.config import SqlConnectionConfig, TableSelectionConfig, quote_sql_identifier
from app.models import ColumnMetadata, SourceRowData, TableMetadata
from app.source.base import SqlSourceReader, build_row_key
from app.utils.hashing import compute_row_hash


class SqlServerSourceReader(SqlSourceReader):
    """Reads metadata and streams rows from any source SQL Server database over pyodbc."""

    def __init__(self, config: SqlConnectionConfig) -> None:
        self.config = config
        self._conn: Any = None
        self._pyodbc: Any = None

    def _import_pyodbc(self) -> Any:
        if self._pyodbc is None:
            try:
                import pyodbc  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "بسته pyodbc نصب نیست. برای اتصال به SQL Server باید pyodbc "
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
        self._conn = pyodbc.connect(conn_str, autocommit=True)
        return self._conn

    def test_connection(self) -> tuple[bool, str]:
        try:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("SELECT @@VERSION, DB_NAME(), SUSER_SNAME()")
            row = cur.fetchone()
            cur.close()
            version_str = str(row[0]).splitlines()[0] if row else "Unknown"
            db_name = str(row[1]) if row and row[1] else self.config.database
            login_name = str(row[2]) if row and row[2] else self.config.username
            return (
                True,
                f"اتصال موفق به سیکوئل‌سرور منبع ({db_name}) | کاربر: {login_name} | نسخه: {version_str}",
            )
        except Exception as exc:
            return False, f"خطا در اتصال به سیکوئل‌سرور منبع: {exc}"

    def _get_primary_key_map(self, conn: Any) -> dict[tuple[str, str], list[str]]:
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT
                    s.name AS schema_name,
                    t.name AS table_name,
                    c.name AS column_name
                FROM sys.key_constraints AS kc
                INNER JOIN sys.tables AS t ON kc.parent_object_id = t.object_id
                INNER JOIN sys.schemas AS s ON t.schema_id = s.schema_id
                INNER JOIN sys.index_columns AS ic
                    ON ic.object_id = kc.parent_object_id
                   AND ic.index_id = kc.unique_index_id
                INNER JOIN sys.columns AS c
                    ON c.object_id = ic.object_id
                   AND c.column_id = ic.column_id
                WHERE kc.type = 'PK'
                ORDER BY s.name, t.name, ic.key_ordinal
                """
            )
            pk_map: dict[tuple[str, str], list[str]] = {}
            for row in cur.fetchall():
                key = (str(row[0]), str(row[1]))
                pk_map.setdefault(key, []).append(str(row[2]))
            return pk_map
        finally:
            cur.close()

    def list_tables(self, include_views: bool = False) -> list[TableMetadata]:
        conn = self._get_conn()
        pk_map = self._get_primary_key_map(conn)
        cur = conn.cursor()
        results: list[TableMetadata] = []
        try:
            cur.execute(
                """
                SELECT
                    s.name AS schema_name,
                    t.name AS table_name,
                    ISNULL(SUM(CASE WHEN p.index_id IN (0, 1) THEN p.rows ELSE 0 END), 0) AS row_count
                FROM sys.tables AS t
                INNER JOIN sys.schemas AS s ON t.schema_id = s.schema_id
                LEFT JOIN sys.partitions AS p ON t.object_id = p.object_id
                WHERE t.is_ms_shipped = 0
                GROUP BY s.name, t.name
                ORDER BY s.name, t.name
                """
            )
            for row in cur.fetchall():
                sch, tbl, cnt = str(row[0]), str(row[1]), int(row[2] or 0)
                results.append(
                    TableMetadata(
                        schema_name=sch,
                        table_name=tbl,
                        table_type="BASE TABLE",
                        approx_row_count=cnt,
                        primary_key_columns=list(pk_map.get((sch, tbl), [])),
                    )
                )

            if include_views:
                cur.execute(
                    """
                    SELECT s.name AS schema_name, v.name AS view_name
                    FROM sys.views AS v
                    INNER JOIN sys.schemas AS s ON v.schema_id = s.schema_id
                    WHERE v.is_ms_shipped = 0
                    ORDER BY s.name, v.name
                    """
                )
                for row in cur.fetchall():
                    sch, vw = str(row[0]), str(row[1])
                    results.append(
                        TableMetadata(
                            schema_name=sch,
                            table_name=vw,
                            table_type="VIEW",
                            approx_row_count=0,
                            primary_key_columns=[],
                        )
                    )
            return results
        finally:
            cur.close()

    def list_columns(self, schema_name: str, table_name: str) -> list[ColumnMetadata]:
        conn = self._get_conn()
        pk_cols = set(self._get_primary_key_map(conn).get((schema_name, table_name), []))
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT
                    COLUMN_NAME,
                    DATA_TYPE,
                    IS_NULLABLE,
                    CHARACTER_MAXIMUM_LENGTH,
                    ORDINAL_POSITION
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ?
                ORDER BY ORDINAL_POSITION
                """,
                (schema_name, table_name),
            )
            cols: list[ColumnMetadata] = []
            for row in cur.fetchall():
                col_name = str(row[0])
                cols.append(
                    ColumnMetadata(
                        column_name=col_name,
                        data_type=str(row[1]),
                        is_nullable=(str(row[2]).upper() == "YES"),
                        is_primary_key=(col_name in pk_cols),
                        max_length=int(row[3]) if row[3] is not None else None,
                        ordinal_position=int(row[4] or 0),
                    )
                )
            return cols
        finally:
            cur.close()

    def _build_where_sql(self, where_clause: str) -> str:
        cleaned = (where_clause or "").strip()
        if not cleaned:
            return ""
        if cleaned.upper().startswith("WHERE "):
            cleaned = cleaned[6:].strip()
        return f" WHERE {cleaned}" if cleaned else ""

    def count_rows(self, selection: TableSelectionConfig) -> int:
        conn = self._get_conn()
        cur = conn.cursor()
        q_schema = quote_sql_identifier(selection.schema_name or "dbo")
        q_table = quote_sql_identifier(selection.table_name)
        where_sql = self._build_where_sql(selection.where_clause)
        try:
            cur.execute(f"SELECT COUNT_BIG(*) FROM {q_schema}.{q_table} WITH (NOLOCK){where_sql}")
            row = cur.fetchone()
            return int(row[0]) if row else 0
        finally:
            cur.close()

    def iter_rows(
        self,
        selection: TableSelectionConfig,
        batch_size: int = 500,
    ) -> Iterator[SourceRowData]:
        if not selection.selected_columns:
            return

        conn = self._get_conn()
        schema_name = selection.schema_name or "dbo"
        table_name = selection.table_name
        q_schema = quote_sql_identifier(schema_name)
        q_table = quote_sql_identifier(table_name)

        # Combine key columns + selected columns without duplicates while preserving order
        key_cols = list(selection.key_columns)
        fetch_cols: list[str] = []
        for col in [*key_cols, *selection.selected_columns]:
            if col not in fetch_cols:
                fetch_cols.append(col)

        select_list = ", ".join(quote_sql_identifier(c) for c in fetch_cols)
        where_sql = self._build_where_sql(selection.where_clause)
        order_sql = (
            " ORDER BY " + ", ".join(quote_sql_identifier(c) for c in key_cols)
            if key_cols
            else ""
        )
        sql = f"SELECT {select_list} FROM {q_schema}.{q_table} WITH (NOLOCK){where_sql}{order_sql}"

        cur = conn.cursor()
        try:
            cur.execute(sql)
            row_idx = 0
            fetch_n = max(1, int(batch_size))
            while True:
                batch = cur.fetchmany(fetch_n)
                if not batch:
                    break
                for raw_row in batch:
                    row_idx += 1
                    row_dict = {col: raw_row[i] for i, col in enumerate(fetch_cols)}
                    row_key = build_row_key(key_cols, row_dict, fallback_index=row_idx)
                    selected_values = {col: row_dict.get(col) for col in selection.selected_columns}
                    row_hash = compute_row_hash(
                        source_schema=schema_name,
                        source_table=table_name,
                        selected_columns=selection.selected_columns,
                        column_values=selected_values,
                    )
                    yield SourceRowData(
                        source_schema=schema_name,
                        source_table=table_name,
                        row_key=row_key,
                        column_values=selected_values,
                        row_hash=row_hash,
                        selected_columns=list(selection.selected_columns),
                        key_columns=list(key_cols),
                    )
        finally:
            cur.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
