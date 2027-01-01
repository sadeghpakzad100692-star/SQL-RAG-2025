"""Local SQLite source reader (mirrors SQL Server source behavior for offline testing)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

from app.config import TableSelectionConfig, quote_sql_identifier
from app.models import ColumnMetadata, SourceRowData, TableMetadata
from app.source.base import SqlSourceReader, build_row_key
from app.utils.hashing import compute_row_hash


class SqliteSourceReader(SqlSourceReader):
    """Reads tables, columns, and rows from a local SQLite database for offline testing."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if not self.db_path.exists():
                raise FileNotFoundError(
                    f"فایل پایگاه‌داده تست منبع SQLite یافت نشد: {self.db_path}"
                )
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def test_connection(self) -> tuple[bool, str]:
        try:
            conn = self._get_conn()
            conn.execute("SELECT 1").fetchone()
            return True, f"اتصال موفق به پایگاه‌داده تست منبع SQLite ({self.db_path})"
        except Exception as exc:
            return False, f"خطا در اتصال به SQLite منبع: {exc}"

    def list_tables(self, include_views: bool = False) -> list[TableMetadata]:
        conn = self._get_conn()
        types = ("table", "view") if include_views else ("table",)
        placeholders = ",".join("?" for _ in types)
        rows = conn.execute(
            f"""
            SELECT name, type FROM sqlite_master
            WHERE type IN ({placeholders}) AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """,
            types,
        ).fetchall()

        results: list[TableMetadata] = []
        for r in rows:
            tbl_name = str(r["name"])
            tbl_type = "VIEW" if str(r["type"]) == "view" else "BASE TABLE"
            q_tbl = quote_sql_identifier(tbl_name)
            cnt_row = conn.execute(f"SELECT COUNT(*) FROM {q_tbl}").fetchone()
            cnt = int(cnt_row[0]) if cnt_row else 0

            pk_cols: list[tuple[int, str]] = []
            for col_info in conn.execute(f"PRAGMA table_info({q_tbl})").fetchall():
                pk_ord = int(col_info["pk"] or 0)
                if pk_ord > 0:
                    pk_cols.append((pk_ord, str(col_info["name"])))
            pk_cols.sort(key=lambda x: x[0])

            results.append(
                TableMetadata(
                    schema_name="dbo",
                    table_name=tbl_name,
                    table_type=tbl_type,
                    approx_row_count=cnt,
                    primary_key_columns=[name for _, name in pk_cols],
                )
            )
        return results

    def list_columns(self, schema_name: str, table_name: str) -> list[ColumnMetadata]:
        conn = self._get_conn()
        q_tbl = quote_sql_identifier(table_name)
        cols: list[ColumnMetadata] = []
        for row in conn.execute(f"PRAGMA table_info({q_tbl})").fetchall():
            cols.append(
                ColumnMetadata(
                    column_name=str(row["name"]),
                    data_type=str(row["type"] or "TEXT"),
                    is_nullable=(int(row["notnull"] or 0) == 0),
                    is_primary_key=(int(row["pk"] or 0) > 0),
                    max_length=None,
                    ordinal_position=int(row["cid"]) + 1,
                )
            )
        return cols

    def _build_where_sql(self, where_clause: str) -> str:
        cleaned = (where_clause or "").strip()
        if not cleaned:
            return ""
        if cleaned.upper().startswith("WHERE "):
            cleaned = cleaned[6:].strip()
        return f" WHERE {cleaned}" if cleaned else ""

    def count_rows(self, selection: TableSelectionConfig) -> int:
        conn = self._get_conn()
        q_tbl = quote_sql_identifier(selection.table_name)
        where_sql = self._build_where_sql(selection.where_clause)
        row = conn.execute(f"SELECT COUNT(*) FROM {q_tbl}{where_sql}").fetchone()
        return int(row[0]) if row else 0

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
        q_tbl = quote_sql_identifier(table_name)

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
        cur = conn.execute(f"SELECT {select_list} FROM {q_tbl}{where_sql}{order_sql}")
        row_idx = 0
        fetch_n = max(1, int(batch_size))
        try:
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
