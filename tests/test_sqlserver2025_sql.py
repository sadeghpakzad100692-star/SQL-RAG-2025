"""Unit tests for SQL Server 2025 DDL generation, identifier safety, and config inheritance."""

from __future__ import annotations

import pytest

from app.config import (
    AppConfig,
    DestinationSqlConfig,
    SqlConnectionConfig,
    quote_sql_identifier,
    validate_sql_identifier,
)
from app.storage.sqlserver2025_repo import SqlServer2025Repository, build_sqlserver2025_ddl


def test_build_sqlserver2025_ddl_contains_native_vector_objects() -> None:
    batches = build_sqlserver2025_ddl(
        schema="rag",
        runs_table="Vec_SqlVectorRuns",
        rows_table="Vec_SqlRowVectors",
        chunks_table="Vec_SqlRowChunks",
        view_name="Vec_v_SearchableSqlVectors",
        proc_name="Vec_sp_SearchSqlVectors",
        vector_dim=768,
    )
    full_sql = "\nGO\n".join(batches)
    assert "CREATE SCHEMA [rag]" in full_sql
    assert "CREATE TABLE [rag].[Vec_SqlVectorRuns]" in full_sql
    assert "CREATE TABLE [rag].[Vec_SqlRowVectors]" in full_sql
    assert "CREATE TABLE [rag].[Vec_SqlRowChunks]" in full_sql
    assert "embedding VECTOR(768) NOT NULL" in full_sql
    assert "CREATE OR ALTER VIEW [rag].[Vec_v_SearchableSqlVectors]" in full_sql
    assert "CREATE OR ALTER PROCEDURE [rag].[Vec_sp_SearchSqlVectors]" in full_sql
    assert "VECTOR_DISTANCE('cosine', c.embedding, @qvec)" in full_sql


def test_build_sqlserver2025_ddl_rejects_invalid_dim() -> None:
    with pytest.raises(ValueError):
        build_sqlserver2025_ddl("dbo", "r", "v", "c", "vw", "sp", vector_dim=0)
    with pytest.raises(ValueError):
        build_sqlserver2025_ddl("dbo", "r", "v", "c", "vw", "sp", vector_dim=2000)


def test_identifier_validation_blocks_sql_injection() -> None:
    assert validate_sql_identifier("dbo") == "dbo"
    assert validate_sql_identifier("Vec_Tables_1") == "Vec_Tables_1"
    with pytest.raises(ValueError):
        validate_sql_identifier("dbo; DROP TABLE Users;--")
    assert quote_sql_identifier("My Table]Name") == "[My Table]]Name]"


def test_effective_dest_sql_same_as_source_and_separate() -> None:
    cfg = AppConfig(
        source_sql=SqlConnectionConfig(server="10.0.0.5", port=1433, database="HospitalDB", username="reader"),
        dest_sql=DestinationSqlConfig(
            same_as_source=True,
            server="10.0.0.99",
            database="VectorDB",
            schema_name="vec",
            table_prefix="H_",
        ),
    )
    eff = cfg.effective_dest_sql()
    assert eff.server == "10.0.0.5"
    assert eff.database == "HospitalDB"
    assert eff.schema_name == "vec"
    assert eff.table_prefix == "H_"

    cfg.dest_sql.same_as_source = False
    eff2 = cfg.effective_dest_sql()
    assert eff2.server == "10.0.0.99"
    assert eff2.database == "VectorDB"


def test_repo_generate_ddl_script() -> None:
    dst = DestinationSqlConfig(schema_name="dbo", table_prefix="App_")
    repo = SqlServer2025Repository(config=dst, vector_dim=1024)
    script = repo.generate_ddl_script()
    assert "App_SqlRowChunks" in script
    assert "VECTOR(1024)" in script
    assert "GO" in script
