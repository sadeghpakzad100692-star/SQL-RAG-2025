-- =============================================================================
-- SQL-RAG-2025 - SQL Server 2025 (17.x) Native VECTOR Schema for SQL Table Rows
-- Default dimension: VECTOR(1024) (e.g., BAAI/bge-m3 or multilingual-e5-large)
-- Change VECTOR(1024) if your offline embedding model uses another dimension
-- (e.g. 768 for embeddinggemma-2 / nomic-embed-text, 384 for MiniLM; max float32 = 1998).
-- =============================================================================

IF OBJECT_ID(N'[dbo].[SqlVectorRuns]', N'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[SqlVectorRuns] (
        run_id UNIQUEIDENTIFIER NOT NULL PRIMARY KEY,
        source_server NVARCHAR(255) NOT NULL,
        source_database NVARCHAR(255) NOT NULL,
        selected_tables_json NVARCHAR(MAX) NOT NULL,
        embedding_provider NVARCHAR(100) NOT NULL,
        embedding_model NVARCHAR(255) NOT NULL,
        vector_dim INT NOT NULL,
        chunk_size INT NOT NULL,
        chunk_overlap INT NOT NULL,
        status NVARCHAR(32) NOT NULL, -- RUNNING, PAUSED, COMPLETED, FAILED, CANCELLED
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

    CREATE INDEX [IX_SqlVectorRuns_Status_Updated]
        ON [dbo].[SqlVectorRuns] (status, updated_at DESC);
END
GO

IF OBJECT_ID(N'[dbo].[SqlRowVectors]', N'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[SqlRowVectors] (
        row_vector_id BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        source_schema NVARCHAR(128) NOT NULL,
        source_table NVARCHAR(128) NOT NULL,
        row_key NVARCHAR(450) NOT NULL,
        selected_columns_json NVARCHAR(MAX) NOT NULL,
        row_hash CHAR(64) NOT NULL, -- SHA-256 of selected columns & values for delta detection
        embedding_model NVARCHAR(255) NOT NULL,
        vector_dim INT NOT NULL,
        status NVARCHAR(32) NOT NULL DEFAULT N'PENDING', -- PENDING, IN_PROGRESS, PAUSED, COMPLETED, FAILED, DELETED
        total_chunks INT NOT NULL DEFAULT 0,
        embedded_chunks INT NOT NULL DEFAULT 0,
        last_chunk_index INT NOT NULL DEFAULT -1, -- Chunk-level resume pointer
        source_metadata_json NVARCHAR(MAX) NULL,
        error_message NVARCHAR(MAX) NULL,
        last_run_id UNIQUEIDENTIFIER NULL,
        created_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        updated_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        completed_at DATETIME2(3) NULL,
        CONSTRAINT [UQ_SqlRowVectors_Table_Key_Model]
            UNIQUE (source_schema, source_table, row_key, embedding_model)
    );

    CREATE INDEX [IX_SqlRowVectors_Table_Model_Status]
        ON [dbo].[SqlRowVectors] (source_schema, source_table, embedding_model, status);

    CREATE INDEX [IX_SqlRowVectors_Hash]
        ON [dbo].[SqlRowVectors] (row_hash, embedding_model);
END
GO

IF OBJECT_ID(N'[dbo].[SqlRowChunks]', N'U') IS NULL
BEGIN
    CREATE TABLE [dbo].[SqlRowChunks] (
        chunk_id BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        row_vector_id BIGINT NOT NULL
            CONSTRAINT [FK_SqlRowChunks_RowVectors]
            FOREIGN KEY REFERENCES [dbo].[SqlRowVectors](row_vector_id)
            ON DELETE CASCADE,
        chunk_index INT NOT NULL,
        chunk_hash CHAR(64) NOT NULL,
        source_schema NVARCHAR(128) NOT NULL,
        source_table NVARCHAR(128) NOT NULL,
        row_key NVARCHAR(450) NOT NULL,
        column_names NVARCHAR(1000) NULL,
        content_text NVARCHAR(MAX) NOT NULL,
        metadata_json NVARCHAR(MAX) NULL,
        embedding VECTOR(1024) NOT NULL,
        embedding_model NVARCHAR(255) NOT NULL,
        created_at DATETIME2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        CONSTRAINT [UQ_SqlRowChunks_Row_Idx] UNIQUE (row_vector_id, chunk_index)
    );

    CREATE INDEX [IX_SqlRowChunks_RowVectorId]
        ON [dbo].[SqlRowChunks] (row_vector_id, chunk_index);

    CREATE INDEX [IX_SqlRowChunks_SourceTable]
        ON [dbo].[SqlRowChunks] (source_schema, source_table, embedding_model);
END
GO

CREATE OR ALTER VIEW [dbo].[v_SearchableSqlVectors] AS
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
FROM [dbo].[SqlRowChunks] AS c
INNER JOIN [dbo].[SqlRowVectors] AS r
    ON r.row_vector_id = c.row_vector_id
WHERE r.status = N'COMPLETED';
GO

CREATE OR ALTER PROCEDURE [dbo].[sp_SearchSqlVectors]
    @QueryVectorJson VARCHAR(MAX),
    @TopK INT = 10,
    @SourceTable NVARCHAR(128) = NULL,
    @SourceSchema NVARCHAR(128) = NULL,
    @MaxDistance FLOAT = NULL
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @qvec VECTOR(1024) = CAST(@QueryVectorJson AS VECTOR(1024));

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
    FROM [dbo].[SqlRowChunks] AS c
    INNER JOIN [dbo].[SqlRowVectors] AS r
        ON r.row_vector_id = c.row_vector_id
    WHERE r.status = N'COMPLETED'
      AND (@SourceTable IS NULL OR c.source_table = @SourceTable)
      AND (@SourceSchema IS NULL OR c.source_schema = @SourceSchema)
      AND (@MaxDistance IS NULL OR VECTOR_DISTANCE('cosine', c.embedding, @qvec) <= @MaxDistance)
    ORDER BY cosine_distance ASC;
END
GO
