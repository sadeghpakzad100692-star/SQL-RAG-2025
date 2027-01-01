-- =============================================================================
-- Optional SQL Server 2025 DiskANN Vector Index for Approximate Nearest Neighbor
-- Run only when SqlRowChunks grows large (e.g. > 50,000 chunks).
-- =============================================================================

-- Enable preview feature if required on your SQL Server 2025 build:
-- ALTER DATABASE SCOPED CONFIGURATION SET PREVIEW_FEATURES = ON;
-- GO

CREATE VECTOR INDEX [IX_SqlRowChunks_Embedding_DiskANN]
ON [dbo].[SqlRowChunks] ([embedding])
WITH (METRIC = 'cosine', TYPE = 'DiskANN');
GO
