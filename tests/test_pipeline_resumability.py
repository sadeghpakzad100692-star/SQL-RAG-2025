"""End-to-end tests for multi-table/column selection, pause/resume, delta changes, and search."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.config import (
    AppConfig,
    ChunkingConfig,
    DestinationSqlConfig,
    EmbeddingConfig,
    SqlConnectionConfig,
    TableSelectionConfig,
)
from app.embedders.test_embedder import DeterministicLocalTestEmbedder
from app.models import RunMode, RunStatus
from app.pipeline.engine import SqlVectorizationEngine
from app.source.sqlite_reader import SqliteSourceReader
from app.storage.sqlite_store import LocalCheckpointManager, SqliteVectorRepository


def _create_sample_source_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE Patients (
            PatientID INTEGER PRIMARY KEY,
            FullName TEXT NOT NULL,
            Diagnosis TEXT NOT NULL,
            SecretNote TEXT NOT NULL
        );
        INSERT INTO Patients VALUES (1, 'علی رضایی', 'تنگی نفس و سرفه مزمن در معاینه ریه', 'INTERNAL-ONLY-1');
        INSERT INTO Patients VALUES (2, 'سارا محمدی', 'سردرد میگرنی شدید همراه با سرگیجه', 'INTERNAL-ONLY-2');
        INSERT INTO Patients VALUES (3, 'حسین کریمی', 'درد قفسه سینه و تپش قلب در نوار قلب', 'INTERNAL-ONLY-3');

        CREATE TABLE LabResults (
            LabID INTEGER PRIMARY KEY,
            TestName TEXT NOT NULL,
            Summary TEXT NOT NULL
        );
        INSERT INTO LabResults VALUES (101, 'CBC', 'کاهش هموگلوبین و کم خونی خفیف ' || 'توضیحات تکمیلی آزمایش خون ' || 'گزارش نهایی آزمایشگاه');
        INSERT INTO LabResults VALUES (102, 'HbA1c', 'قند خون سه ماهه بالاتر از حد نرمال در بیمار دیابتی');
        """
    )
    conn.commit()
    conn.close()


def _make_config(tmp_path: Path, src_db: Path, dst_db: Path) -> AppConfig:
    return AppConfig(
        source_sql=SqlConnectionConfig(use_sqlite_local_test=True, sqlite_db_path=str(src_db)),
        dest_sql=DestinationSqlConfig(
            same_as_source=False,
            use_sqlite_local_test=True,
            sqlite_db_path=str(dst_db),
        ),
        table_selections=[
            TableSelectionConfig(
                schema_name="dbo",
                table_name="Patients",
                key_columns=["PatientID"],
                selected_columns=["FullName", "Diagnosis"],  # SecretNote intentionally excluded!
                enabled=True,
            ),
            TableSelectionConfig(
                schema_name="dbo",
                table_name="LabResults",
                key_columns=["LabID"],
                selected_columns=["TestName", "Summary"],
                enabled=True,
            ),
        ],
        embedding=EmbeddingConfig(provider="offline_test_hash", vector_dim=64, batch_size=2),
        chunking=ChunkingConfig(chunk_size=120, chunk_overlap=20, mark_deleted_rows=True),
        checkpoint_db_path=str(tmp_path / "checkpoint.sqlite3"),
    )


def test_multitable_selection_delta_changes_and_search(tmp_path: Path) -> None:
    src_db = tmp_path / "source.sqlite3"
    dst_db = tmp_path / "dest.sqlite3"
    _create_sample_source_db(src_db)

    cfg = _make_config(tmp_path, src_db, dst_db)
    reader = SqliteSourceReader(src_db)
    repo = SqliteVectorRepository(dst_db, vector_dim=64)
    cp = LocalCheckpointManager(cfg.checkpoint_db_path)
    embedder = DeterministicLocalTestEmbedder(dim=64)

    try:
        # Verify metadata discovery
        tables = reader.list_tables()
        assert {t.table_name for t in tables} == {"Patients", "LabResults"}
        p_cols = reader.list_columns("dbo", "Patients")
        assert [c.column_name for c in p_cols if c.is_primary_key] == ["PatientID"]

        # 1. Initial run embeds all 5 rows across 2 tables
        engine = SqlVectorizationEngine(cfg, reader, repo, cp, text_embedder=embedder)
        stats1 = engine.run(RunMode.START_NEW)
        assert stats1.run_status == RunStatus.COMPLETED.value
        assert stats1.processed_rows == 5
        assert stats1.skipped_rows == 0
        assert stats1.failed_rows == 0

        # Ensure excluded column SecretNote is NEVER stored in chunks
        all_hits = repo.search_similar(embedder.embed_query("INTERNAL-ONLY-1"), top_k=20)
        assert all("INTERNAL-ONLY" not in h.content_text for h in all_hits)

        # 2. Smart restart with NO changes skips 100% of rows
        stats2 = engine.run(RunMode.SMART_RESTART)
        assert stats2.processed_rows == 0
        assert stats2.skipped_rows == 5
        assert stats2.changed_rows == 0

        # 3. Modify 1 row, insert 1 new row, delete 1 row in Source DB
        conn = sqlite3.connect(str(src_db))
        conn.execute(
            "UPDATE Patients SET Diagnosis = 'آسم آلرژیک فصلی و خس خس سینه' WHERE PatientID = 1"
        )
        conn.execute(
            "INSERT INTO Patients VALUES (4, 'مریم احمدی', 'شکستگی مچ دست راست در رادیولوژی', 'SECRET-4')"
        )
        conn.execute("DELETE FROM LabResults WHERE LabID = 102")
        conn.commit()
        conn.close()

        # Smart restart detects 1 changed + 1 new = 2 processed, 3 unchanged skipped, 1 deleted
        stats3 = engine.run(RunMode.SMART_RESTART)
        assert stats3.processed_rows == 2
        assert stats3.changed_rows == 1
        assert stats3.skipped_rows == 3
        assert stats3.failed_rows == 0

        # Verify updated text is searchable and filtered by table
        hits = repo.search_similar(
            embedder.embed_query("آسم آلرژیک خس خس سینه"),
            top_k=3,
            source_table="Patients",
        )
        assert len(hits) >= 1
        assert hits[0].row_key == "1"
        assert "آسم آلرژیک" in hits[0].content_text

        # Verify deleted row 102 was cleaned up
        deleted_rec = repo.get_row_record("dbo", "LabResults", "102", embedder.model_name)
        assert deleted_rec is not None
        assert deleted_rec.status == "DELETED"
    finally:
        reader.close()
        repo.close()


def test_pause_and_resume_exact_checkpoint(tmp_path: Path) -> None:
    src_db = tmp_path / "source_pause.sqlite3"
    dst_db = tmp_path / "dest_pause.sqlite3"
    _create_sample_source_db(src_db)

    cfg = _make_config(tmp_path, src_db, dst_db)
    reader = SqliteSourceReader(src_db)
    repo = SqliteVectorRepository(dst_db, vector_dim=64)
    cp = LocalCheckpointManager(cfg.checkpoint_db_path)
    embedder = DeterministicLocalTestEmbedder(dim=64)

    try:
        batches_seen = 0

        def _pause_after_two_batches(_rec, _embedded, _total) -> None:
            nonlocal batches_seen
            batches_seen += 1
            if batches_seen == 2:
                engine.request_pause()

        engine = SqlVectorizationEngine(
            cfg,
            reader,
            repo,
            cp,
            text_embedder=embedder,
            on_batch_committed=_pause_after_two_batches,
        )
        stats_paused = engine.run(RunMode.START_NEW)
        assert stats_paused.run_status == RunStatus.PAUSED.value
        assert stats_paused.processed_rows == 2

        saved = cp.load_checkpoint()
        assert saved is not None
        assert saved["status"] == RunStatus.PAUSED.value

        # Resume in a brand new engine instance (simulating app restart!)
        engine2 = SqlVectorizationEngine(cfg, reader, repo, cp, text_embedder=embedder)
        stats_resumed = engine2.run(RunMode.RESUME)
        assert stats_resumed.run_status == RunStatus.COMPLETED.value
        assert stats_resumed.skipped_rows == 2
        assert stats_resumed.processed_rows == 3

        counts = repo.get_summary_counts(embedder.model_name)
        assert counts["COMPLETED"] == 5
    finally:
        reader.close()
        repo.close()
