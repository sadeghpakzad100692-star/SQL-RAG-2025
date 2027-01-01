"""Resumable, pauseable, delta-aware SQL Server table vectorization engine.

Guarantees:
1. 100% offline execution (enforces offline guard before model creation).
2. Clean cooperative Pause between rows AND between chunk batches with atomic
   SQL Server transactions (zero half-committed chunks).
3. Cross-session & in-session Resume strictly from (last_chunk_index + 1) and
   remaining rows/tables.
4. Delta / Changed-Row Detection via SHA-256 hash of selected column values:
   - Unchanged COMPLETED rows are skipped automatically.
   - Modified rows (or rows whose selected columns changed) have stale chunks
     purged and are re-embedded automatically.
   - New rows are embedded automatically.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Callable

from app.config import AppConfig, TableSelectionConfig
from app.embedders.base import BaseTextEmbedder
from app.embedders.factory import create_text_embedder
from app.embedders.vllm_embeddinggemma2 import VllmEmbeddingGemma2Embedder
from app.models import (
    ChunkPayload,
    PipelineStats,
    RowStatus,
    RowVectorRecord,
    RunMode,
    RunStatus,
    SourceRowData,
    TableProgressEvent,
)
from app.offline_guard import enforce_offline_environment
from app.source.base import SqlSourceReader
from app.storage.base import VectorStoreRepository
from app.storage.sqlite_store import LocalCheckpointManager
from app.utils.text_normalize import build_chunks_for_row

logger = logging.getLogger(__name__)


class SqlVectorizationEngine:
    """Orchestrates SQL source scanning, SHA-256 delta detection, chunking, embedding, and DB commits."""

    def __init__(
        self,
        config: AppConfig,
        source_reader: SqlSourceReader,
        repository: VectorStoreRepository,
        checkpoint_manager: LocalCheckpointManager,
        text_embedder: BaseTextEmbedder | None = None,
        on_stats: Callable[[PipelineStats], None] | None = None,
        on_table_event: Callable[[TableProgressEvent], None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
        on_batch_committed: Callable[[RowVectorRecord, int, int], None] | None = None,
    ) -> None:
        enforce_offline_environment()
        self.config = config
        self.source_reader = source_reader
        self.repo = repository
        self.checkpoint_manager = checkpoint_manager
        self._text_embedder = text_embedder

        self._on_stats = on_stats
        self._on_table_event = on_table_event
        self._on_log = on_log
        self._on_batch_committed = on_batch_committed

        self._pause_event = threading.Event()
        self._stop_event = threading.Event()

    def request_pause(self) -> None:
        """Signal a clean cooperative pause after the current atomic chunk batch commits."""
        self._pause_event.set()
        self._emit_log("WARNING", "درخواست توقف موقت ثبت شد؛ پس از اتمام دسته فعلی متوقف می‌شود...")

    def request_stop(self) -> None:
        """Signal cancellation (also preserves already-committed chunks safely)."""
        self._stop_event.set()
        self._emit_log("WARNING", "درخواست لغو عملیات ثبت شد...")

    def _is_interrupted(self) -> bool:
        return self._pause_event.is_set() or self._stop_event.is_set()

    def _emit_log(self, level: str, message: str) -> None:
        lvl = getattr(logging, level.upper(), logging.INFO)
        logger.log(lvl, message)
        if self._on_log:
            try:
                self._on_log(level.upper(), message)
            except Exception:
                pass

    def _emit_stats(self, stats: PipelineStats) -> None:
        if self._on_stats:
            try:
                self._on_stats(stats)
            except Exception:
                pass

    def _emit_table_event(self, event: TableProgressEvent) -> None:
        if self._on_table_event:
            try:
                self._on_table_event(event)
            except Exception:
                pass

    def _ensure_embedder(self) -> BaseTextEmbedder:
        self.config.embedding.validate()
        if self._text_embedder is None:
            self._emit_log(
                "INFO",
                f"در حال بارگذاری مدل بردارساز آفلاین ({self.config.embedding.active_model_identifier()})...",
            )
            self._text_embedder = create_text_embedder(
                self.config.embedding,
                enforce_expected_dim=True,
            )
        return self._text_embedder

    def run(self, mode: RunMode = RunMode.START_NEW) -> PipelineStats:
        """Execute the SQL table vectorization pipeline according to the chosen RunMode."""
        self._pause_event.clear()
        self._stop_event.clear()

        stats = PipelineStats()
        start_time = time.monotonic()

        selections = self.config.active_table_selections()
        if not selections:
            raise ValueError(
                "حداقل یک جدول و یک ستون از سیکوئل‌سرور منبع باید برای بردارسازی انتخاب شود."
            )

        # 1. Initialize embedder & ensure destination vector schema exists
        text_embedder = self._ensure_embedder()
        model_id = text_embedder.model_name
        vector_dim = int(self.config.embedding.vector_dim)

        self.repo.ensure_schema(vector_dim=vector_dim)

        selected_tables_summary = [
            {
                "schema": s.schema_name,
                "table": s.table_name,
                "keys": list(s.key_columns),
                "columns": list(s.selected_columns),
                "where": s.where_clause,
            }
            for s in selections
        ]
        selected_tables_names = [s.full_name for s in selections]
        selected_tables_json = json.dumps(selected_tables_summary, ensure_ascii=False)

        # 2. Resolve Run ID according to RunMode
        if mode == RunMode.RESUME:
            saved_cp = self.checkpoint_manager.load_checkpoint()
            db_resumable = self.repo.get_latest_resumable_run()
            if db_resumable:
                run_id = str(db_resumable["run_id"])
                self._emit_log("INFO", f"ادامه جلسه قبلی از نقطه توقف (شناسه اجرا: {run_id})...")
                self.repo.update_run(run_id, status=RunStatus.RUNNING.value)
            elif saved_cp and saved_cp.get("run_id"):
                run_id = str(saved_cp["run_id"])
                self._emit_log("INFO", f"ادامه جلسه محلی قبلی (شناسه اجرا: {run_id})...")
            else:
                run_id = str(uuid.uuid4())
                self._emit_log(
                    "INFO",
                    "جلسه متوقف‌شده قبلی یافت نشد؛ بررسی رکوردهای ناتمام در پایگاه‌داده مقصد...",
                )
                self.repo.create_run(
                    run_id=run_id,
                    source_server=self.config.source_sql.server,
                    source_database=self.config.source_sql.database,
                    selected_tables_json=selected_tables_json,
                    embedding_provider=self.config.embedding.provider,
                    embedding_model=model_id,
                    vector_dim=vector_dim,
                    chunk_size=self.config.chunking.chunk_size,
                    chunk_overlap=self.config.chunking.chunk_overlap,
                    total_rows=0,
                    notes="Resume run",
                )
        else:
            old_run = self.repo.get_latest_resumable_run()
            if old_run and mode in (RunMode.SMART_RESTART, RunMode.START_NEW, RunMode.FORCE_REBUILD):
                self.repo.update_run(
                    str(old_run["run_id"]),
                    status=RunStatus.CANCELLED.value,
                    notes=f"Superseded by {mode.value}",
                )

            run_id = str(uuid.uuid4())
            self.repo.create_run(
                run_id=run_id,
                source_server=self.config.source_sql.server,
                source_database=self.config.source_sql.database,
                selected_tables_json=selected_tables_json,
                embedding_provider=self.config.embedding.provider,
                embedding_model=model_id,
                vector_dim=vector_dim,
                chunk_size=self.config.chunking.chunk_size,
                chunk_overlap=self.config.chunking.chunk_overlap,
                total_rows=0,
                notes=f"Mode: {mode.value}",
            )

        stats.run_id = run_id
        stats.run_status = RunStatus.RUNNING.value
        stats.total_tables = len(selections)

        # If RETRY_FAILED, collect target failed keys
        failed_key_filter: set[tuple[str, str, str]] | None = None
        if mode == RunMode.RETRY_FAILED:
            failed_recs = self.repo.list_rows_by_status(model_id, [RowStatus.FAILED.value])
            failed_key_filter = {
                (r.source_schema, r.source_table, r.row_key) for r in failed_recs
            }
            self._emit_log(
                "INFO",
                f"حالت تلاش مجدد خطاها: تعداد {len(failed_key_filter)} رکورد خطادار برای پردازش مجدد یافت شد.",
            )

        # 3. Pre-count rows across selected tables for accurate progress bar
        table_row_counts: dict[str, int] = {}
        total_rows_all = 0
        for sel in selections:
            try:
                cnt = self.source_reader.count_rows(sel)
            except Exception as exc:
                self._emit_log("WARNING", f"خطا در شمارش رکوردهای جدول {sel.full_name}: {exc}")
                cnt = 0
            table_row_counts[sel.full_name] = cnt
            total_rows_all += cnt
            self._emit_table_event(
                TableProgressEvent(
                    table_full_name=sel.full_name,
                    selected_columns=", ".join(sel.selected_columns),
                    key_columns=", ".join(sel.key_columns) or "(خودکار)",
                    status=RowStatus.PENDING.value,
                    total_rows=cnt,
                    message="در صف پردازش",
                )
            )

        stats.total_rows = (
            len(failed_key_filter) if failed_key_filter is not None else total_rows_all
        )
        stats.pending_rows = stats.total_rows
        stats.message = f"آماده پردازش {len(selections)} جدول ({stats.total_rows} رکورد)..."
        self._emit_stats(stats)

        self.repo.update_run(run_id, status=RunStatus.RUNNING.value, total_rows=stats.total_rows)
        self.checkpoint_manager.save_checkpoint(
            run_id=run_id,
            status=RunStatus.RUNNING.value,
            selected_tables=selected_tables_names,
            embedding_model=model_id,
            vector_dim=vector_dim,
            total_rows=stats.total_rows,
        )

        # 4. Main Table & Row Processing Loop
        paused_cleanly = False
        cancelled_cleanly = False
        last_cp_table = ""
        last_cp_row_key = ""
        last_cp_chunk = -1

        for sel in selections:
            if self._pause_event.is_set():
                paused_cleanly = True
                break
            if self._stop_event.is_set():
                cancelled_cleanly = True
                break

            tbl_name = sel.full_name
            tbl_total = table_row_counts.get(tbl_name, 0)
            tbl_processed = 0
            tbl_skipped = 0
            tbl_changed = 0
            tbl_failed = 0
            seen_keys: set[str] = set()

            stats.current_table = tbl_name
            stats.message = f"در حال بررسی و بردارسازی جدول {tbl_name}..."
            self._emit_stats(stats)
            self._emit_table_event(
                TableProgressEvent(
                    table_full_name=tbl_name,
                    selected_columns=", ".join(sel.selected_columns),
                    key_columns=", ".join(sel.key_columns) or "(خودکار)",
                    status=RowStatus.IN_PROGRESS.value,
                    total_rows=tbl_total,
                    message="در حال بارگذاری وضعیت قبلی و پویش رکوردها...",
                )
            )

            existing_map = self.repo.get_table_row_map(
                source_schema=sel.schema_name or "dbo",
                source_table=sel.table_name,
                embedding_model=model_id,
            )

            table_interrupted = False
            for src_row in self.source_reader.iter_rows(
                sel,
                batch_size=self.config.chunking.fetch_batch_size,
            ):
                if self._pause_event.is_set():
                    paused_cleanly = True
                    table_interrupted = True
                    break
                if self._stop_event.is_set():
                    cancelled_cleanly = True
                    table_interrupted = True
                    break

                seen_keys.add(src_row.row_key)

                if failed_key_filter is not None:
                    if (src_row.source_schema, src_row.source_table, src_row.row_key) not in failed_key_filter:
                        continue

                existing = existing_map.get(src_row.row_key)
                decision, rec = self._classify_row(
                    src_row=src_row,
                    existing=existing,
                    model_id=model_id,
                    vector_dim=vector_dim,
                    run_id=run_id,
                    mode=mode,
                )

                if decision == "SKIP":
                    stats.skipped_rows += 1
                    stats.pending_rows = max(0, stats.pending_rows - 1)
                    tbl_skipped += 1
                    if (tbl_skipped + tbl_processed) % 25 == 0:
                        self._emit_table_event(
                            TableProgressEvent(
                                table_full_name=tbl_name,
                                selected_columns=", ".join(sel.selected_columns),
                                key_columns=", ".join(sel.key_columns) or "(خودکار)",
                                status=RowStatus.IN_PROGRESS.value,
                                total_rows=tbl_total,
                                processed_rows=tbl_processed,
                                skipped_rows=tbl_skipped,
                                changed_rows=tbl_changed,
                                failed_rows=tbl_failed,
                                message=f"پردازش: {tbl_processed} | ردشده: {tbl_skipped}",
                            )
                        )
                        self._emit_stats(stats)
                    continue

                if decision == "CHANGED":
                    stats.changed_rows += 1
                    tbl_changed += 1

                assert rec is not None
                stats.current_row_key = src_row.row_key
                try:
                    row_paused, row_cancelled, last_idx = self._process_single_row(
                        src_row=src_row,
                        rec=rec,
                        text_embedder=text_embedder,
                        run_id=run_id,
                        selected_tables_names=selected_tables_names,
                        stats=stats,
                        start_time=start_time,
                    )
                    last_cp_table = tbl_name
                    last_cp_row_key = src_row.row_key
                    last_cp_chunk = last_idx

                    if row_paused:
                        paused_cleanly = True
                        table_interrupted = True
                        break
                    if row_cancelled:
                        cancelled_cleanly = True
                        table_interrupted = True
                        break

                    stats.processed_rows += 1
                    stats.pending_rows = max(0, stats.pending_rows - 1)
                    tbl_processed += 1

                except Exception as exc:
                    stats.failed_rows += 1
                    stats.pending_rows = max(0, stats.pending_rows - 1)
                    tbl_failed += 1
                    err_msg = str(exc)
                    self._emit_log(
                        "ERROR",
                        f"خطا در پردازش رکورد {tbl_name} [کلید={src_row.row_key}]: {err_msg}",
                    )
                    if rec.row_vector_id is not None:
                        self.repo.mark_row_status(
                            rec.row_vector_id,
                            status=RowStatus.FAILED.value,
                            error_message=err_msg,
                        )

                self._emit_table_event(
                    TableProgressEvent(
                        table_full_name=tbl_name,
                        selected_columns=", ".join(sel.selected_columns),
                        key_columns=", ".join(sel.key_columns) or "(خودکار)",
                        status=RowStatus.IN_PROGRESS.value,
                        total_rows=tbl_total,
                        processed_rows=tbl_processed,
                        skipped_rows=tbl_skipped,
                        changed_rows=tbl_changed,
                        failed_rows=tbl_failed,
                        message=f"رکورد {src_row.row_key} | تغییریافته: {tbl_changed}",
                    )
                )
                self._emit_stats(stats)

            if table_interrupted:
                self._emit_table_event(
                    TableProgressEvent(
                        table_full_name=tbl_name,
                        selected_columns=", ".join(sel.selected_columns),
                        key_columns=", ".join(sel.key_columns) or "(خودکار)",
                        status=RowStatus.PAUSED.value,
                        total_rows=tbl_total,
                        processed_rows=tbl_processed,
                        skipped_rows=tbl_skipped,
                        changed_rows=tbl_changed,
                        failed_rows=tbl_failed,
                        message=f"متوقف موقت در کلید {last_cp_row_key}",
                    )
                )
                break

            # Optional cleanup of deleted source rows (only when full table scan completed)
            if (
                self.config.chunking.mark_deleted_rows
                and mode != RunMode.RETRY_FAILED
            ):
                deleted_cnt = self.repo.mark_missing_rows_deleted(
                    source_schema=sel.schema_name or "dbo",
                    source_table=sel.table_name,
                    embedding_model=model_id,
                    active_row_keys=seen_keys,
                )
                if deleted_cnt > 0:
                    self._emit_log(
                        "INFO",
                        f"جدول {tbl_name}: تعداد {deleted_cnt} رکورد حذف‌شده از منبع، در مقصد پاک‌سازی شد.",
                    )

            stats.completed_tables += 1
            self._emit_table_event(
                TableProgressEvent(
                    table_full_name=tbl_name,
                    selected_columns=", ".join(sel.selected_columns),
                    key_columns=", ".join(sel.key_columns) or "(خودکار)",
                    status=RowStatus.COMPLETED.value,
                    total_rows=tbl_total,
                    processed_rows=tbl_processed,
                    skipped_rows=tbl_skipped,
                    changed_rows=tbl_changed,
                    failed_rows=tbl_failed,
                    message=(
                        f"تکمیل شد ({tbl_processed} امبد، {tbl_changed} تغییریافته، "
                        f"{tbl_skipped} ردشده، {tbl_failed} خطا)"
                    ),
                )
            )
            self._emit_log(
                "INFO",
                f"جدول {tbl_name} تکمیل شد: {tbl_processed} رکورد امبد شد "
                f"({tbl_changed} تغییریافته)، {tbl_skipped} بدون تغییر رد شد، {tbl_failed} خطا.",
            )
            self._emit_stats(stats)

        # 5. Finalize Run & Checkpoint State
        if paused_cleanly:
            final_status = RunStatus.PAUSED.value
            stats.message = (
                f"پردازش با موفقیت متوقف موقت شد ({stats.processed_rows} تکمیل، "
                f"{stats.skipped_rows} بدون تغییر، {stats.pending_rows} باقیمانده). آماده ادامه از نقطه توقف."
            )
        elif cancelled_cleanly:
            final_status = RunStatus.CANCELLED.value
            stats.message = "عملیات توسط کاربر متوقف شد (قطعات ثبت‌شده قبلی محفوظ هستند)."
        else:
            final_status = RunStatus.COMPLETED.value
            stats.message = (
                f"پردازش با موفقیت پایان یافت: {stats.processed_rows} رکورد امبد شد "
                f"({stats.changed_rows} تغییریافته)، {stats.skipped_rows} بدون تغییر رد شد، "
                f"{stats.failed_rows} خطا."
            )

        stats.run_status = final_status
        self.repo.update_run(
            run_id,
            status=final_status,
            total_rows=stats.total_rows,
            processed_rows=stats.processed_rows,
            skipped_rows=stats.skipped_rows,
            changed_rows=stats.changed_rows,
            failed_rows=stats.failed_rows,
            notes=stats.message,
        )
        self.checkpoint_manager.save_checkpoint(
            run_id=run_id,
            status=final_status,
            selected_tables=selected_tables_names,
            embedding_model=model_id,
            vector_dim=vector_dim,
            last_table=last_cp_table,
            last_row_key=last_cp_row_key,
            last_chunk_index=last_cp_chunk,
            processed_rows=stats.processed_rows,
            skipped_rows=stats.skipped_rows,
            changed_rows=stats.changed_rows,
            failed_rows=stats.failed_rows,
            total_rows=stats.total_rows,
        )
        self._emit_log("INFO", stats.message)
        self._emit_stats(stats)
        return stats

    def _classify_row(
        self,
        src_row: SourceRowData,
        existing: RowVectorRecord | None,
        model_id: str,
        vector_dim: int,
        run_id: str,
        mode: RunMode,
    ) -> tuple[str, RowVectorRecord | None]:
        """Decide whether a row should be SKIPped, embedded as NEW, re-embedded as CHANGED, or RESUMEd."""
        selected_cols_json = json.dumps(src_row.selected_columns, ensure_ascii=False)
        meta_json = json.dumps(
            {
                "key_columns": src_row.key_columns,
                "selected_columns": src_row.selected_columns,
            },
            ensure_ascii=False,
        )

        if mode == RunMode.FORCE_REBUILD:
            rec = RowVectorRecord(
                row_vector_id=existing.row_vector_id if existing else None,
                source_schema=src_row.source_schema,
                source_table=src_row.source_table,
                row_key=src_row.row_key,
                selected_columns_json=selected_cols_json,
                row_hash=src_row.row_hash,
                embedding_model=model_id,
                vector_dim=vector_dim,
                status=RowStatus.PENDING.value,
                total_chunks=0,
                embedded_chunks=0,
                last_chunk_index=-1,
                source_metadata_json=meta_json,
                last_run_id=run_id,
            )
            rid = self.repo.upsert_row_record(rec)
            self.repo.delete_row_chunks(rid)
            return "NEW", rec

        if existing is not None:
            same_content = (
                existing.row_hash == src_row.row_hash
                and existing.vector_dim == vector_dim
            )
            if existing.status == RowStatus.COMPLETED.value and same_content:
                return "SKIP", None

            if not same_content:
                # Row data or selected columns changed -> delete stale chunks and re-embed
                if existing.row_vector_id is not None:
                    self.repo.delete_row_chunks(existing.row_vector_id)
                rec = RowVectorRecord(
                    row_vector_id=existing.row_vector_id,
                    source_schema=src_row.source_schema,
                    source_table=src_row.source_table,
                    row_key=src_row.row_key,
                    selected_columns_json=selected_cols_json,
                    row_hash=src_row.row_hash,
                    embedding_model=model_id,
                    vector_dim=vector_dim,
                    status=RowStatus.IN_PROGRESS.value,
                    total_chunks=0,
                    embedded_chunks=0,
                    last_chunk_index=-1,
                    source_metadata_json=meta_json,
                    last_run_id=run_id,
                )
                self.repo.upsert_row_record(rec)
                return "CHANGED", rec

            # Same hash, not COMPLETED (PAUSED / IN_PROGRESS / PENDING / FAILED)
            if existing.status == RowStatus.FAILED.value and mode == RunMode.RETRY_FAILED:
                if existing.row_vector_id is not None:
                    self.repo.delete_row_chunks(existing.row_vector_id)
                existing.last_chunk_index = -1
                existing.embedded_chunks = 0
            existing.status = RowStatus.IN_PROGRESS.value
            existing.last_run_id = run_id
            existing.source_metadata_json = meta_json
            self.repo.upsert_row_record(existing)
            return "RESUME", existing

        # Brand new row
        rec = RowVectorRecord(
            row_vector_id=None,
            source_schema=src_row.source_schema,
            source_table=src_row.source_table,
            row_key=src_row.row_key,
            selected_columns_json=selected_cols_json,
            row_hash=src_row.row_hash,
            embedding_model=model_id,
            vector_dim=vector_dim,
            status=RowStatus.IN_PROGRESS.value,
            total_chunks=0,
            embedded_chunks=0,
            last_chunk_index=-1,
            source_metadata_json=meta_json,
            last_run_id=run_id,
        )
        self.repo.upsert_row_record(rec)
        return "NEW", rec

    def _process_single_row(
        self,
        src_row: SourceRowData,
        rec: RowVectorRecord,
        text_embedder: BaseTextEmbedder,
        run_id: str,
        selected_tables_names: list[str],
        stats: PipelineStats,
        start_time: float,
    ) -> tuple[bool, bool, int]:
        """Chunk, embed, and atomically commit one source SQL row with chunk-level resume."""
        assert rec.row_vector_id is not None
        all_chunks = build_chunks_for_row(
            source_schema=src_row.source_schema,
            source_table=src_row.source_table,
            row_key=src_row.row_key,
            selected_columns=src_row.selected_columns,
            column_values=src_row.column_values,
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
            normalize_persian=self.config.chunking.normalize_persian,
            include_table_header=self.config.chunking.include_table_header,
            include_column_labels=self.config.chunking.include_column_labels,
        )

        if not all_chunks:
            if self.config.chunking.skip_empty_rows:
                self.repo.mark_row_status(
                    rec.row_vector_id,
                    status=RowStatus.COMPLETED.value,
                    total_chunks=0,
                    embedded_chunks=0,
                    last_chunk_index=-1,
                )
                return False, False, -1
            all_chunks = [
                ChunkPayload(
                    chunk_index=0,
                    chunk_hash=src_row.row_hash,
                    column_names=", ".join(src_row.selected_columns),
                    content_text=f"جدول: {src_row.source_schema}.{src_row.source_table} | کلید: {src_row.row_key}",
                )
            ]

        total_chunks = len(all_chunks)
        rec.total_chunks = total_chunks
        stats.current_row_total_chunks = total_chunks

        start_chunk_idx = rec.last_chunk_index + 1
        if start_chunk_idx >= total_chunks:
            self.repo.mark_row_status(
                rec.row_vector_id,
                status=RowStatus.COMPLETED.value,
                total_chunks=total_chunks,
                embedded_chunks=total_chunks,
                last_chunk_index=total_chunks - 1,
            )
            return False, False, total_chunks - 1

        batch_size = max(1, int(self.config.embedding.batch_size))
        model_id = text_embedder.model_name
        vector_dim = int(self.config.embedding.vector_dim)
        row_title = f"{src_row.source_schema}.{src_row.source_table}#{src_row.row_key}"

        for batch_start in range(start_chunk_idx, total_chunks, batch_size):
            if self._pause_event.is_set():
                self.repo.mark_row_status(
                    rec.row_vector_id,
                    status=RowStatus.PAUSED.value,
                    total_chunks=total_chunks,
                    embedded_chunks=rec.embedded_chunks,
                    last_chunk_index=rec.last_chunk_index,
                )
                stats.paused_rows += 1
                return True, False, rec.last_chunk_index

            if self._stop_event.is_set():
                self.repo.mark_row_status(
                    rec.row_vector_id,
                    status=RowStatus.PAUSED.value,
                    total_chunks=total_chunks,
                    embedded_chunks=rec.embedded_chunks,
                    last_chunk_index=rec.last_chunk_index,
                )
                return False, True, rec.last_chunk_index

            batch = all_chunks[batch_start : batch_start + batch_size]
            batch_texts = [c.content_text for c in batch]
            if isinstance(text_embedder, VllmEmbeddingGemma2Embedder):
                vectors = text_embedder.embed_documents(
                    batch_texts,
                    titles=[row_title] * len(batch),
                )
            else:
                vectors = text_embedder.embed_documents(batch_texts)

            for ch, vec in zip(batch, vectors):
                ch.embedding = vec

            last_idx_in_batch = batch[-1].chunk_index
            embedded_so_far = last_idx_in_batch + 1
            is_final_batch = embedded_so_far >= total_chunks

            if is_final_batch:
                new_status = RowStatus.COMPLETED.value
            elif self._pause_event.is_set():
                new_status = RowStatus.PAUSED.value
            else:
                new_status = RowStatus.IN_PROGRESS.value

            self.repo.save_chunk_batch_and_checkpoint(
                row_vector_id=rec.row_vector_id,
                source_schema=src_row.source_schema,
                source_table=src_row.source_table,
                row_key=src_row.row_key,
                chunks=batch,
                embedding_model=model_id,
                new_last_chunk_index=last_idx_in_batch,
                embedded_chunks_count=embedded_so_far,
                total_chunks=total_chunks,
                status=new_status,
                source_metadata_json=rec.source_metadata_json,
            )

            rec.last_chunk_index = last_idx_in_batch
            rec.embedded_chunks = embedded_so_far
            rec.status = new_status

            stats.total_chunks_embedded += len(batch)
            stats.current_chunk = embedded_so_far
            elapsed = max(0.001, time.monotonic() - start_time)
            stats.chunks_per_second = stats.total_chunks_embedded / elapsed

            self.checkpoint_manager.save_checkpoint(
                run_id=run_id,
                status=RunStatus.PAUSED.value if self._pause_event.is_set() else RunStatus.RUNNING.value,
                selected_tables=selected_tables_names,
                embedding_model=model_id,
                vector_dim=vector_dim,
                last_table=f"{src_row.source_schema}.{src_row.source_table}",
                last_row_key=src_row.row_key,
                last_chunk_index=last_idx_in_batch,
                processed_rows=stats.processed_rows + (1 if is_final_batch else 0),
                skipped_rows=stats.skipped_rows,
                changed_rows=stats.changed_rows,
                failed_rows=stats.failed_rows,
                total_rows=stats.total_rows,
            )

            if self._on_batch_committed:
                self._on_batch_committed(rec, embedded_so_far, total_chunks)

            if not is_final_batch and self._pause_event.is_set():
                stats.paused_rows += 1
                return True, False, last_idx_in_batch
            if not is_final_batch and self._stop_event.is_set():
                return False, True, last_idx_in_batch

        return False, False, rec.last_chunk_index
