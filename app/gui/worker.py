"""Background Qt worker threads for non-blocking SQL vectorization and vector search."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from app.config import AppConfig
from app.embedders.factory import create_text_embedder
from app.models import PipelineStats, RunMode, TableProgressEvent
from app.pipeline.engine import SqlVectorizationEngine
from app.source import create_source_reader
from app.storage import LocalCheckpointManager, create_repository


class VectorizationWorker(QThread):
    """Runs SqlVectorizationEngine in a dedicated worker thread with live Qt signals."""

    stats_updated = Signal(object)       # PipelineStats
    table_updated = Signal(object)       # TableProgressEvent
    log_emitted = Signal(str, str)       # (level, message)
    finished_with_stats = Signal(object) # PipelineStats
    failed_with_error = Signal(str)      # error message

    def __init__(self, config: AppConfig, mode: RunMode) -> None:
        super().__init__()
        self.config = config
        self.mode = mode
        self._engine: SqlVectorizationEngine | None = None

    def request_pause(self) -> None:
        if self._engine is not None:
            self._engine.request_pause()

    def request_stop(self) -> None:
        if self._engine is not None:
            self._engine.request_stop()

    def run(self) -> None:
        source_reader = None
        repo = None
        try:
            source_reader = create_source_reader(self.config.source_sql)
            dest_cfg = self.config.effective_dest_sql()
            repo = create_repository(dest_cfg, vector_dim=int(self.config.embedding.vector_dim))
            cp_mgr = LocalCheckpointManager(self.config.checkpoint_db_path)

            self._engine = SqlVectorizationEngine(
                config=self.config,
                source_reader=source_reader,
                repository=repo,
                checkpoint_manager=cp_mgr,
                on_stats=lambda s: self.stats_updated.emit(s),
                on_table_event=lambda e: self.table_updated.emit(e),
                on_log=lambda lvl, msg: self.log_emitted.emit(lvl, msg),
            )
            final_stats: PipelineStats = self._engine.run(mode=self.mode)
            self.finished_with_stats.emit(final_stats)
        except Exception as exc:
            self.log_emitted.emit("ERROR", f"خطای بحرانی در پردازش: {exc}")
            self.failed_with_error.emit(str(exc))
        finally:
            if source_reader is not None:
                source_reader.close()
            if repo is not None:
                repo.close()


class SearchWorker(QThread):
    """Runs offline semantic similarity search against Destination SQL Server / SQLite."""

    results_ready = Signal(list)
    failed_with_error = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        query_text: str,
        top_k: int = 10,
        source_table: str | None = None,
        source_schema: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.query_text = query_text
        self.top_k = top_k
        self.source_table = source_table or None
        self.source_schema = source_schema or None

    def run(self) -> None:
        repo = None
        try:
            embedder = create_text_embedder(self.config.embedding, enforce_expected_dim=True)
            q_vec = embedder.embed_query(self.query_text)

            dest_cfg = self.config.effective_dest_sql()
            repo = create_repository(dest_cfg, vector_dim=int(self.config.embedding.vector_dim))
            results = repo.search_similar(
                query_vector=q_vec,
                top_k=self.top_k,
                source_table=self.source_table,
                source_schema=self.source_schema,
            )
            self.results_ready.emit(results)
        except Exception as exc:
            self.failed_with_error.emit(str(exc))
        finally:
            if repo is not None:
                repo.close()
