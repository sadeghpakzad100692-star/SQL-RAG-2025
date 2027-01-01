"""Application configuration dataclasses with JSON persistence for SQL-RAG-2025."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SAFE_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SQLSERVER_2025_MAX_FLOAT32_DIM = 1998


def validate_sql_identifier(name: str, label: str = "identifier") -> str:
    """Validate destination SQL schema or table identifier strictly to prevent SQL injection."""
    cleaned = name.strip()
    if not SAFE_SQL_IDENT_RE.match(cleaned):
        raise ValueError(
            f"شناسه SQL نامعتبر برای {label}: {name!r}. "
            "فقط حروف انگلیسی، ارقام و خط زیر (_) مجاز است و باید با حرف یا _ شروع شود."
        )
    return cleaned


def quote_sql_identifier(name: str) -> str:
    """Safely bracket-quote a SQL Server object/column name (equivalent to T-SQL QUOTENAME)."""
    cleaned = name.strip()
    if not cleaned or "\x00" in cleaned or len(cleaned) > 128:
        raise ValueError(f"نام شیء/ستون SQL نامعتبر است: {name!r}")
    return "[" + cleaned.replace("]", "]]") + "]"


@dataclass
class SqlConnectionConfig:
    """SQL Server connection configuration (used for both Source and Destination)."""

    use_sqlite_local_test: bool = False
    sqlite_db_path: str = "data/source_test.sqlite3"

    driver: str = "ODBC Driver 18 for SQL Server"
    server: str = "localhost"
    port: int = 1433
    database: str = "SourceDB"
    trusted_connection: bool = False
    username: str = "sa"
    password: str = ""
    encrypt: bool = True
    trust_server_certificate: bool = True
    connection_timeout: int = 15

    def build_odbc_connection_string(self) -> str:
        """Build pyodbc connection string for SQL Server."""
        server_part = self.server.strip()
        if self.port and "," not in server_part and "\\" not in server_part:
            server_part = f"{server_part},{int(self.port)}"

        parts = [
            f"DRIVER={{{self.driver.strip()}}}",
            f"SERVER={server_part}",
            f"DATABASE={self.database.strip()}",
        ]
        if self.trusted_connection:
            parts.append("Trusted_Connection=yes")
        else:
            parts.append(f"UID={self.username}")
            parts.append(f"PWD={self.password}")

        parts.append(f"Encrypt={'yes' if self.encrypt else 'no'}")
        parts.append(
            f"TrustServerCertificate={'yes' if self.trust_server_certificate else 'no'}"
        )
        parts.append(f"Connection Timeout={int(self.connection_timeout)}")
        return ";".join(parts)


@dataclass
class DestinationSqlConfig(SqlConnectionConfig):
    """Destination SQL Server 2025 connection & vector table schema configuration."""

    sqlite_db_path: str = "data/dest_vectors_test.sqlite3"
    database: str = "SourceDB"
    same_as_source: bool = True
    schema_name: str = "dbo"
    table_prefix: str = ""  # Optional prefix, e.g. "Vec_"

    def validated_schema(self) -> str:
        return validate_sql_identifier(self.schema_name, "schema_name")

    def table_name(self, base: str) -> str:
        prefix = self.table_prefix.strip()
        full = f"{prefix}{base}" if prefix else base
        return validate_sql_identifier(full, f"table {base}")


@dataclass
class TableSelectionConfig:
    """Selected source SQL Server table and its selected columns for embedding."""

    schema_name: str = "dbo"
    table_name: str = ""
    key_columns: list[str] = field(default_factory=list)
    selected_columns: list[str] = field(default_factory=list)
    where_clause: str = ""
    enabled: bool = True

    @property
    def full_name(self) -> str:
        return f"{self.schema_name}.{self.table_name}" if self.schema_name else self.table_name


@dataclass
class EmbeddingConfig:
    """100% offline embedding model configuration (identical providers to RAG-2025)."""

    # Providers: "ollama_local", "vllm_embeddinggemma2", "sentence_transformers_local",
    # "openai_compat_local", "offline_test_hash"
    provider: str = "ollama_local"
    allow_lan_endpoints: bool = False

    # Local Ollama settings
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "bge-m3"
    ollama_timeout_sec: int = 120

    # Ubuntu Linux vLLM Server — embeddinggemma-2 settings
    vllm_base_url: str = "http://192.168.1.100:8000"
    vllm_model: str = "embeddinggemma-2"
    vllm_api_key: str = ""
    vllm_timeout_sec: int = 120
    vllm_use_task_prompts: bool = True
    vllm_query_prefix: str = "task: search result | query: "
    vllm_document_prefix: str = "title: none | text: "

    # Local Sentence-Transformers / HuggingFace folder settings
    st_model_dir: str = ""
    st_device: str = "auto"  # "auto", "cpu", "cuda"
    st_passage_prefix: str = ""
    st_query_prefix: str = ""

    # Local OpenAI-compatible offline server (llama.cpp server / LM Studio / vLLM)
    openai_compat_url: str = "http://127.0.0.1:8080"
    openai_compat_model: str = "bge-m3"
    openai_compat_api_key: str = "local-offline"

    # Vector settings
    vector_dim: int = 1024
    normalize_vectors: bool = True
    batch_size: int = 16

    def active_model_identifier(self) -> str:
        """Canonical model ID stored in SQL Server so model changes are detected cleanly."""
        if self.provider == "ollama_local":
            return f"ollama:{self.ollama_model.strip()}"
        if self.provider == "vllm_embeddinggemma2":
            return f"vllm:{self.vllm_model.strip() or 'embeddinggemma-2'}"
        if self.provider == "sentence_transformers_local":
            name = Path(self.st_model_dir).name if self.st_model_dir else "unset"
            return f"st_local:{name}"
        if self.provider == "openai_compat_local":
            return f"local_api:{self.openai_compat_model.strip()}"
        if self.provider == "offline_test_hash":
            return f"offline_test_hash:{self.vector_dim}"
        return f"{self.provider}:unknown"

    def validate(self) -> None:
        if not (1 <= int(self.vector_dim) <= SQLSERVER_2025_MAX_FLOAT32_DIM):
            raise ValueError(
                f"بُعد بردار ({self.vector_dim}) برای نوع VECTOR float32 در SQL Server 2025 "
                f"باید بین 1 تا {SQLSERVER_2025_MAX_FLOAT32_DIM} باشد."
            )
        if int(self.batch_size) < 1:
            raise ValueError("اندازه دسته (batch_size) باید حداقل 1 باشد.")


@dataclass
class ChunkingConfig:
    """Row text formatting, Persian normalization, chunking, and incremental sync settings."""

    normalize_persian: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 150
    include_column_labels: bool = True
    include_table_header: bool = True
    skip_empty_rows: bool = True
    fetch_batch_size: int = 500
    mark_deleted_rows: bool = False


@dataclass
class AppConfig:
    """Root application configuration."""

    source_sql: SqlConnectionConfig = field(default_factory=SqlConnectionConfig)
    dest_sql: DestinationSqlConfig = field(default_factory=DestinationSqlConfig)
    table_selections: list[TableSelectionConfig] = field(default_factory=list)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    checkpoint_db_path: str = "data/app_checkpoint.sqlite3"
    log_dir: str = "logs"

    def effective_dest_sql(self) -> DestinationSqlConfig:
        """Return destination SQL config, inheriting source connection if same_as_source=True."""
        if not self.dest_sql.same_as_source:
            return self.dest_sql
        return DestinationSqlConfig(
            use_sqlite_local_test=self.source_sql.use_sqlite_local_test,
            sqlite_db_path=(
                self.dest_sql.sqlite_db_path
                if self.dest_sql.sqlite_db_path
                else self.source_sql.sqlite_db_path
            ),
            driver=self.source_sql.driver,
            server=self.source_sql.server,
            port=self.source_sql.port,
            database=self.source_sql.database,
            trusted_connection=self.source_sql.trusted_connection,
            username=self.source_sql.username,
            password=self.source_sql.password,
            encrypt=self.source_sql.encrypt,
            trust_server_certificate=self.source_sql.trust_server_certificate,
            connection_timeout=self.source_sql.connection_timeout,
            same_as_source=True,
            schema_name=self.dest_sql.schema_name,
            table_prefix=self.dest_sql.table_prefix,
        )

    def active_table_selections(self) -> list[TableSelectionConfig]:
        """Return enabled table selections that have at least one selected column."""
        return [
            t
            for t in self.table_selections
            if t.enabled and t.table_name.strip() and len(t.selected_columns) > 0
        ]

    def to_dict(self, include_password: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_password:
            data["source_sql"]["password"] = ""
            data["dest_sql"]["password"] = ""
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        src_data = data.get("source_sql", {})
        dst_data = data.get("dest_sql", {})
        emb_data = data.get("embedding", {})
        chk_data = data.get("chunking", {})
        tbl_list = data.get("table_selections", [])

        src_cfg = SqlConnectionConfig(
            **{k: v for k, v in src_data.items() if k in SqlConnectionConfig.__dataclass_fields__}
        )
        dst_cfg = DestinationSqlConfig(
            **{k: v for k, v in dst_data.items() if k in DestinationSqlConfig.__dataclass_fields__}
        )
        emb_cfg = EmbeddingConfig(
            **{k: v for k, v in emb_data.items() if k in EmbeddingConfig.__dataclass_fields__}
        )
        chk_cfg = ChunkingConfig(
            **{k: v for k, v in chk_data.items() if k in ChunkingConfig.__dataclass_fields__}
        )
        selections = [
            TableSelectionConfig(
                **{k: v for k, v in item.items() if k in TableSelectionConfig.__dataclass_fields__}
            )
            for item in tbl_list
            if isinstance(item, dict)
        ]
        return cls(
            source_sql=src_cfg,
            dest_sql=dst_cfg,
            table_selections=selections,
            embedding=emb_cfg,
            chunking=chk_cfg,
            checkpoint_db_path=str(data.get("checkpoint_db_path", "data/app_checkpoint.sqlite3")),
            log_dir=str(data.get("log_dir", "logs")),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(include_password=True), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        target = Path(path)
        if not target.exists():
            return cls()
        with target.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls.from_dict(raw)
