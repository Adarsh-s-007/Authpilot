"""Runtime settings, read from AUTHPILOT_* environment variables or .env."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Chunking(StrEnum):
    SECTIONS = "sections"
    WINDOWS = "windows"  # the Phase 1 baseline


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTHPILOT_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    data_dir: Path = Path("data")
    manifest_path: Path = Path("configs/corpus.yaml")
    lock_path: Path = Path("configs/corpus.lock.json")
    glossary_path: Path = Path("configs/glossary.yaml")
    payers_path: Path = Path("configs/payers.yaml")
    cashless_path: Path = Path("configs/cashless-form.yaml")
    routing_path: Path = Path("configs/routing.yaml")
    costs_path: Path = Path("configs/costs.yaml")
    gate_path: Path = Path("configs/gate.yaml")
    budgets_path: Path = Path("configs/budgets.yaml")
    # Public domain names of HCPCS Level II codes. CMS publishes a new file every quarter.
    hcpcs_url: str = "https://www.cms.gov/files/zip/october-2026-alpha-numeric-hcpcs-file.zip"

    qdrant_url: str | None = None
    collection: str = "policy_chunks"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "jinaai/jina-reranker-v1-turbo-en"
    # All cores if not set. A processor with fast and slow cores is quicker with the fast ones only.
    reranker_threads: int | None = None
    top_k: int = 6

    fhir_base_url: str | None = None
    # Keeps answers to questions without a patient for a day. Without it every question is new.
    redis_url: str | None = None

    # The audit log and the access keys. Without it they are kept in a file in the data folder.
    database_url: str | None = None
    # Refuse callers without an access key. Without it they are logged as `anonymous`.
    require_key: bool = False

    # Where to send traces, such as http://127.0.0.1:6006/v1/traces. Without it there are none.
    otlp_endpoint: str | None = None
    # Adds prompts and model answers to the traces. They hold facts from patient charts.
    trace_content: bool = False

    llm_base_url: str | None = None
    llm_model: str | None = None
    # Does the tasks that configs/routing.yaml gives to `large`. Without it one model does them all.
    llm_large_model: str | None = None
    llm_api_key: str | None = None
    # The names under which `authpilot bench` finds each model on the model server.
    bench_small_model: str = "qwen3.5-4b"
    bench_large_model: str = "qwen3.5-9b"
    llm_temperature: float | None = None
    llm_max_tokens: int = 4096
    llm_timeout_s: float = 120.0

    @property
    def audit_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'authpilot.db').as_posix()}"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def model_cache_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def hcpcs_path(self) -> Path:
        return self.data_dir / "codes" / "hcpcs.json"

    @property
    def drafts_dir(self) -> Path:
        return self.data_dir / "drafts"

    @property
    def patients_dir(self) -> Path:
        return self.data_dir / "patients"


@lru_cache
def get_settings() -> Settings:
    return Settings()
