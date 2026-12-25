"""The operations database: Postgres, or a SQLite file for a single computer.

It holds patient numbers and verdicts, but no names, no chart text and no messages.
"""

from pathlib import Path

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Connection,
    Date,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    text,
)
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool

metadata = MetaData()

users = Table(
    "users",
    metadata,
    Column("name", String, primary_key=True),
    Column("team", String, nullable=False),
    Column("key_sha256", String(64), nullable=False, unique=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("blocked_at", DateTime(timezone=True)),
)

# One row per request to the API, also for those that failed.
audit = Table(
    "audit",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("at", DateTime(timezone=True), nullable=False, index=True),
    Column("user", String, nullable=False),
    Column("team", String, nullable=False, index=True),
    Column("route", String, nullable=False),
    Column("outcome", String, nullable=False),
    Column("patient_id", String, index=True),
    Column("payer", String),
    Column("lob", String),
    Column("code", String),
    Column("date_of_service", Date),
    Column("requirement", String),
    Column("criteria", JSON, nullable=False),  # the text of each criterion and its verdict
    Column("model", String),
    Column("tokens", Integer, nullable=False),
    Column("from_cache", Boolean, nullable=False),
    Column("seconds", Float, nullable=False),
    Column("trace_id", String(32)),
)

# The policy versions behind an answer, in a table of their own so that they can be searched.
citations = Table(
    "audit_citations",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("audit_id", ForeignKey("audit.id"), nullable=False, index=True),
    Column("about", String, nullable=False),  # `requirement`, `criterion` or `search`
    Column("doc_id", String, nullable=False, index=True),
    Column("version", String, nullable=False),
    Column("locator", String, nullable=False),
)

index_runs = Table(
    "index_runs",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("seconds", Float, nullable=False),
    Column("documents", Integer, nullable=False),
    Column("chunks", Integer, nullable=False),
    Column("embedded", Integer, nullable=False),
    Column("reused", Integer, nullable=False),
    Column("deleted", Integer, nullable=False),
    Column("error", String),
)

APPEND_ONLY = (audit, citations)
_SETUP_LOCK = 72148  # any number, as long as nothing else in the database uses it


def open_database(url: str) -> Engine:
    """Connect, and create what is missing."""
    parsed = make_url(url)
    options = {}
    if parsed.get_backend_name() == "sqlite":
        options["connect_args"] = {"check_same_thread": False}
        if parsed.database:
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        else:  # in memory, where every connection would see a database of its own
            options["poolclass"] = StaticPool
    else:
        options |= {"pool_pre_ping": True, "connect_args": {"connect_timeout": 5}}
    engine = create_engine(url, **options)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":  # two servers may start at the same time
            connection.execute(text(f"SELECT pg_advisory_xact_lock({_SETUP_LOCK})"))
        metadata.create_all(connection)
        _forbid_changes(connection)
    return engine


def _forbid_changes(connection: Connection) -> None:
    """Make the database refuse to change or delete audit rows. Its owner can still undo this."""
    message = "The audit log is append-only"
    if connection.dialect.name == "sqlite":
        for table in APPEND_ONLY:
            for action in ("UPDATE", "DELETE"):
                connection.execute(
                    text(
                        f"CREATE TRIGGER IF NOT EXISTS {table.name}_no_{action.lower()} "
                        f"BEFORE {action} ON {table.name} "
                        f"BEGIN SELECT RAISE(ABORT, '{message}'); END"
                    )
                )
        return
    connection.execute(
        text(
            "CREATE OR REPLACE FUNCTION refuse_audit_change() RETURNS trigger LANGUAGE plpgsql "
            f"AS $$ BEGIN RAISE EXCEPTION '{message}'; END $$"
        )
    )
    for table in APPEND_ONLY:
        connection.execute(
            text(
                f"CREATE OR REPLACE TRIGGER {table.name}_append_only "
                f"BEFORE UPDATE OR DELETE OR TRUNCATE ON {table.name} "
                "FOR EACH STATEMENT EXECUTE FUNCTION refuse_audit_change()"
            )
        )
