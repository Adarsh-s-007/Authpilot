"""The audit log: who asked, which policy versions the answer cites, and what it said."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time

from sqlalchemy import Engine, func, insert, select
from sqlalchemy.exc import SQLAlchemyError

from authpilot.ops.database import audit, citations, index_runs
from authpilot.schemas import CheckResult, PARequest, PolicyCitation, Retrieval


class AuditError(RuntimeError):
    """The log cannot be written or read. An answer that is not logged must not be given."""


@dataclass(frozen=True)
class Cited:
    about: str  # `requirement`, `criterion` or `search`
    doc_id: str
    version: str
    locator: str


@dataclass
class Entry:
    user: str
    team: str
    route: str
    outcome: str = "answered"
    patient_id: str | None = None
    payer: str | None = None
    lob: str | None = None
    code: str | None = None
    date_of_service: date | None = None
    requirement: str | None = None
    criteria: list[dict[str, str]] = field(default_factory=list)
    cited: list[Cited] = field(default_factory=list)
    model: str | None = None
    tokens: int = 0  # without the calls that the gateway answered from its cache
    from_cache: bool = False
    seconds: float = 0.0
    trace_id: str | None = None

    def about(self, request: PARequest) -> None:
        self.patient_id = request.patient_id
        self.payer = request.payer
        self.lob = request.lob.value
        self.code = request.code
        self.date_of_service = request.date_of_service

    def answer(self, check: CheckResult) -> None:
        self.about(check.request)
        self.requirement = check.requirement.status.value
        self.criteria = [
            {"criterion": item.criterion, "verdict": item.verdict.value} for item in check.criteria
        ]
        self.cited = [
            *_cited("requirement", check.requirement.citations),
            *(c for item in check.criteria for c in _cited("criterion", item.citations)),
        ]
        self.model = check.model
        self.from_cache = check.from_cache
        self.tokens = sum(
            call.input_tokens + call.output_tokens for call in check.calls if not call.cached
        )

    def searched(self, request: PARequest, found: Retrieval) -> None:
        self.about(request)
        self.cited = _cited("search", [PolicyCitation.of(item.chunk) for item in found.results])


def _cited(about: str, sources: list[PolicyCitation]) -> list[Cited]:
    return [Cited(about, source.doc_id, source.version, source.locator) for source in sources]


@dataclass(frozen=True)
class IndexRun:
    at: datetime
    seconds: float
    documents: int = 0
    chunks: int = 0
    embedded: int = 0
    reused: int = 0
    deleted: int = 0
    error: str | None = None


@dataclass
class AuditLog:
    engine: Engine

    def record(self, entry: Entry) -> int:
        row = {name: value for name, value in vars(entry).items() if name != "cited"}
        try:
            with self.engine.begin() as connection:
                added = connection.execute(insert(audit).values(at=datetime.now(UTC), **row))
                [audit_id] = added.inserted_primary_key
                if entry.cited:
                    # Several criteria can cite one page.
                    unique = dict.fromkeys(entry.cited)
                    connection.execute(
                        insert(citations), [{"audit_id": audit_id, **vars(c)} for c in unique]
                    )
        except SQLAlchemyError as error:
            raise AuditError("The audit log cannot be written, so no answer is given.") from error
        return audit_id

    def find(
        self,
        *,
        patient_id: str | None = None,
        user: str | None = None,
        doc_id: str | None = None,
        version: str | None = None,
        since: date | None = None,
        limit: int = 50,
    ) -> Iterator[dict]:
        """The latest entries first, each with the policy versions it cites."""
        query = select(audit).order_by(audit.c.id.desc()).limit(limit)
        if patient_id:
            query = query.where(audit.c.patient_id == patient_id)
        if user:
            query = query.where(audit.c.user == user)
        if since:
            query = query.where(audit.c.at >= _start_of(since))
        if doc_id or version:
            matches = select(citations.c.audit_id)
            if doc_id:
                matches = matches.where(citations.c.doc_id == doc_id)
            if version:
                matches = matches.where(citations.c.version == version)
            query = query.where(audit.c.id.in_(matches))
        with self.engine.connect() as connection:
            for row in connection.execute(query).mappings().all():
                sources = connection.execute(
                    select(citations).where(citations.c.audit_id == row["id"])
                ).mappings()
                cited = [
                    Cited(s["about"], s["doc_id"], s["version"], s["locator"]) for s in sources
                ]
                yield {**row, "at": _utc(row["at"]), "cited": cited}

    def tokens_today(self, team: str) -> int:
        """Model tokens that a team has used since midnight UTC."""
        query = select(func.coalesce(func.sum(audit.c.tokens), 0)).where(
            audit.c.team == team, audit.c.at >= _start_of(datetime.now(UTC).date())
        )
        try:
            with self.engine.connect() as connection:
                return connection.execute(query).scalar_one()
        except SQLAlchemyError as error:
            raise AuditError("The audit log cannot be read, so no answer is given.") from error

    def record_index_run(self, run: IndexRun) -> None:
        with self.engine.begin() as connection:
            connection.execute(insert(index_runs).values(**vars(run)))

    def last_index_run(self) -> IndexRun | None:
        query = select(index_runs).order_by(index_runs.c.id.desc()).limit(1)
        with self.engine.connect() as connection:
            row = connection.execute(query).mappings().first()
        if row is None:
            return None
        values = {name: value for name, value in row.items() if name != "id"}
        return IndexRun(**values | {"at": _utc(row["at"])})


def _start_of(day: date) -> datetime:
    return datetime.combine(day, time.min, UTC)


def _utc(at: datetime) -> datetime:
    """SQLite forgets the time zone. Everything is stored in UTC."""
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
