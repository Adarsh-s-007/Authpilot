"""The audit log and the access keys, on SQLite and, if a server is given, on Postgres.

AUTHPILOT_TEST_DATABASE_URL=postgresql+psycopg://user:password@host/database pytest
"""

import os
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import delete, insert, text, update
from sqlalchemy.exc import SQLAlchemyError

from authpilot.ops.access import AccessKeys, Budgets, Caller, DuplicateUserError
from authpilot.ops.audit import AuditError, AuditLog, Cited, Entry, IndexRun
from authpilot.ops.database import audit, metadata, open_database, users

POSTGRES = os.environ.get("AUTHPILOT_TEST_DATABASE_URL")


@pytest.fixture(params=["sqlite", "postgres"])
def engine(request, tmp_path):
    if request.param == "sqlite":
        yield open_database(f"sqlite:///{(tmp_path / 'new folder' / 'audit.db').as_posix()}")
        return
    if not POSTGRES:
        pytest.skip("AUTHPILOT_TEST_DATABASE_URL is not set")
    engine = open_database(POSTGRES)
    yield engine
    with engine.begin() as connection:  # dropping a table is the one change that is allowed
        metadata.drop_all(connection)
        connection.execute(text("DROP FUNCTION refuse_audit_change"))
    engine.dispose()


def entry(**changes):
    values = {
        "user": "dana",
        "team": "radiology",
        "route": "check",
        "patient_id": "1042",
        "code": "72148",
        "date_of_service": date(2026, 12, 22),
        "requirement": "required",
        "criteria": [{"criterion": "Six weeks of therapy", "verdict": "met"}],
        "cited": [
            Cited("requirement", "uhc/pa-requirements", "2026-12-01", "p. 22"),
            Cited("criterion", "uhc/spine-imaging", "V7.0.2026", "p. 2382"),
            Cited("criterion", "uhc/spine-imaging", "V7.0.2026", "p. 2382"),
        ],
        "tokens": 6000,
    }
    return Entry(**values | changes)


def test_an_entry_comes_back_with_its_policy_versions(engine):
    log = AuditLog(engine)
    log.record(entry())
    [row] = log.find()
    assert (row["user"], row["patient_id"], row["requirement"]) == ("dana", "1042", "required")
    assert row["criteria"] == [{"criterion": "Six weeks of therapy", "verdict": "met"}]
    assert row["date_of_service"] == date(2026, 12, 22)
    assert len(row["cited"]) == 2
    assert abs(datetime.now(UTC) - row["at"]) < timedelta(minutes=1)


def test_the_log_can_be_searched(engine):
    log = AuditLog(engine)
    log.record(entry())
    old = [Cited("criterion", "uhc/spine-imaging", "V6.0.2026", "p. 2380")]
    log.record(entry(user="sam", patient_id="1043", cited=old))

    def users_of(**query):
        return [row["user"] for row in log.find(**query)]

    assert users_of() == ["sam", "dana"]
    assert users_of(limit=1) == ["sam"]
    assert users_of(patient_id="1042") == ["dana"]
    assert users_of(doc_id="uhc/spine-imaging") == ["sam", "dana"]
    assert users_of(doc_id="uhc/spine-imaging", version="V6.0.2026") == ["sam"]
    assert users_of(user="dana", version="V6.0.2026") == []
    assert users_of(since=datetime.now(UTC).date() + timedelta(days=1)) == []


def test_the_database_refuses_to_change_or_delete_entries(engine):
    log = AuditLog(engine)
    log.record(entry())
    for change in (update(audit).values(requirement="not_required"), delete(audit)):
        with pytest.raises(SQLAlchemyError, match="append-only"), engine.begin() as connection:
            connection.execute(change)
    [row] = log.find()
    assert row["requirement"] == "required"


def test_opening_the_database_again_keeps_the_log(engine):
    AuditLog(engine).record(entry())
    again = open_database(engine.url.render_as_string(hide_password=False))
    assert len(list(AuditLog(again).find())) == 1
    again.dispose()


def test_a_broken_database_is_an_audit_error(engine):
    log = AuditLog(engine)
    with pytest.raises(AuditError):
        log.record(entry(user=None))


def test_a_teams_tokens_count_from_midnight(engine):
    log = AuditLog(engine)
    log.record(entry())
    log.record(entry(tokens=500))
    log.record(entry(team="cardiology"))
    yesterday = {"at": datetime.now(UTC) - timedelta(days=1), "tokens": 9000}
    rest = {"user": "dana", "team": "radiology", "route": "check", "outcome": "answered"}
    rest |= {"criteria": [], "from_cache": False, "seconds": 1.0}
    with engine.begin() as connection:
        connection.execute(insert(audit).values(**yesterday, **rest))
    assert log.tokens_today("radiology") == 6500
    assert log.tokens_today("nobody") == 0


def test_the_last_index_run_is_kept(engine):
    log = AuditLog(engine)
    assert log.last_index_run() is None
    log.record_index_run(IndexRun(at=datetime(2026, 12, 1, tzinfo=UTC), seconds=3.5, chunks=497))
    failed = IndexRun(at=datetime(2026, 12, 2, tzinfo=UTC), seconds=0.1, error="ValueError: no")
    log.record_index_run(failed)
    assert log.last_index_run() == failed


def test_a_key_finds_its_user_until_it_is_blocked(engine):
    keys = AccessKeys(engine)
    key = keys.add("dana", "radiology")
    assert keys.find(key) == Caller("dana", "radiology")
    assert keys.find("ap-something-else") is None
    with engine.connect() as connection:
        assert key not in str(connection.execute(users.select()).all())
    with pytest.raises(DuplicateUserError):
        keys.add("dana", "cardiology")
    assert keys.block("dana")
    assert not keys.block("dana")
    assert keys.find(key) is None


def test_a_team_without_its_own_budget_has_the_default(tmp_path):
    path = tmp_path / "budgets.yaml"
    path.write_text("default: 100\nteams:\n  radiology: 5\n  research: null\n", encoding="utf-8")
    budgets = Budgets.load(path)
    assert [budgets.of(t) for t in ("radiology", "research", "other")] == [5, None, 100]
