"""Who may ask, and how many model tokens each team may use in a day."""

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, insert, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from authpilot.ops.audit import AuditError
from authpilot.ops.database import users


@dataclass(frozen=True)
class Caller:
    user: str
    team: str


NOBODY = Caller("anonymous", "none")


class DuplicateUserError(ValueError):
    pass


@dataclass
class AccessKeys:
    """Only a hash of each key is stored. The keys are long and random, so it needs no salt."""

    engine: Engine

    def add(self, user: str, team: str) -> str:
        """Returns the key. It cannot be shown again."""
        key = f"ap-{secrets.token_urlsafe(32)}"
        row = {"name": user, "team": team, "key_sha256": _digest(key)}
        try:
            with self.engine.begin() as connection:
                connection.execute(insert(users).values(created_at=datetime.now(UTC), **row))
        except IntegrityError as error:
            raise DuplicateUserError(f"There already is a user called {user!r}.") from error
        return key

    def block(self, user: str) -> bool:
        """The user stays in the table, because the audit log names them."""
        query = update(users).where(users.c.name == user, users.c.blocked_at.is_(None))
        with self.engine.begin() as connection:
            return connection.execute(query.values(blocked_at=datetime.now(UTC))).rowcount == 1

    def find(self, key: str) -> Caller | None:
        query = select(users.c.name, users.c.team).where(
            users.c.key_sha256 == _digest(key), users.c.blocked_at.is_(None)
        )
        try:
            with self.engine.connect() as connection:
                row = connection.execute(query).first()
        except SQLAlchemyError as error:
            raise AuditError("The access keys cannot be read, so no answer is given.") from error
        return Caller(row.name, row.team) if row else None


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Budgets(BaseModel):
    """Model tokens per team and day. None means no limit."""

    model_config = ConfigDict(extra="forbid")

    default: int | None = None
    teams: dict[str, int | None] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Budgets":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})

    def of(self, team: str) -> int | None:
        return self.teams.get(team, self.default)
