"""Query rewriting from a reviewed glossary: abbreviations, everyday names, and codes."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Glossary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abbreviations: dict[str, str] = Field(default_factory=dict)
    synonyms: dict[str, str] = Field(default_factory=dict)
    procedures: dict[str, list[str]] = Field(default_factory=dict)
    packages: dict[str, list[str]] = Field(default_factory=dict)  # PM-JAY's codes

    @classmethod
    def load(cls, path: Path) -> "Glossary":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def expand(self, text: str) -> str:
        """The text followed by the policy wording for each term it contains."""
        terms = {**self.abbreviations, **self.synonyms}
        added = [
            wording
            for term, wording in terms.items()
            if re.search(rf"\b{re.escape(term)}s?\b", text, 0 if term.isupper() else re.I)
            and wording.lower() not in text.lower()
        ]
        return ", ".join([text, *dict.fromkeys(added)])

    def code_for(self, procedure: str, in_india: bool = False) -> str | None:
        """The code of an exactly matching procedure name, if there is one."""
        wanted = _plain(procedure)
        codes = {
            code
            for code, names in (self.packages if in_india else self.procedures).items()
            if any(_plain(name) == wanted for name in names)
        }
        return codes.pop() if len(codes) == 1 else None


def _plain(name: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", name.lower()))
