"""Recognize the payer that a coordinator names."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from authpilot.schemas import LineOfBusiness, PARequest


class Payer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payer: str
    lob: LineOfBusiness
    name: str
    aliases: list[str]


class PayerDirectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payers: list[Payer] = Field(default_factory=list)
    not_covered: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "PayerDirectory":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def find(self, text: str) -> Payer | str:
        """The one payer that the text names, or why there is none."""
        for plan in self.not_covered:
            if _mentions(text, plan):
                return f"AuthPilot has no policies for {plan}."
        found = [p for p in self.payers if any(_mentions(text, a) for a in p.aliases)]
        if len(found) == 1:
            return found[0]
        known = ", ".join(payer.name for payer in self.payers)
        if found:
            return f"The text names more than one payer. Name one of: {known}."
        return f"Which payer is it? AuthPilot has policies for: {known}."

    def name_of(self, request: PARequest) -> str:
        for payer in self.payers:
            if (payer.payer, payer.lob) == (request.payer, request.lob):
                return payer.name
        return f"{request.payer} ({request.lob})"


def _mentions(text: str, name: str) -> bool:
    return bool(re.search(rf"\b{re.escape(name)}\b", text, re.I))
