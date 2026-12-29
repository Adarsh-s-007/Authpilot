"""Recognize the payer that a coordinator names."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from authpilot.schemas import LineOfBusiness, PARequest


class Payer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payer: str
    lob: LineOfBusiness = LineOfBusiness.PRIVATE
    name: str
    aliases: list[str]


class PayerDirectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payers: list[Payer] = Field(default_factory=list)
    cashless: list[Payer] = Field(default_factory=list, description="Only the form, no policies")
    not_covered: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "PayerDirectory":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    @field_validator("cashless")
    @classmethod
    def _are_private(cls, insurers: list[Payer]) -> list[Payer]:
        if any(insurer.lob is not LineOfBusiness.PRIVATE for insurer in insurers):
            raise ValueError("An insurer with policies belongs under `payers`")
        return insurers

    def find(self, text: str) -> Payer | str:
        """The one payer that the text names, or why there is none."""
        for plan in self.not_covered:
            if _mentions(text, plan):
                return f"AuthPilot has no policies for {plan}."
        found = self._named_in(text)
        if len(found) == 1:
            return found[0]
        known = ", ".join(payer.name for payer in self.payers)
        if found:
            return f"The text names more than one payer. Name one of: {known}."
        return (
            f"Which payer is it? AuthPilot has policies for: {known}. For the cashless form of a "
            "private insurer in India, name it, such as Star Health."
        )

    def _named_in(self, text: str) -> list[Payer]:
        matches = [
            (match.span(), payer)
            for payer in [*self.payers, *self.cashless]
            for alias in payer.aliases
            for match in re.finditer(rf"\b{re.escape(alias)}\b", text, re.I)
        ]
        # "Manipal Cigna" is not Cigna. A name inside a longer one does not count.
        found = [
            payer
            for (start, end), payer in matches
            if not any(a <= start and end <= b and b - a > end - start for (a, b), _ in matches)
        ]
        return list({payer.payer: payer for payer in found}.values())

    def name_of(self, request: PARequest) -> str:
        for payer in [*self.payers, *self.cashless]:
            if (payer.payer, payer.lob) == (request.payer, request.lob):
                return payer.name
        return f"{request.payer} ({request.lob})"


def _mentions(text: str, name: str) -> bool:
    return bool(re.search(rf"\b{re.escape(name)}\b", text, re.I))
