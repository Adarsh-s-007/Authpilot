"""Look up procedure codes.

HCPCS Level II names come from the public CMS file. The AMA owns CPT descriptions, so for a CPT code
the name is the everyday one from our glossary, or nothing.
"""

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from authpilot.ingest.fetch import USER_AGENT
from authpilot.retrieval.rewrite import Glossary

PMJAY = "pmjay"


class UnknownProcedureError(ValueError):
    def __init__(self, procedure: str, payer: str = ""):
        wanted = "PM-JAY package code, such as SB039A" if payer == PMJAY else "CPT or HCPCS code"
        super().__init__(f"No code is known for {procedure!r}. Give the {wanted}.")


class CodeSystem(StrEnum):
    CPT = "CPT"
    HCPCS = "HCPCS"
    PMJAY = "PM-JAY"

    @property
    def uri(self) -> str:
        return {
            "CPT": "http://www.ama-assn.org/go/cpt",
            "HCPCS": "http://www.cms.gov/Medicare/Coding/HCPCSReleaseCodeSets",
            # No official address is known for the package codes.
            "PM-JAY": "https://authpilot.example/pm-jay-packages",
        }[self.value]


class CodeInfo(BaseModel):
    code: str
    system: CodeSystem
    name: str | None = Field(default=None, description="Missing if no public name is known")
    source: str | None = None


@dataclass
class CodeBook:
    glossary: Glossary
    hcpcs: dict[str, str] = field(default_factory=dict)

    def describe(self, code: str) -> CodeInfo | None:
        """None if the text is not shaped like a code. A code without a name is still returned."""
        code = code.strip().upper()
        if re.fullmatch(r"\d{4}[0-9A-Z]", code):
            system = CodeSystem.CPT
        elif re.fullmatch(r"[A-V]\d{4}", code):
            system = CodeSystem.HCPCS
        elif re.fullmatch(r"[A-Z]{2}\d{3}[A-Z]", code):
            system = CodeSystem.PMJAY
        else:
            return None
        if name := self.hcpcs.get(code):
            return CodeInfo(code=code, system=system, name=name, source="CMS HCPCS Level II file")
        names = self.glossary.procedures.get(code) or self.glossary.packages.get(code)
        if names:
            return CodeInfo(code=code, system=system, name=names[0], source="AuthPilot glossary")
        return CodeInfo(code=code, system=system)

    def find(self, procedure: str, payer: str | None = None) -> CodeInfo | None:
        """The code of a procedure, if the name matches a glossary entry exactly."""
        code = self.glossary.code_for(procedure, in_india=payer == PMJAY)
        return self.describe(code) if code else None


def load_hcpcs(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fetch_hcpcs(url: str, path: Path, client: httpx.Client | None = None) -> int:
    """Download the CMS file, keep code and name, and return the number of codes."""
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True
    )
    response = client.get(url)
    response.raise_for_status()
    codes = _read_archive(response.content)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(codes, indent=0) + "\n", encoding="utf-8")
    return len(codes)


def _read_archive(body: bytes) -> dict[str, str]:
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        name = next(n for n in archive.namelist() if re.search(r"_ANWEB_\w*\.txt$", n))
        lines = archive.read(name).decode("latin-1").splitlines()
    # Fixed-width records: code 1-5, record type 11, description 12-91. Type 3 starts a procedure
    # and type 4 continues its description. Types 7 and 8 are modifiers.
    parts: dict[str, list[str]] = {}
    for line in lines:
        if line[10:11] in ("3", "4"):
            parts.setdefault(line[:5], []).append(line[11:91].strip())
    return {code: " ".join(text) for code, text in parts.items()}
