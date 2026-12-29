"""The parsed form of a policy: sections under a heading trail, made of citable blocks."""

from typing import Literal

from pydantic import BaseModel, Field

BlockKind = Literal["text", "list_item", "table", "note", "codes", "diagnoses"]


class Block(BaseModel):
    """The smallest unit of a policy: a paragraph, a list item, a table or a run of codes."""

    text: str
    page: int | None = None
    kind: BlockKind = "text"
    # Nesting depth of a list item.
    level: int = 0
    # Distance from the top of the page, in points. Only used while parsing.
    top: float = Field(default=0.0, exclude=True)


class Section(BaseModel):
    path: list[str]
    blocks: list[Block]
    # Text that every chunk of the section repeats, such as the rule that covers a run of codes.
    context: list[Block] = Field(default_factory=list)
    # A table of the codes a policy covers. It says which policy applies and holds no criteria.
    code_table: bool = False
    # Codes and dates without words. The word search leaves it out.
    lookup_only: bool = False
    # Ties together the sections of one table row.
    group: str | None = None
    # Some payers print the codes in one document and the rule for the whole specialty in another.
    specialty: str | None = None
