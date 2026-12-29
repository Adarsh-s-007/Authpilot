"""Made-up chart notes in which it is known where every name stands."""

import json
import random
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HERE = Path(__file__).parent


@dataclass(frozen=True)
class Note:
    text: str
    names: tuple[tuple[int, int], ...]  # start and end of each name in the text
    world: bool = False  # the names are rare in the US


@cache
def _read(file: str) -> dict:
    return json.loads((HERE / file).read_text(encoding="utf-8"))


def sentences(split: str) -> list[tuple[str, str]]:
    """Each sentence, and which form of a name it wants ("none" for no name)."""
    return [(item["text"], item["name"]) for item in _read(f"sentences/{split}.json")["sentences"]]


@cache
def _everyday_words() -> frozenset[str]:
    """Words that the training sentences use in lower case.

    Ready, Her and Fails are on the lists of names too, but teaching them as names does harm.
    """
    text = " ".join(text for text, _ in sentences("train"))
    return frozenset(re.findall(r"(?<![\w'’-])[a-z]+(?![\w'’-])", text))


class Writer:
    """Puts names of one split into its sentences."""

    def __init__(self, split: str, seed: int = 0):
        self._names = _read("names.json")[split]
        if split == "train":
            everyday = _everyday_words()
            self._names = {
                key: [name for name in some if name.lower() not in everyday]
                for key, some in self._names.items()
            }
        self._random = random.Random(f"{split} {seed}")

    def _one(self, kind: str, world: bool) -> str:
        return self._random.choice(self._names[f"{kind}_{'world' if world else 'us'}"])

    def name(self, form: str, world: bool, varied: bool = True) -> str:
        """`varied` adds initials, double names, "Last, First" and names in capital letters."""
        first, last = self._one("first", world), self._one("last", world)
        roll = self._random.random() if varied else 1.0
        if form != "first name" and roll < 0.06:
            last = f"{last}-{self._one('last', world)}"
        if form == "full name":
            initial = self._random.choice("ABCDEFGHJKLMNPRSTW")
            if 0.06 <= roll < 0.13:
                name = f"{first} {initial}. {last}"
            elif 0.13 <= roll < 0.19:
                name = f"{first[0]}. {last}"
            elif 0.19 <= roll < 0.27:
                name = f"{last}, {first}"
            else:
                name = f"{first} {last}"
        else:
            name = first if form == "first name" else last
        return name.upper() if 0.95 < roll < 1.0 else name

    def fill(self, sentence: str, form: str, world: bool, varied: bool = True) -> Note:
        if form == "none":
            return Note(sentence, ())
        before, after = sentence.split("[NAME]")
        name = self.name(form, world, varied)
        return Note(before + name + after, ((len(before), len(before) + len(name)),), world)

    def look_alike(self) -> Note:
        """Drugs, tests and hospitals, some of them with a real name that is nobody's here."""
        terms = _read("terms.json")
        text = self._random.choice(terms["frames"])
        for key in ("drug", "thing", "named_after"):
            while f"{{{key}}}" in text:
                text = text.replace(f"{{{key}}}", self._random.choice(terms[key]), 1)
        if self._random.random() < 0.4:  # Tinel sign, and also Tinel's sign
            text = re.sub(
                r"([a-z]) (sign|test|disease|syndrome|maneuver|scale)\b", r"\1's \2", text
            )
        for kind in ("first", "last"):
            text = text.replace(f"{{{kind}}}", self._one(kind, self._random.random() < 0.3))
        return Note(text, ())

    def _restyle(self, note: Note) -> Note:
        """Now and then in capital letters, or with a capital letter in every word.

        The first model took NAPROXEN and VITAMIN for names, because capitals were rare in training.
        """
        roll = self._random.random()
        shout = 0.08 if note.names else 0.2
        if roll < shout:
            text = note.text.upper()
        elif roll < shout + 0.12 and not note.names:
            text = note.text.title()
        else:
            return note
        # A few letters become two in upper case, and then the places of the names would be wrong.
        return Note(text, note.names, note.world) if len(text) == len(note.text) else note

    def epoch(self) -> list[Note]:
        """Every sentence once, with fresh names. Some notes have two or three sentences."""
        notes = [
            self.fill(text, form, world=self._random.random() < 0.6)
            for text, form in sentences("train")
        ]
        notes += [self.look_alike() for _ in range(len(notes) // 5)]
        notes = [self._restyle(note) for note in notes]
        self._random.shuffle(notes)
        joined = []
        while notes:
            count = self._random.choices((1, 2, 3), (6, 3, 1))[0]
            joined.append(join(notes[:count]))
            del notes[:count]
        return joined


def join(notes: list[Note]) -> Note:
    text, names = "", []
    for note in notes:
        start = len(text) + bool(text)
        text += (" " if text else "") + note.text
        names += [(start + a, start + b) for a, b in note.names]
    return Note(text, tuple(names), any(note.world for note in notes))


def fixed(split: str) -> list[Note]:
    """The notes to measure with: always the same, each sentence with a US and with a world name."""
    writer = Writer(split)
    return [
        writer.fill(text, form, world)
        for text, form in sentences(split)
        for world in ((False,) if form == "none" else (False, True))
    ]
