"""Compare name finders on notes that none of them has seen.

    python training/evaluate.py

The test notes use other names, other topics and another writer than the training notes. Nothing was
chosen by these results: the model and its settings were picked on the validation notes.
"""

import json
import time
from functools import cache
from pathlib import Path

import spacy

from authpilot.guardrails.name_finder import NameFinder
from authpilot.guardrails.redaction import LANGUAGE_MODEL, Redactor
from data import Note, fixed
from measure import score

RESULTS = Path(__file__).with_name("results")


@cache
def _language_model():
    return spacy.load(LANGUAGE_MODEL)


def spacy_alone(text: str) -> list[tuple[int, int]]:
    return [
        (entity.start_char, entity.end_char)
        for entity in _language_model()(text).ents
        if entity.label_ == "PERSON"
    ]


def _names(redactor: Redactor):
    def find(text: str) -> list[tuple[int, int]]:
        return [(start, end) for start, end, kind in redactor.spans(text) if kind == "NAME"]

    return find


SYSTEMS = {
    "spaCy, not trained further": spacy_alone,
    "Rules and name lists": _names(Redactor(name_finder=lambda text: [])),
    "Trained model": NameFinder(),
    "Rules and trained model": _names(Redactor()),
}


def main() -> None:
    notes = fixed("test")
    groups: dict[str, list[Note]] = {
        "all": notes,
        "US names": [note for note in notes if not note.world],
        "world names": [note for note in notes if note.world or not note.names],
    }
    result = {}
    for system, find in SYSTEMS.items():
        find(notes[0].text)  # loads the model
        started = time.perf_counter()
        found = {note: find(note.text) for note in notes}
        milliseconds = 1000 * (time.perf_counter() - started) / len(notes)
        result[system] = {"milliseconds": round(milliseconds, 2)} | {
            group: score(some, [found[note] for note in some]) for group, some in groups.items()
        }
        everything, world = result[system]["all"], result[system]["world names"]
        print(
            f"{system}: hidden {everything['recall']:.1%}, world names {world['recall']:.1%}, "
            f"precision {everything['precision']:.1%}, touched by mistake "
            f"{everything['touched_by_mistake']} of {everything['notes_without_a_name']}, "
            f"{milliseconds:.1f} ms"
        )
    (RESULTS / "test.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
