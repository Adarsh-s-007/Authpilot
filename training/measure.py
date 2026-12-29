"""How many names are hidden, and how much else is hidden by mistake."""

from collections.abc import Sequence

from data import Note

Spans = Sequence[tuple[int, int]]


def score(notes: Sequence[Note], predicted: Sequence[Spans]) -> dict[str, float]:
    """`recall` counts a name only if every letter of it is hidden: half a name still tells who."""
    names = hidden = marked = right = clean = touched = 0
    for note, spans in zip(notes, predicted, strict=True):
        covered = {i for start, end in spans for i in range(start, end)}
        for start, end in note.names:
            names += 1
            hidden += all(i in covered or not note.text[i].isalnum() for i in range(start, end))
        marked += len(spans)
        right += sum(any(a < end and b > start for a, b in note.names) for start, end in spans)
        if not note.names:
            clean += 1
            touched += bool(spans)
    recall, precision = hidden / max(names, 1), right / max(marked, 1)
    return {
        "names": names,
        "hidden": hidden,
        "recall": recall,
        "precision": precision,
        "f1": 2 * recall * precision / max(recall + precision, 1e-9),
        "notes_without_a_name": clean,
        "touched_by_mistake": touched,
    }
