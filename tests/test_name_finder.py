"""The trained name finder, and the made-up notes that it learned from."""

import json
import sys
from pathlib import Path

import pytest

from authpilot.guardrails.name_finder import FOLDER, NameFinder, spans_of

TRAINING = Path(__file__).parents[1] / "training"
sys.path.insert(0, str(TRAINING))

from measure import score  # noqa: E402

from data import Writer, fixed, sentences  # noqa: E402

find = NameFinder()


def test_word_pieces_become_whole_names():
    text = "Ngozi Okonkwo-Eze's son J. Osei called"
    pieces = [(0, 2), (2, 5), (6, 10), (10, 17), (17, 19), (20, 23), (24, 25), (25, 26), (27, 31)]
    likely = [0.9, 0.1, 0.8, 0.2, 0.1, 0.1, 0.7, 0.1, 0.9]
    assert [text[a:b] for a, b in spans_of(text, pieces, likely)] == [
        "Ngozi Okonkwo-Eze",
        "J. Osei",
    ]
    assert spans_of(text, pieces, likely, threshold=0.95) == []


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Nkosi mentioned that the patient sleeps better.", "Nkosi"),
        ("The plan was explained to Lakshmi Iyer by phone.", "Lakshmi Iyer"),
        ("Yilmaz signed the consent form.", "Yilmaz"),
    ],
)
def test_names_that_are_rare_in_the_us_are_found(text, name):
    assert [text[a:b] for a, b in find(text)] == [name]


@pytest.mark.parametrize(
    "text",
    [
        "Failed Levetiracetam and Lamotrigine. J44.9, N39.41.",
        "Able to use auditory cues and willing to complete rehabilitation",
        "Completed Supervised PT. Patient Failed Gabapentin.",
        "",
        "7/10 - 2026",
    ],
)
def test_evidence_is_not_taken_for_a_name(text):
    assert find(text) == []


def test_a_name_late_in_a_long_note_is_found_at_its_place():
    text = "The pain is worse in the morning. " * 60 + "Lakshmi Iyer called about it."
    assert [text[a:b] for a, b in find(text)] == ["Lakshmi Iyer"]


def test_the_model_is_small_enough_for_the_repository():
    assert sum(file.stat().st_size for file in FOLDER.iterdir()) < 40_000_000


def test_no_name_and_no_sentence_is_in_two_splits():
    names = json.loads((TRAINING / "names.json").read_text(encoding="utf-8"))
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        first, second = ({n for g in names[s].values() for n in g} for s in (a, b))
        assert not first & second
        assert not {t.lower() for t, _ in sentences(a)} & {t.lower() for t, _ in sentences(b)}


def test_the_notes_say_where_the_names_stand():
    for note in Writer("train", seed=1).epoch()[:300]:
        for start, end in note.names:
            assert note.text[start:end].strip() == note.text[start:end]
            assert note.text[start].isupper()
            assert not note.text[start - 1 : start].isalnum()
    assert fixed("test") == fixed("test")


def test_half_a_name_does_not_count_as_hidden():
    [note] = [n for n in fixed("test") if n.names and " " in n.text[slice(*n.names[0])]][:1]
    [(start, end)] = note.names
    half = score([note], [[(start, note.text.index(" ", start))]])
    assert (half["hidden"], half["precision"]) == (0, 1)
    assert score([note], [[(start, end)]])["recall"] == 1
