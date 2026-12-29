"""A small language model, trained for AuthPilot, that marks the names of people in a text.

How it was trained and measured: `training/` and `notebooks/name-finder.ipynb`. It runs with ONNX on
the processor, so a server needs neither PyTorch nor a graphics card for it.
"""

import re
from collections.abc import Iterable, Sequence
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).with_name("name_model")
# A word is a name if one of its pieces is at least this likely to be one.
THRESHOLD = 0.5
_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_POSSESSIVE = re.compile(r"['’][sS]$")
# Texts are read in parts of about this many letters, because the model learned from short notes.
_PART = 600


def spans_of(
    text: str,
    offsets: Iterable[tuple[int, int]],
    likely: Sequence[float],
    threshold: float = THRESHOLD,
) -> list[tuple[int, int]]:
    """The names in `text`, from how likely each piece of a word belongs to one."""
    pieces = [(start, end, p) for (start, end), p in zip(offsets, likely, strict=True) if end]
    spans: list[tuple[int, int]] = []
    for word in _WORD.finditer(text):
        start, end = word.span()
        if not any(p >= threshold and a < end and b > start for a, b, p in pieces):
            continue
        end = start + len(_POSSESSIVE.sub("", word[0]))
        if spans and not text[spans[-1][1] : start].strip(" ."):
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


class NameFinder:
    def __init__(self, folder: Path = FOLDER, threshold: float = THRESHOLD):
        self._folder = folder
        self._threshold = threshold
        self._find = lru_cache(maxsize=4096)(self._read)

    @cached_property
    def _session(self):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        return onnxruntime.InferenceSession(
            self._folder / "model.onnx", options, providers=["CPUExecutionProvider"]
        )

    @cached_property
    def _tokenizer(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self._folder / "tokenizer.json"))
        tokenizer.no_truncation()  # it was cut to the length of the training notes
        return tokenizer

    def __call__(self, text: str) -> list[tuple[int, int]]:
        """Start and end of each name."""
        return [
            (offset + start, offset + end)
            for offset, part in _parts(text)
            for start, end in self._find(part)
        ]

    def _read(self, text: str) -> list[tuple[int, int]]:
        if not _WORD.search(text):
            return []
        read = self._tokenizer.encode(text)
        [scores] = self._session.run(
            None,
            {
                "input_ids": np.array([read.ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(read.ids)), dtype=np.int64),
            },
        )
        other, name = scores[0, :, 0], scores[0, :, 1]
        return spans_of(text, read.offsets, 1 / (1 + np.exp(other - name)), self._threshold)


def _parts(text: str) -> Iterable[tuple[int, str]]:
    """The text in parts that end with a sentence, or at least with a word."""
    start = 0
    while len(text) - start > _PART:
        window = text[start : start + _PART]
        cut = max(window.rfind(end) for end in (". ", "\n", "; ")) + 1
        cut = cut or window.rfind(" ") + 1 or _PART
        yield start, window[:cut]
        start += cut
    yield start, text[start:]
