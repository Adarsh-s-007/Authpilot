"""A local model writes made-up chart sentences, with [NAME] where a person's name stands.

    python training/write_sentences.py train http://127.0.0.1:8081/v1 qwen3.5-4b

The three splits share no topic, and `test` is written by another model than the one that wrote the
sentences to learn from. Otherwise the test would only show that the name finder knows one writer.
"""

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from pydantic import BaseModel

from authpilot.config import get_settings
from authpilot.guardrails.redaction import Redactor
from authpilot.rag.llm import LLMOutputError, LLMUnavailableError, OpenAICompatibleModel

FOLDER = Path(__file__).with_name("sentences")
FORMS = ("full name", "first name", "last name")

PEOPLE = {
    "train": [
        "a daughter or son who helps at home",
        "a husband, wife or partner",
        "a physical therapist",
        "a nurse on the ward",
        "a doctor in another clinic",
        "a neighbor who drives the patient",
        "a home health aide",
        "a social worker",
        "the patient",
        "a pharmacist",
        "a surgeon who did an earlier operation",
        "a friend at the visit",
    ],
    "validation": ["a grandparent or cousin", "an occupational therapist", "a case manager"],
    "test": [
        "a parent or a sibling",
        "a dietitian or speech therapist",
        "an interpreter",
        "a coworker or an employer",
        "a radiologist or an anesthesiologist",
        "a teacher or a coach",
        "the patient",
        "a landlord or a roommate",
    ],
}
STYLES = {
    "train": [
        "full sentences in the past tense",
        "clipped notes with abbreviations such as pt, w/, s/p, c/o and f/u",
        "the log of a phone call",
        "a physical therapy progress note",
        "a home visit report",
        "a discharge plan",
        "a note that starts with the name",
        "a note in which the name comes last",
        "a note about medicines and their side effects",
        "a note that also mentions a hospital, a drug or a test by its proper name",
    ],
    "validation": ["a nurse's handover", "a letter to another clinic", "short lines from a form"],
    "test": [
        "a dictated note, one long sentence each",
        "very short notes, fewer than eight words, often without a verb",
        "an emergency department triage note",
        "a consultation report",
        "a note about consent, forms and appointments",
        "a note that also mentions a hospital, a drug or a test by its proper name",
    ],
}
# Sentences without a name, but with capitalized words that look like one.
PLAIN = {
    "train": [
        "brand names of drugs at the start or in the middle of the sentence",
        "tests, signs and scores that are named after a person",
        "diseases and syndromes that are named after a person",
        "hospitals, clinics and cities",
        "insurers and their plans",
        "headings and titles in which every word has a capital letter",
        "body parts, vertebrae and ICD-10 codes",
        "months, weekdays and dates",
        "medical devices and their makers",
        "relatives and staff without their names, such as her daughter or the nurse",
    ],
    "validation": ["operations named after a person", "generic drugs in upper case"],
    "test": [
        "brand names of drugs next to verbs such as failed, tried, stopped and started",
        "signs, tests, grades and operations that are named after a person",
        "hospitals and rehabilitation centers that are named after a person or a saint",
        "order lines and result lines in which most words have a capital letter",
        "states, cities, insurers and languages",
        "relatives, doctors and staff without their names",
    ],
}
ROUNDS = {"train": 1, "validation": 2, "test": 1}
SYSTEM = "You write made-up notes for the charts of a US clinic. Nobody in them is real."


class Sentences(BaseModel):
    sentences: list[str]


def prompts(split: str) -> list[tuple[str, str]]:
    """Pairs of the form of the name, or "none", and what the model is asked."""
    with_name = [
        (
            form,
            f"Write 15 different chart sentences that mention {who}. Style: {style}. Write the "
            f"placeholder [NAME] exactly once in every sentence, where the {form} stands. Write no "
            "other name of a person, no article before [NAME], and mostly no title such as Dr. "
            "Vary the wording, the verb and the place of [NAME].",
        )
        for (who, style), form in zip(
            product(PEOPLE[split], STYLES[split]), FORMS * 100, strict=False
        )
    ]
    plain = [
        (
            "none",
            f"Write 20 different chart sentences that contain {what}. Style: {style}. "
            "Write no name of a real or made-up person. Vary the wording.",
        )
        for what, style in product(PLAIN[split], STYLES[split][:4])
    ]
    return (with_name + plain) * ROUNDS[split]


def tidy(sentence: str) -> str:
    """Without the number of a list and the quotation marks that a model likes to add."""
    return re.sub(r"^\d{1,2}[.)] ", "", " ".join(sentence.split()).strip('"“”'))


def usable(sentence: str, form: str, redact: Redactor) -> bool:
    if not 8 < len(sentence) < 300 or sentence.count("[NAME]") != (form != "none"):
        return False
    if re.search(r"\b(?:[Tt]he|[Aa]n?) \[NAME\](?!['’]s)", sentence) or re.search(
        r"[\[\]<>{}]", sentence.replace("[NAME]", "")
    ):
        return False
    # A second name that the model wrote anyway would be learned as "not a name".
    return "<NAME>" not in redact(sentence.replace("[NAME]", "xx"))


def main(split: str, url: str, name: str) -> None:
    settings = get_settings().model_copy(
        update={"llm_base_url": url, "llm_temperature": 0.9, "llm_max_tokens": 1600}
    )
    model = OpenAICompatibleModel(settings, name)

    def ask(prompt: tuple[str, str]) -> list[tuple[str, str]]:
        form, text = prompt
        try:
            answer = model.generate(SYSTEM, text, Sentences).output.sentences
        except (LLMOutputError, LLMUnavailableError) as error:
            print("skipped:", str(error)[:80], flush=True)
            return []
        return [(tidy(sentence), form) for sentence in answer]

    asked = prompts(split)
    random.Random(1).shuffle(asked)
    with ThreadPoolExecutor(4) as pool:
        written = [item for items in pool.map(ask, asked) for item in items]
    redact = Redactor(name_finder=lambda text: [])  # the rules alone
    kept = {text: form for text, form in written if usable(text, form, redact)}
    result = {
        "writer": name,
        "sentences": [{"text": text, "name": form} for text, form in sorted(kept.items())],
    }
    file = FOLDER / f"{split}.json"
    file.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{file.name}: {len(kept)} of {len(written)} sentences kept")


if __name__ == "__main__":
    main(*sys.argv[1:4])
