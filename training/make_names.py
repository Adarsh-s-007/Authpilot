"""Names of people from many countries, split so that no test name was ever seen in training.

    python training/make_names.py

The US names are the census lists that AuthPilot already uses. The others come from the open
source package Faker, and only those that the census does not list count as "world".
"""

import json
import pkgutil
import re
import unicodedata
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import faker.providers.person as person
from faker import Generator

FILE = Path(__file__).with_name("names.json")
CENSUS = Path(__file__).parents[1] / "src/authpilot/guardrails/names"
# How many US names to take, most frequent first is not known, so they are taken evenly.
US_NAMES = 4000
LATIN = re.compile(r"[A-ZÀ-ÖØ-ÞĀ-Ž][a-zß-öø-ÿā-ž]+(?:[-'’ ][A-ZÀ-ÖØ-ÞĀ-Ž][a-zß-öø-ÿā-ž]+)*")


def plain(name: str) -> str:
    letters = unicodedata.normalize("NFKD", name)
    return re.sub(r"[^A-Z]", "", letters.upper())


def split_of(name: str) -> str:
    """By the name itself, so that Kim is in one split as a first and as a last name."""
    bucket = int(sha256(plain(name).encode()).hexdigest(), 16) % 10
    return "test" if bucket < 2 else "validation" if bucket == 2 else "train"


def census(file: str) -> list[str]:
    lines = (CENSUS / file).read_text(encoding="utf-8").splitlines()
    names = sorted(line for line in lines if line and not line.startswith("#"))
    return [name.title() for name in names[:: max(1, len(names) // US_NAMES)]]


def world(kind: str) -> dict[str, str]:
    """Each name with a country that uses it."""
    found: dict[str, str] = {}
    for locale in sorted(module.name for module in pkgutil.iter_modules(person.__path__)):
        if locale == "en_US":
            continue
        provider = import_module(f"{person.__name__}.{locale}").Provider(Generator())
        for attribute in (f"{kind}_names", f"{kind}_names_male", f"{kind}_names_female"):
            for name in getattr(provider, attribute, ()):
                if 2 < len(name) < 20 and LATIN.fullmatch(name):
                    found.setdefault(name, locale)
    return found


def main() -> None:
    listed = {
        plain(line)
        for file in ("first.txt", "last.txt")
        for line in (CENSUS / file).read_text(encoding="utf-8").splitlines()
    }
    ordinary = set((CENSUS / "ordinary.txt").read_text(encoding="utf-8").splitlines())
    names: dict = {
        split: {f"{kind}_{group}": [] for kind in ("first", "last") for group in ("us", "world")}
        for split in ("train", "validation", "test")
    }
    for kind in ("first", "last"):
        abroad = [name for name in world(kind) if plain(name) not in listed]
        for group, some in (("us", census(f"{kind}.txt")), ("world", abroad)):
            for name in some:
                if plain(name) not in ordinary:
                    names[split_of(name)][f"{kind}_{group}"].append(name)
    lines = ",\n".join(
        f" {json.dumps(split)}: {{\n"
        + ",\n".join(
            f"  {json.dumps(key)}: {json.dumps(sorted(set(some)), ensure_ascii=False)}"
            for key, some in groups.items()
        )
        + "\n }"
        for split, groups in names.items()
    )
    FILE.write_text(f"{{\n{lines}\n}}\n", encoding="utf-8", newline="\n")
    for split, groups in names.items():
        print(split, {key: len(set(some)) for key, some in groups.items()})


if __name__ == "__main__":
    main()
