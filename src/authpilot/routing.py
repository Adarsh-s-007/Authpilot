"""Send each model task to the small or the large model.

The gateway handles what happens after that: retries, falling back to the other model, and caching.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import yaml

from authpilot.rag.llm import ChatModel, LLMResult, T


class Tier(StrEnum):
    SMALL = "small"
    LARGE = "large"


def load_routes(path: Path) -> dict[str, Tier]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {task: Tier(tier) for task, tier in entries.items()}


@dataclass
class RoutedModel:
    models: Mapping[Tier, ChatModel]
    routes: Mapping[str, Tier]

    def generate(self, system: str, user: str, schema: type[T]) -> LLMResult[T]:
        # A task that nobody has routed goes to the better model.
        tier = self.routes.get(schema.__name__, Tier.LARGE)
        return self.models[tier].generate(system, user, schema)
