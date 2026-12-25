"""Prices and speeds of the models, from configs/costs.yaml. The prices are estimates."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from authpilot.schemas import ModelCall


class ModelCosts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # US dollars per million tokens
    input_price: float
    output_price: float
    # tokens per second
    input_speed: float
    output_speed: float

    def dollars(self, call: ModelCall) -> float:
        spent = call.input_tokens * self.input_price + call.output_tokens * self.output_price
        return spent / 1_000_000

    def seconds(self, call: ModelCall) -> float:
        return call.input_tokens / self.input_speed + call.output_tokens / self.output_speed


def load_costs(path: Path) -> dict[str, ModelCosts]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: ModelCosts.model_validate(value) for name, value in raw["models"].items()}
