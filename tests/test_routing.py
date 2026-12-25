"""Which model does which task."""

import inspect
from pathlib import Path

import pytest
from conftest import ScriptedModel
from pydantic import create_model

from authpilot.agent import criteria, intake, prompts, requirement
from authpilot.config import Settings
from authpilot.rag import prompt
from authpilot.rag.llm import OpenAICompatibleModel
from authpilot.routing import RoutedModel, Tier, load_routes
from authpilot.services import build_model


def test_a_task_goes_to_its_tier_and_an_unknown_one_to_the_large_model():
    small, large = ScriptedModel(Easy={}), ScriptedModel(Hard={}, New={})
    model = RoutedModel(
        {Tier.SMALL: small, Tier.LARGE: large}, {"Easy": Tier.SMALL, "Hard": Tier.LARGE}
    )
    for task in ("Easy", "Hard", "New"):
        model.generate("system", "user", create_model(task))
    assert [name for name, _ in small.calls] == ["Easy"]
    assert [name for name, _ in large.calls] == ["Hard", "New"]


def test_every_routed_task_exists_in_the_code():
    source = "".join(inspect.getsource(m) for m in (criteria, intake, prompts, requirement))
    source += inspect.getsource(prompt)
    for task in load_routes(Settings(_env_file=None).routing_path):
        assert f'"{task}"' in source or f"class {task}(" in source, task


@pytest.mark.parametrize(("large", "kind"), [(None, OpenAICompatibleModel), ("big", RoutedModel)])
def test_routing_needs_a_large_model(large, kind):
    settings = Settings(
        _env_file=None, llm_base_url="http://gateway/v1", llm_model="small", llm_large_model=large
    )
    assert isinstance(build_model(settings), kind)


def test_the_helm_chart_has_the_same_gateway_configuration():
    """Helm cannot read files outside the chart, so it holds a copy."""
    copy = Path("deploy/helm/authpilot/files/gateway.yaml")
    assert copy.read_text("utf-8") == Path("configs/gateway.yaml").read_text("utf-8")
