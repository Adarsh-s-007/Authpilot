"""The dashboard and the alerts only work if they use names that the API really exports."""

import json
import re
from pathlib import Path

import yaml
from prometheus_client import REGISTRY

from authpilot.api import STATUS
from authpilot.config import get_settings
from authpilot.ops import metrics
from authpilot.ops.access import Budgets

MONITORING = Path("deploy/monitoring")


def exported():
    names = set()
    for family in REGISTRY.collect():
        suffixes = {
            "counter": ("_total",),
            "histogram": ("_bucket", "_sum", "_count"),
        }.get(family.type, ("",))
        names |= {family.name + suffix for suffix in suffixes}
    return names


def test_the_dashboard_and_the_alerts_use_metrics_that_exist():
    dashboard = json.loads(
        (MONITORING / "grafana/dashboards/authpilot.json").read_text(encoding="utf-8")
    )
    queries = [t["expr"] for panel in dashboard["panels"] for t in panel.get("targets", [])]
    alerts = yaml.safe_load((MONITORING / "alerts.yml").read_text(encoding="utf-8"))
    queries += [rule["expr"] for group in alerts["groups"] for rule in group["rules"]]
    used = {name for query in queries for name in re.findall(r"authpilot_\w+", query)}
    assert used
    assert used <= exported()


def test_every_known_failure_is_counted_from_zero():
    """An alert misses the first event of a series that did not exist before."""
    kinds = {error.__name__ for error in STATUS} | {"answered", "question", "refused"}
    assert kinds <= set(metrics.OUTCOMES)
    for outcome in metrics.OUTCOMES:
        labels = {"route": "check", "outcome": outcome}
        assert REGISTRY.get_sample_value("authpilot_requests_total", labels) is not None


def test_the_budgets_file_can_be_read():
    assert Budgets.load(get_settings().budgets_path).of("any team") > 0
