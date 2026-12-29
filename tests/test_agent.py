"""The whole flow over real MCP calls, with a made-up policy, made-up patients and no model."""

import asyncio
import json
import re
from datetime import date

import pytest
from conftest import ScriptedModel, make_policy
from typer.testing import CliRunner

from authpilot import cli, services
from authpilot.codes import UnknownProcedureError
from authpilot.fhir.record import PatientNotFoundError
from authpilot.guardrails.injection import was_screened
from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.sections import Block, Section
from authpilot.schemas import DocKind, PARequest
from authpilot.tools.client import ToolCallError
from authpilot.tools.servers import Chart

SENTENCE = "Lumbar MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare"


def judge(prompt):
    asked = prompt.split("<criterion>")[1]
    if "6-week" in asked:
        return {
            "entries": ["procedure-1"],
            "shows": "Therapy failed.",
            "verdict": "met",
        }
    return {"entries": [], "shows": "No x-ray.", "verdict": "missing_evidence"}


def scripted():
    return ScriptedModel(
        RequestParts={
            "procedure": "Lumbar MRI",
            "site_of_service": "",
            "state": "",
            "date_of_service": "",
        },
        Labels={"s1": "criterion"},
        Denials={"denials": []},
        Judgement=judge,
    )


@pytest.fixture
def agent(make_agent):
    return make_agent(scripted())


def request(**changes):
    return PARequest(
        **{
            "payer": "uhc",
            "lob": "commercial",
            "code": "72148",
            "procedure": "Lumbar MRI",
            "date_of_service": date(2026, 12, 22),
            "patient_id": "1042",
            **changes,
        }
    )


def run(agent, asked):
    return asyncio.run(agent.run(asked))


def test_a_sentence_becomes_a_draft_for_review(agent):
    result = run(agent, SENTENCE)
    check, draft = result.check, result.draft
    assert check.requirement.status == "required"
    assert [(c.criterion, c.verdict) for c in check.criteria] == [
        ("Failure of a 6-week trial of therapy", "met"),
        ("Lumbar x-ray", "missing_evidence"),
    ]
    assert check.criteria[0].evidence == ["Procedure/1042-pt"]
    assert check.criteria[0].citations[0].doc_id == "uhc/spine"
    assert check.human_review_required
    assert (check.input_tokens, check.output_tokens) == (50, 25)  # five calls to the model
    assert draft.missing_documents == ["Documentation that shows: Lumbar x-ray"]
    assert "Draft, not submitted" in draft.packet
    assert "does not decide" in draft.packet  # our own words are not a hidden instruction
    assert not was_screened(draft.model_dump())
    assert "> Lumbar x-ray" in draft.packet
    claim = draft.bundle["entry"][0]["resource"]
    assert (claim["resourceType"], claim["use"], claim["status"]) == (
        "Claim",
        "preauthorization",
        "draft",
    )


def test_a_draft_bundle_refers_only_to_what_it_contains(agent):
    bundle = run(agent, request()).draft.bundle
    inside = {f"{e['resource']['resourceType']}/{e['resource']['id']}" for e in bundle["entry"]}

    def references(node):
        if isinstance(node, dict):
            yield from ([node["reference"]] if "reference" in node else [])
            node = list(node.values())
        for child in node if isinstance(node, list) else []:
            yield from references(child)

    assert set(references(bundle)) <= inside
    assert "Procedure/1042-pt" in inside
    assert "Procedure/1042-later" not in inside


@pytest.mark.parametrize(("excluded", "reported"), [("yes", True), ("no", False)])
def test_a_rule_elsewhere_is_reported_only_if_it_excludes_the_patient(
    make_agent, index, excluded, reported
):
    rule = "MRI is not covered for patients with a metal aneurysm clip."
    spine = make_policy("1", doc_id="uhc/spine", title="Spine", kind=DocKind.MEDICAL_POLICY)
    section = Section(path=["Non-covered"], blocks=[Block(text=rule)])

    def pick(prompt):
        number = re.search(r'number="(\d+)" title="Spine: Coverage"', prompt)[1]
        return {"rationale": "", "section": int(number)}

    model = scripted()
    model.answers |= {
        "SectionChoice": pick,
        "Labels": lambda prompt: {re.search(r"\[(s\d+)\]", prompt)[1]: "criterion"},
        "Exclusions": {"s1": {"about": "clip", "fits": "yes"}},
        "ExclusionCheck": {
            "entries": ["condition-1"],
            "shows": "A clip.",
            "excluded": excluded,
        },
    }
    agent = make_agent(model)
    # The same policy, so its other section must stay in the index.
    index.upsert(
        [
            c.model_copy(update={"chunk_id": "uhc/spine@1#s9.0"})
            for c in chunk_sections(spine, [section])
        ]
    )
    criteria = run(agent, request()).check.criteria
    assert [(c.criterion, c.verdict) for c in criteria[2:]] == [(rule, "not_met")] * reported


def test_nothing_is_drafted_when_authorization_is_not_required(agent):
    result = run(agent, request(code="99998", site_of_service="office"))
    assert result.check.requirement.status == "not_required"
    assert result.check.criteria == []
    assert result.draft is None


def test_without_a_patient_only_the_requirement_is_checked(agent):
    result = run(agent, request(patient_id=None))
    assert result.check.requirement.status == "required"
    assert result.check.criteria == []
    assert result.draft is None


def test_a_payer_without_coverage_policies_is_reported(index, agent):
    index.upsert(
        chunk_sections(
            make_policy(doc_id="cigna/list", payer="cigna"),
            [
                Section(
                    path=["72148"],
                    blocks=[
                        Block(text="Prior authorization required", page=1, kind="note"),
                        Block(text="72148", page=1, kind="codes"),
                    ],
                    group="72148",
                )
            ],
        )
    )
    result = run(agent, request(payer="cigna"))
    assert result.check.requirement.status == "required"
    assert result.check.criteria == []
    assert any("no coverage policies of Cigna commercial" in w for w in result.check.warnings)
    assert "no coverage policies of Cigna commercial" in result.draft.packet


def test_a_code_the_list_does_not_name_is_not_settled(agent):
    result = run(agent, request(code="12345"))
    assert result.check.requirement.status == "not_found"
    assert result.draft is None


def test_a_missing_code_is_looked_up_and_reported(agent):
    result = run(agent, request(code=None))
    assert result.check.request.code == "72148"
    assert "Code 72148 was taken from the procedure name. Confirm it." in result.check.warnings
    with pytest.raises(UnknownProcedureError):
        run(agent, request(code=None, procedure="Mystery"))


def test_it_stops_with_a_question_when_the_payer_is_missing(agent):
    result = run(agent, "Lumbar MRI 72148 for patient #1042")
    assert "Which payer is it?" in result.question
    assert result.check is None
    assert agent.model.calls == []


def test_an_unknown_patient_is_an_error(agent):
    with pytest.raises(PatientNotFoundError):
        run(agent, request(patient_id="9999"))


def test_no_server_can_submit_or_change_anything(agent):
    async def tools():
        return {
            f"{name}/{tool.name}"
            for name, server in agent.tools.servers.items()
            for tool in await server.list_tools()
        }

    assert asyncio.run(tools()) == {
        "fhir/get_chart",
        "fhir/hide_identifiers",
        "policy-search/read_list",
        "policy-search/search_policy",
        "policy-search/get_policy",
        "policy-search/get_section",
        "code-lookup/describe_code",
        "code-lookup/find_code",
        "request-drafter/draft",
    }


def test_a_failed_tool_call_names_the_tool(agent):
    with pytest.raises(ToolCallError, match="fhir/get_chart"):
        asyncio.run(agent.tools.call("fhir", "get_chart", Chart, patient_id="1042", as_of="soon"))


def test_the_command_line_saves_the_draft(agent, tmp_path, monkeypatch):
    monkeypatch.setattr(services, "build_agent", lambda _: agent)
    folder = tmp_path / "draft"
    result = CliRunner().invoke(cli.app, ["request", SENTENCE, "--output", str(folder)])
    assert result.exit_code == 0, result.output
    assert "Nothing was submitted" in result.output
    assert json.loads((folder / "claim-bundle.json").read_text("utf-8"))["type"] == "collection"
    assert (folder / "request.md").read_text("utf-8").startswith("# Prior authorization request")
    asked = CliRunner().invoke(cli.app, ["request", "Lumbar MRI 72148"])
    assert (asked.exit_code, "Which payer" in asked.output) == (2, True)
