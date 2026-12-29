from datetime import date

import pytest
from conftest import SharedWordReranker, make_policy

from authpilot.fhir.record import PatientRecord
from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.sections import Block, Section
from authpilot.retrieval.retriever import Retriever, Stages
from authpilot.retrieval.rewrite import Glossary
from authpilot.schemas import Diagnosis, DocKind, LineOfBusiness, PARequest

GLOSSARY = Glossary(
    abbreviations={"ESI": "epidural steroid injection", "PT": "physical therapy"},
    synonyms={"neck": "cervical spine"},
    procedures={"72148": ["lumbar MRI"], "72141": ["neck MRI", "cervical MRI"]},
)


def patient(*diagnoses):
    conditions = [
        {
            "resourceType": "Condition",
            "id": str(number),
            "code": {
                "text": name,
                "coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": code}],
            },
        }
        for number, (name, code) in enumerate(diagnoses)
    ]
    return PatientRecord({"resourceType": "Patient", "id": "p"}, conditions)


@pytest.fixture
def retriever(index):
    """A list with a diagnosis exception on another page, and two policies that print codes."""
    codes = "\n".join(f"C50.{n:03d}" for n in range(200))
    row = Section(
        path=["Breast surgery"],
        context=[Block(text="Prior authorization required", page=2)],
        blocks=[
            Block(text="19328", page=2, kind="codes"),
            Block(text="Not required for these diagnosis codes:", page=2, kind="note"),
            Block(text=codes, page=3, kind="diagnoses"),
        ],
        group="row-1",
    )
    index.upsert(chunk_sections(make_policy("v2", doc_id="uhc/list-2"), [row]))
    for name, code in (("spine", "72148"), ("breast", "19328")):
        policy = make_policy("1", doc_id=f"uhc/{name}", kind=DocKind.MEDICAL_POLICY)
        table = Section(
            path=["Applicable Codes"], blocks=[Block(text=code, page=9)], code_table=True
        )
        rules = Section(path=["Coverage"], blocks=[Block(text=f"{name} criteria", page=1)])
        index.upsert(chunk_sections(policy, [table, rules]))
    return Retriever(index, SharedWordReranker(), GLOSSARY, top_k=5)


def request(code="19328", **changes):
    return PARequest(
        **{
            "payer": "uhc",
            "lob": LineOfBusiness.COMMERCIAL,
            "code": code,
            "procedure": "Implant removal",
            "date_of_service": date(2026, 12, 22),
            **changes,
        }
    )


def test_the_row_that_lists_the_diagnosis_comes_with_the_row_that_lists_the_code(retriever):
    found = retriever.retrieve(request(), patient(("Breast cancer", "C50.150")).diagnoses)
    code_row, diagnosis_row = [item.chunk for item in found.results[:2]]
    assert code_row.codes == ["19328"]
    assert "C50.150" in diagnosis_row.diagnoses
    assert "C50.150 (Breast cancer) is among" in found.facts[1]
    assert found.diagnosis_listed == {code_row.group: True}


def test_a_diagnosis_that_is_not_in_the_row_is_reported(retriever):
    found = retriever.retrieve(request(), patient(("Back pain", "M54.50")).diagnoses)
    assert "M54.50 (Back pain) is not among" in found.facts[1]
    assert list(found.diagnosis_listed.values()) == [False]
    assert [item.chunk.diagnoses for item in found.results if item.chunk.group] == [[]]


def test_unknown_diagnoses_are_not_the_same_as_none(retriever):
    assert retriever.retrieve(request()).diagnosis_listed == {}
    assert list(retriever.retrieve(request(), []).diagnosis_listed.values()) == [False]


def test_only_policies_that_print_the_code_are_searched_and_code_tables_are_hidden(retriever):
    found = retriever.retrieve(request())
    policies = [item.chunk for item in found.results if item.chunk.policy.kind != DocKind.PA_LIST]
    assert [(chunk.policy.doc_id, chunk.section) for chunk in policies] == [
        ("uhc/breast", "Coverage")
    ]


def test_every_policy_is_searched_when_none_prints_the_code(retriever):
    found = retriever.retrieve(request("99999"))
    assert "does not name code 99999" in found.facts[0]
    searched = {item.chunk.policy.doc_id for item in found.results}
    assert {"uhc/spine", "uhc/breast"} <= searched


def test_the_reranker_gets_a_question_and_only_criteria(retriever):
    asked = []

    class Spy(SharedWordReranker):
        def score(self, query, texts):
            asked.append((query, texts))
            return super().score(query, texts)

    retriever.reranker = Spy()
    neck_pain = Diagnosis(code="M54.2", name="Neck pain")
    retriever.retrieve(request("99999", procedure="Neck MRI"), [neck_pain])
    [(question, texts)] = asked
    assert question == "When is Neck MRI, cervical spine medically necessary for Neck pain?"
    assert not any("Prior authorization required" in text for text in texts)


def test_a_payer_without_a_list_gets_no_list_facts(retriever):
    found = retriever.retrieve(request(payer="cms", lob=LineOfBusiness.MEDICARE))
    assert found.facts == []
    assert {item.chunk.policy.payer for item in found.results} == {"cms"}


def test_a_code_that_no_dated_list_names_is_looked_for_in_each_of_them(retriever):
    for doc_id, title in (("cigna/removed", "Removed codes"), ("cigna/list", "List")):
        policy = make_policy("2027-01", doc_id=doc_id, payer="cigna", title=title)
        codes = Block(text="J3242", page=2, kind="codes")
        row = Section(path=[title], blocks=[codes], group="row-1", lookup_only=True)
        retriever.index.upsert(chunk_sections(policy, [row]))
    found = retriever.retrieve(request("99213", payer="cigna"))
    assert found.results == []
    assert found.facts == [
        "The complete List, version 2027-01, does not name code 99213.",
        "The complete Removed codes, version 2027-01, does not name code 99213.",
    ]


def test_stages_can_be_switched_off(retriever):
    retriever.stages = Stages(code_lookup=False, hybrid=False, rerank=False, rewrite=False)
    found = retriever.retrieve(request())
    assert found.facts == []
    assert len(found.results) == 5


def test_expansion_adds_policy_wording_and_keeps_the_original():
    assert GLOSSARY.expand("ESI for neck pain") == (
        "ESI for neck pain, epidural steroid injection, cervical spine"
    )
    # Whole words only, and abbreviations are case-sensitive.
    assert GLOSSARY.expand("PTSD in pt with necklace") == "PTSD in pt with necklace"


def test_a_code_comes_only_from_an_exact_name():
    assert GLOSSARY.code_for("Neck  mri") == "72141"
    assert GLOSSARY.code_for("lumbar MRI with contrast") is None


def test_resolved_conditions_are_not_diagnoses():
    record = patient(("Old", "A00.0"), ("Current", "B00.0"))
    record.resources[0]["clinicalStatus"] = {"coding": [{"code": "resolved"}]}
    assert record.diagnoses == [Diagnosis(code="B00.0", name="Current")]
