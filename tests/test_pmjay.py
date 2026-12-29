"""India's PM-JAY: reading its documents and checking a request, with a made-up guideline."""

import asyncio
import io
import json
import zipfile
from datetime import date

import httpx
import pytest
from conftest import ScriptedModel, make_policy

from authpilot.agent.compare import below_limit, too_little
from authpilot.agent.guideline import guideline_criteria
from authpilot.agent.intake import read_request
from authpilot.agent.statements import Asks
from authpilot.codes import CodeBook, CodeSystem, UnknownProcedureError
from authpilot.config import get_settings
from authpilot.fhir.record import BundleRecordSource, ChartEntry, PatientRecord
from authpilot.fhir.scenarios import build_bundle
from authpilot.guardrails.redaction import Redactor
from authpilot.ingest import pmjay
from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.fetch import WrongContentError, fetch_corpus, read_lock
from authpilot.ingest.manifest import Manifest, SourceDocument
from authpilot.payers import PayerDirectory
from authpilot.retrieval.rewrite import Glossary
from authpilot.schemas import DocKind, LineOfBusiness, PARequest, RequirementStatus, Verdict

GUIDELINE = """\
Guidance document
Procedures covered/ procedure count: 2
Package name Procedure name HBP 1.0 code HBP 2.0 code Package price*
Shoulder Repair First - Shoulder
Repair S500001 SB901A 35,000
Shoulder Repair Revision - Shoulder Repair New package SB901B 40,000
ALOS: 2 days
1.2 Clinical key pointers:
a. Torn tendon
• Pain at night
• Weak arm that does not
get better
1.3 Mandatory documents- For healthcare providers
Mandatory document First Revision
i. At the time of Pre-authorisation
a. Clinical notes Yes Yes
b. MRI / USG of the
shoulder
Yes Yes
c. X-ray that shows the implant No Yes
ii. At the time of claim submission
a. Discharge summary Yes Yes
3.2 Below mentioned are the scenarios where a provision would be built in TMS for
pop-ups:
I. Does the Post-op X-ray show the implant? – Yes
II. If the patient is undergoing Revision shoulder repair, does the X-ray
show the implant? – Yes
III. Is the patient age >55 years? - Yes
IV. Same shoulder operated on in the past? No
Till the time the functionality is being developed
"""
RULES = """\
3.1 Burns Management
• Total number of packages: 6
• Pre-authorization: Mandatory for all packages for progressive extension of treatment/ hospital
stay
• Pre-authorization remarks: Nil
3.2 Orthopedics
• Pre-authorization: Mandatory for all packages
• Pre-authorization remarks: Prior approval must be taken for all
replacement surgeries
3.3 Urology
• Total number of packages: 3
3.4 A specialty without codes
• Pre-authorization: Mandatory for all packages
Section 4. Using the packages
"""
SPECIALTIES = {"BM": "Burns Management", "SB": "Orthopedics", "SU": "Urology"}
LIST = "1 Orthopedics SB SB901 Shoulder Repair SB901A First 35000\n2 SB901B\n3 BM001A\n4 SU001A"


@pytest.fixture
def read(monkeypatch, tmp_path):
    """Parse a text as if it were the text of a PDF with one page."""
    monkeypatch.setattr(pmjay, "SPECIALTIES", SPECIALTIES)

    def parse(parser, text):
        lines = [pmjay._Line(1, line) for line in text.splitlines()]
        monkeypatch.setattr(pmjay, "_read", lambda path: iter(lines))
        return parser(tmp_path / "made-up.pdf")

    return parse


def policy(doc_id, kind, version="1"):
    return make_policy(
        version,
        date(2022, 1, 1),
        doc_id=f"pmjay/{doc_id}",
        title=doc_id,
        payer="pmjay",
        lob=LineOfBusiness.PUBLIC,
        kind=kind,
    )


@pytest.fixture
def guideline(read):
    sections = read(pmjay.parse_guideline, GUIDELINE)
    return chunk_sections(policy("shoulder", DocKind.TREATMENT_GUIDELINE), sections)


def test_each_code_gets_the_documents_and_questions_of_its_own_column(guideline):
    first, revision = (guideline_criteria(guideline, code) for code in ("SB901A", "SB901B"))
    assert [(c.asks, c.claim) for c in first] == [
        (Asks.DOCUMENT, "Clinical notes"),
        (Asks.DOCUMENT, "MRI / USG of the shoulder"),
        (Asks.YES, "Is the patient age >55 years?"),
        (Asks.NO, "Same shoulder operated on in the past?"),
        (
            Asks.POINTERS,
            "Clinical key pointers\n  - Torn tendon\n    - Pain at night\n"
            "    - Weak arm that does not get better",
        ),
    ]
    more = {c.text for c in revision} - {c.text for c in first}
    assert more == {
        "X-ray that shows the implant",
        "If the patient is undergoing Revision shoulder repair, does the X-ray show the implant? "
        "– Yes",
    }
    # Asked when the hospital claims its money, not before the operation.
    assert not any("Post-op" in c.text or "Discharge" in c.text for c in revision)
    # Worth a line in the answer only if the chart says yes.
    assert [c.is_aside for c in first] == [False, False, False, True, False]


def test_a_procedure_is_named_by_the_text_before_its_code(guideline):
    table = next(chunk for chunk in guideline if chunk.code_table)
    assert table.codes == ["SB901A", "SB901B"]
    assert "SB901A Shoulder Repair First - Shoulder Repair\n" in table.text


def test_a_table_with_other_columns_is_an_error(read):
    with pytest.raises(ValueError, match="3 marks for 2 codes"):
        read(pmjay.parse_guideline, GUIDELINE.replace("notes Yes Yes", "notes Yes Yes No"))


def test_questions_below_two_headings_belong_to_one_procedure_each(read):
    text = GUIDELINE.replace("I. Does the Post-op", "First\nI. Pain? Yes\nRevision\nI. Does the")
    sections = read(pmjay.parse_guideline, text.replace("Does the X-ray show the", "Is there an"))
    questions = [s for s in sections if s.path[0] == pmjay.QUESTIONS]
    asked = {s.path[1]: [b.text for b in s.blocks] for s in questions}
    assert asked["SB901A"] == ["Pain? Yes"]
    assert "Pain? Yes" not in asked["SB901B"]


def test_a_missing_specialty_is_an_error(read):
    with pytest.raises(ValueError, match="Urology"):
        read(pmjay.parse_user_guidelines, RULES.replace("3.3 Urology", "3.3 Something else"))


CHART = {
    "gender": "female",
    "born": date(1975, 6, 1),
    "state": "Telangana",
    "country": "IN",
    "conditions": {"tear": {"text": "Torn tendon", "icd10": "M75.10", "onset": "2026-10-01"}},
    "procedures": {
        "visit": {"text": "Consultation", "date": "2026-12-01", "note": "Pain at night."},
        "old": {"text": "Repair of the same shoulder", "date": "2020-02-03"},
    },
}


def judge(prompt):
    asked = prompt.split("<criterion>")[1]
    if "notes" in asked or "operated" in asked or "pointers" in asked:
        return {"entries": ["procedure-1"], "shows": "It is there.", "verdict": "met"}
    if "age" in asked:  # wrong on purpose: the patient is 51
        return {"entries": ["patient-1"], "shows": "The patient is old enough.", "verdict": "met"}
    return {"entries": [], "shows": "No scan.", "verdict": "missing_evidence"}


@pytest.fixture
def agent(make_agent, index, read, guideline, tmp_path):
    listed = read(pmjay.parse_package_list, LIST)
    rules = read(pmjay.parse_user_guidelines, RULES)
    index.upsert(chunk_sections(policy("packages", DocKind.PA_LIST), listed))
    index.upsert(chunk_sections(policy("rules", DocKind.PA_LIST), rules))
    index.upsert(guideline)
    model = ScriptedModel(Denials={"denials": []}, Judgement=judge)
    built = make_agent(model)
    (tmp_path / "india.json").write_text(json.dumps(build_bundle("2001", CHART)), "utf-8")
    assert BundleRecordSource(tmp_path).get("2001")
    built.scripted = model
    return built


def ask(agent, code="SB901A", patient=None):
    request = PARequest(
        payer="pmjay",
        lob=LineOfBusiness.PUBLIC,
        code=code,
        procedure="Shoulder repair",
        date_of_service=date(2026, 12, 22),
        patient_id=patient,
    )
    return asyncio.run(agent.run(request))


@pytest.mark.parametrize(
    ("code", "status", "words"),
    [
        ("SB901A", RequirementStatus.REQUIRED, '"Pre-authorization: Mandatory for all packages"'),
        ("BM001A", RequirementStatus.CONDITIONAL, "for progressive extension of treatment"),
        ("SU001A", RequirementStatus.NOT_FOUND, "no rule for its specialty was found"),
        ("SB999Z", RequirementStatus.NOT_FOUND, "does not name code SB999Z"),
    ],
)
def test_the_rule_comes_from_the_specialty_and_the_code_from_the_list(agent, code, status, words):
    answer = ask(agent, code).check.requirement
    assert answer.status is status
    assert words in answer.rationale
    cited = [citation.doc_id for citation in answer.citations]
    known = status is not RequirementStatus.NOT_FOUND
    assert cited == (["pmjay/rules", "pmjay/packages"] if known else [])
    assert agent.scripted.calls == []  # code reads the rule, not a model


def test_a_request_is_checked_against_the_guideline_and_drafted(agent):
    result = ask(agent, patient="2001")
    found = {item.criterion.split("\n")[0]: item.verdict for item in result.check.criteria}
    assert found == {
        "Clinical notes": Verdict.MET,
        "MRI / USG of the shoulder": Verdict.MISSING_EVIDENCE,
        "Is the patient age >55 years? - Yes": Verdict.NOT_MET,  # code corrects the model
        "Same shoulder operated on in the past? No": Verdict.NOT_MET,
        "Clinical key pointers": Verdict.MET,
    }
    assert any("States can change the rules" in text for text in result.check.warnings)
    assert any("all replacement surgeries" in text for text in result.check.warnings)
    draft = result.draft
    assert draft.missing_documents == ["Documentation that shows: MRI / USG of the shoulder"]
    assert "PM-JAY ID of the patient" in draft.to_complete
    assert "NPI" not in draft.packet
    claim = draft.bundle["entry"][0]["resource"]
    assert claim["status"] == "draft"
    assert "x12" not in json.dumps(draft.bundle)


def test_no_age_limit_is_met_by_a_younger_patient():
    chart = [entry for entry in _entries() if entry.age is not None]
    assert too_little("is the patient age >55 years?", chart, chart).verdict is Verdict.NOT_MET
    assert too_little("is the patient age >50 years?", chart, chart) is None


@pytest.mark.parametrize(
    ("question", "entry", "reason"),
    [
        ("BCVA < 6/9", "Best corrected visual acuity: 6/6", "6/6 is not worse than 6/9."),
        ("BCVA < 6/9", "Best corrected visual acuity: 6/9", "6/9 is not worse than 6/9."),
        ("BCVA < 6/9", "Best corrected visual acuity: 6/24", None),
        ("Renal stone >20 mm?", "NCCT: stones of 7 mm and 11.5 mm", "11.5 mm is not over 20 mm."),
        ("Renal stone >20 mm?", "NCCT: stone of 20 mm", "20 mm is not over 20 mm."),
        ("Renal stone >20 mm?", "NCCT: stone of 2.6 cm, another of 4 mm", None),
        ("Renal stone >20 mm?", "NCCT: large stone", None),
    ],
)
def test_code_compares_sizes_and_eyesight(question, entry, reason):
    found = below_limit(question, [ChartEntry("Observation/1", entry)])
    assert (found.reason if found else None) == reason


def _entries():
    [patient, *rest] = [e["resource"] for e in build_bundle("2001", CHART)["entry"]]
    return PatientRecord(patient, rest).entries(date(2026, 12, 22))


def test_a_name_finds_the_code_of_the_right_country():
    names = ["total knee replacement"]
    codes = CodeBook(Glossary(procedures={"27447": names}, packages={"SB039A": names}))
    assert codes.find("Total knee replacement").code == "27447"
    found = codes.find("Total knee replacement", "pmjay")
    assert (found.code, found.system) == ("SB039A", CodeSystem.PMJAY)
    assert "SB039A" in str(UnknownProcedureError("knee", "pmjay"))


@pytest.mark.parametrize(
    ("payer", "written", "day"),
    [
        ("PM-JAY", "05/01/2027", date(2027, 1, 5)),
        ("PM-JAY", "24-12-2026", date(2026, 12, 24)),
        ("UnitedHealthcare", "05/01/2027", date(2027, 5, 1)),
    ],
)
def test_a_date_is_read_as_the_country_writes_it(payer, written, day):
    # The model left the procedure out, so code takes the words before the patient.
    parts = {"procedure": "", "site_of_service": "", "state": "", "date_of_service": written}
    text = f"Total knee replacement for patient #2001 on {written}, payer: {payer}"
    payers = PayerDirectory.load(get_settings().payers_path)
    found = read_request(text, text, payers, ScriptedModel(RequestParts=parts), date(2026, 12, 1))
    assert found.request.procedure == "Total knee replacement"
    assert found.request.date_of_service == day


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("Aadhaar 1234 5678 9012 checked", "Aadhaar <ID> checked"),
        ("Aadhar card no: 234567890123", "Aadhar card no: <ID>"),
        ("seen with 4321-8765-2109", "seen with <ID>"),
        ("PAN: ABCDE1234F.", "PAN: <ID>."),
        ("ABHA 91-1234-5678-9012", "ABHA <ID>"),
        ("PM-JAY ID: PX7K2M9Q1", "PM-JAY ID: <ID>"),
        ("call +91 98480 12345 or 9848012345", "call <PHONE> or <PHONE>"),
        ("Pin code 500072", "Pin code <ADDRESS>"),
    ],
)
def test_indian_identifiers_are_hidden(text, hidden):
    assert Redactor(lambda _: [])(text) == hidden


@pytest.mark.parametrize(
    "text",
    [
        "Total knee replacement (SB039A), payer: Ayushman Bharat PM-JAY",
        "PM-JAY SB039A",
        "Platelets 250000, BP 134/82, blood sugar 98, 136 and 118 mg/dL",
        "Best corrected visual acuity 6/24, axial length 23.42 mm",
        "Renal stone of 26 mm, creatinine 1.1",
    ],
)
def test_the_scheme_the_codes_and_the_results_stay(text):
    assert Redactor()(text) == text


def test_a_guideline_is_taken_out_of_its_archive(tmp_path):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("Set 1/Shoulder.pdf", b"%PDF shoulder")
        archive.writestr("Set 1/Elbow.pdf", b"%PDF elbow")
    asked = []

    def answer(request):
        asked.append(str(request.url))
        return httpx.Response(200, content=packed.getvalue())

    documents = [
        SourceDocument(policy(name, DocKind.TREATMENT_GUIDELINE), member=f"{name.title()}.pdf")
        for name in ("shoulder", "elbow")
    ]
    client = httpx.Client(transport=httpx.MockTransport(answer))
    lock = tmp_path / "lock.json"
    fetch_corpus(Manifest({}, documents), tmp_path, lock, client=client, delay_s=0, log=print)
    assert documents[1].raw_path(tmp_path).read_bytes() == b"%PDF elbow"
    assert len(asked) == 1  # both files are in the same archive


@pytest.mark.parametrize("optional", [True, False])
@pytest.mark.parametrize("answers", [False, True])
def test_only_an_optional_source_may_be_out_of_reach(tmp_path, optional, answers):
    def answer(request):
        asked.append(request.url)
        if answers:
            return httpx.Response(200, content=b"<html>Not available in your country")
        raise httpx.ConnectTimeout("no answer", request=request)

    document = SourceDocument(policy("rules", DocKind.PA_LIST), optional=optional)
    second = SourceDocument(policy("packages", DocKind.PA_LIST), optional=optional)
    lock, log, asked = tmp_path / "lock.json", [], []
    # What was locked before stays locked.
    lock.write_text(json.dumps({document.key: {"sha256": "abc"}}), encoding="utf-8")

    def fetch():
        client = httpx.Client(transport=httpx.MockTransport(answer))
        documents = Manifest({}, [document, second])
        return fetch_corpus(documents, tmp_path, lock, client=client, log=log.append)

    if optional:
        assert fetch() == []
        assert [line.split()[0] for line in log] == ["fetch", "skip", "skip"]
        assert len(asked) == 1  # nobody waits twice for a site that does not answer
        assert read_lock(lock) == {document.key: {"sha256": "abc"}}
    else:
        with pytest.raises(WrongContentError if answers else httpx.ConnectTimeout):
            fetch()
