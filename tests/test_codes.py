import io
import zipfile

import httpx
import pytest

from authpilot.codes import CodeBook, fetch_hcpcs, load_hcpcs
from authpilot.retrieval.rewrite import Glossary

GLOSSARY = Glossary(procedures={"72148": ["lumbar MRI"]})


def test_the_cms_file_is_read(tmp_path):
    def record(code, kind, text):
        return f"{code:<10}{kind}{text:<80}"

    lines = [
        record("E1390", "3", "Oxygen concentrator, single delivery port, capable of"),
        record("E1390", "4", "delivering 85 percent or greater"),
        record("AA", "7", "A modifier, not a code"),
    ]
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as archive:
        archive.writestr("HCPC2026_OCT_ANWEB_x.txt", "\n".join(lines))
        archive.writestr("readme.txt", "ignored")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body.getvalue()))
    )
    path = tmp_path / "codes" / "hcpcs.json"
    assert fetch_hcpcs("https://cms.example/hcpcs.zip", path, client) == 1
    [name] = load_hcpcs(path).values()
    assert name.endswith("capable of delivering 85 percent or greater")


@pytest.mark.parametrize(
    ("code", "system", "name"),
    [
        ("e0601", "HCPCS", "CPAP device"),
        ("72148", "CPT", "lumbar MRI"),
        ("99999", "CPT", None),
        ("0071T", "CPT", None),
    ],
)
def test_a_code_is_described_without_inventing_a_name(code, system, name):
    info = CodeBook(GLOSSARY, {"E0601": "CPAP device"}).describe(code)
    assert (info.code, info.system, info.name) == (code.upper(), system, name)


def test_text_that_is_not_a_code_and_missing_files(tmp_path):
    assert CodeBook(GLOSSARY).describe("hello") is None
    assert CodeBook(GLOSSARY).find("Lumbar  MRI").code == "72148"
    assert CodeBook(GLOSSARY).find("brain MRI") is None
    assert load_hcpcs(tmp_path / "none.json") == {}
