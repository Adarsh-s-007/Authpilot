"""Generate background patients with Synthea. Needs Java 17 or later."""

import shutil
import subprocess
from pathlib import Path

import httpx

VERSION = "v4.0.0"
JAR_URL = (
    "https://github.com/synthetichealth/synthea/releases/download/"
    f"{VERSION}/synthea-with-dependencies.jar"
)


def generate(folder: Path, tools_dir: Path, count: int, seed: int, state: str) -> int:
    """Write FHIR R4 bundles to `folder` and return how many patients it now holds.

    The same seed gives the same patients.
    """
    java = shutil.which("java")
    if java is None:
        raise RuntimeError("Synthea needs Java 17 or later on the PATH.")
    jar = tools_dir / f"synthea-{VERSION}.jar"
    if not jar.exists():
        _download(JAR_URL, jar)
    output = folder / "synthea"
    subprocess.run(
        [
            java,
            "-Xmx1g",
            "-jar",
            str(jar.resolve()),
            *("-p", str(count)),
            *("-s", str(seed)),
            *("-cs", str(seed)),
            *("-r", "20261201"),
            "--exporter.fhir.export=true",
            "--exporter.years_of_history=3",
            f"--exporter.baseDirectory={output.resolve()}",
            state,
        ],
        check=True,
        # Synthea writes extra folders to its working directory.
        cwd=tools_dir,
    )
    return sum(
        not path.name.startswith(("hospital", "practitioner"))
        for path in (output / "fhir").glob("*.json")
    )


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Rename at the end so that an interrupted download is never mistaken for a complete one.
    partial = path.with_suffix(".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for block in response.iter_bytes():
                file.write(block)
    partial.replace(path)
