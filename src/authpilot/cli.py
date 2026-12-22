"""Command line entry point: `authpilot --help`."""

import sys
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from authpilot.config import get_settings
from authpilot.schemas import LineOfBusiness, PARequest

app = typer.Typer(no_args_is_help=True, add_completion=False)
patients_app = typer.Typer(no_args_is_help=True, help="Create and load synthetic patients.")
app.add_typer(patients_app, name="patients")

GOLDEN_CASES = Path("evals/golden/cases.yaml")
GOLDEN_PATIENTS = Path("evals/golden/patients.yaml")
BASELINES = Path("evals/baselines")


@app.callback(help=__doc__)
def use_utf8():
    # Redirected output on Windows defaults to cp1252, which cannot encode policy bullets.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")


class Layer(StrEnum):
    RETRIEVAL = "retrieval"
    ANSWER = "answer"


@app.command()
def fetch(force: Annotated[bool, typer.Option(help="Download again to detect changes.")] = False):
    """Download the policies in the manifest."""
    from authpilot.ingest.fetch import fetch_corpus
    from authpilot.ingest.manifest import load_manifest

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    changed = fetch_corpus(manifest, settings.raw_dir, settings.lock_path, force=force)
    typer.echo(f"{len(manifest.documents)} policy versions ready in {settings.raw_dir}")
    if changed:
        typer.echo("These sources changed since they were locked. Review the golden labels:")
        for key in changed:
            typer.echo(f"  {key}")
        raise typer.Exit(1)


@app.command()
def index():
    """Parse, chunk, embed and store the policies."""
    from authpilot.ingest.manifest import load_manifest
    from authpilot.ingest.pipeline import index_corpus
    from authpilot.retrieval.factory import open_index

    settings = get_settings()
    report = index_corpus(
        load_manifest(settings.manifest_path), settings.raw_dir, open_index(settings), typer.echo
    )
    typer.echo(
        f"{report.documents} documents, {report.chunks} chunks: "
        f"{report.embedded} embedded, {report.deleted} removed"
    )


@app.command()
def check(
    code: Annotated[str, typer.Argument(help="CPT or HCPCS code")],
    procedure: Annotated[str, typer.Argument(help="Plain-language procedure name")],
    patient: Annotated[str | None, typer.Option(help="Patient number, such as 1042")] = None,
    payer: str = "uhc",
    lob: LineOfBusiness = LineOfBusiness.COMMERCIAL,
    on: Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"], help="Service date")] = None,
    site: Annotated[str | None, typer.Option(help="Site of service")] = None,
    state: str | None = None,
    search_only: Annotated[bool, typer.Option(help="Show excerpts without the model.")] = False,
):
    """Check one request."""
    from authpilot.fhir.record import PatientNotFoundError
    from authpilot.rag.llm import LLMNotConfiguredError, LLMOutputError
    from authpilot.services import build_rag

    request = PARequest(
        payer=payer,
        lob=lob,
        code=code,
        procedure=procedure,
        patient_id=patient,
        date_of_service=on.date() if on else date.today(),
        site_of_service=site,
        state=state,
    )
    rag = build_rag(get_settings())
    if search_only:
        for item in rag.retrieve(request):
            chunk = item.chunk
            typer.echo(
                f"\n[{item.score:.3f}] {chunk.policy.title}, {chunk.policy.version}, "
                f"{chunk.locator}\n{chunk.text[:400]}"
            )
        return
    try:
        typer.echo(rag.check(request).model_dump_json(indent=2))
    except PatientNotFoundError as error:
        typer.echo(f"No patient {error}. Run `authpilot patients build` first.", err=True)
        raise typer.Exit(1) from error
    except (LLMNotConfiguredError, LLMOutputError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


@app.command("eval")
def evaluate(
    layer: Annotated[Layer, typer.Option(help="What to score. `answer` calls the model.")] = (
        Layer.RETRIEVAL
    ),
    filter_in_force: Annotated[
        bool, typer.Option("--filter/--no-filter", help="Filter by payer and date.")
    ] = True,
    output: Annotated[Path | None, typer.Option(help="Report path")] = None,
):
    """Score the golden set and write a JSON report."""
    from dataclasses import replace

    from authpilot.evals.dataset import load_cases
    from authpilot.evals.run import run_answers, run_retrieval, write_report
    from authpilot.rag.llm import LLMNotConfiguredError
    from authpilot.retrieval.embed import FastEmbedEmbedder
    from authpilot.services import build_rag

    settings = get_settings()
    cases = load_cases(GOLDEN_CASES)
    rag = replace(build_rag(settings), filter_in_force=filter_in_force)
    if not rag.index.count():
        typer.echo("The index is empty. Run `authpilot fetch` and `authpilot index`.", err=True)
        raise typer.Exit(1)
    if layer is Layer.ANSWER:
        embedder = FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir)
        try:
            section = run_answers(cases, rag, embedder, typer.echo)
        except LLMNotConfiguredError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error
    else:
        section = run_retrieval(cases, rag)

    name = f"dense{'-filtered' if filter_in_force else ''}-{layer}"
    path = output or Path("evals/results") / f"{name}.json"
    write_report(
        path,
        {layer.value: section},
        config={
            "pipeline": "baseline",
            "embedding_model": settings.embedding_model,
            "filter_in_force": filter_in_force,
            "top_k": settings.top_k,
            "llm": settings.llm_model if layer is Layer.ANSWER else None,
        },
        cases_path=GOLDEN_CASES,
        lock_path=settings.lock_path,
    )
    typer.echo(f"\n{name}")
    for metric, result in section["summary"].items():
        interval = result.get("ci95")
        suffix = f"  95% CI {interval[0]:.2f} to {interval[1]:.2f}" if interval else ""
        typer.echo(f"  {metric:<24}{result['value']!s:>8}{suffix}")
    typer.echo(f"\nReport: {path}")


@app.command("accept")
def accept_baseline(
    report: Path,
    name: Annotated[str | None, typer.Option(help="File name without .json")] = None,
):
    """Save an eval report to evals/baselines, without the policy text that answers quote."""
    import json

    from authpilot.evals.run import without_generated_text

    path = BASELINES / f"{name or report.stem}.json"
    cleaned = without_generated_text(json.loads(report.read_text(encoding="utf-8")))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Baseline: {path}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("authpilot.api:create_app", factory=True, host=host, port=port)


@patients_app.command("build")
def build_patients():
    """Write FHIR bundles for the golden-set patients."""
    from authpilot.fhir.scenarios import write_patient_bundles

    folder = get_settings().patients_dir / "golden"
    count = write_patient_bundles(GOLDEN_PATIENTS, folder)
    typer.echo(f"{count} patients written to {folder}")


@patients_app.command("synthea")
def synthea_patients(count: int = 20, seed: int = 72148, state: str = "Ohio"):
    """Generate background patients with Synthea (downloads a 200 MB tool on first use)."""
    from authpilot.fhir.synthea import generate

    settings = get_settings()
    total = generate(settings.patients_dir, settings.data_dir / "tools", count, seed, state)
    typer.echo(f"{total} Synthea patients in {settings.patients_dir / 'synthea'}")


@patients_app.command("load")
def load_patients():
    """Send every patient bundle to the FHIR server."""
    from authpilot.fhir.record import load_bundles

    settings = get_settings()
    if not settings.fhir_base_url:
        typer.echo("Set AUTHPILOT_FHIR_BASE_URL first.", err=True)
        raise typer.Exit(1)
    count = load_bundles(settings.patients_dir, settings.fhir_base_url)
    typer.echo(f"{count} bundles loaded into {settings.fhir_base_url}")


if __name__ == "__main__":
    app()
