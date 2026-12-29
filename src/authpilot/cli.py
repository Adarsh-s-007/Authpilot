"""Command line entry point: `authpilot --help`."""

import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from authpilot.config import Chunking, Settings, get_settings
from authpilot.schemas import LineOfBusiness, PARequest

app = typer.Typer(no_args_is_help=True, add_completion=False)
patients_app = typer.Typer(no_args_is_help=True, help="Create and load synthetic patients.")
users_app = typer.Typer(no_args_is_help=True, help="Give people access keys for the API.")
gate_app = typer.Typer(no_args_is_help=True, help="Check that a change makes no answer worse.")
app.add_typer(patients_app, name="patients")
app.add_typer(gate_app, name="gate")
app.add_typer(users_app, name="users")

GOLDEN_CASES = {
    "dev": Path("evals/golden/cases.yaml"),
    "heldout": Path("evals/golden/cases-heldout.yaml"),
    "cigna": Path("evals/golden/cases-cigna.yaml"),
    "pmjay": Path("evals/golden/cases-pmjay.yaml"),
}
GOLDEN_FORMS = Path("evals/golden/cashless.yaml")
GOLDEN_PATIENTS = Path("evals/golden/patients.yaml")
BASELINES = Path("evals/baselines")
SAVED_CALLS = Path("data/bench/calls.jsonl")


@app.callback(help=__doc__)
def use_utf8():
    # Redirected output on Windows defaults to cp1252, which cannot encode policy bullets.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")


class Layer(StrEnum):
    RETRIEVAL = "retrieval"
    ANSWER = "answer"
    WORDING = "wording"
    CASHLESS = "cashless"


class Pipeline(StrEnum):
    AGENT = "agent"
    SINGLE = "single"


class Split(StrEnum):
    DEV = "dev"
    HELDOUT = "heldout"
    CIGNA = "cigna"
    PMJAY = "pmjay"
    ALL = "all"

    @property
    def files(self) -> list[Path]:
        return list(GOLDEN_CASES.values()) if self is Split.ALL else [GOLDEN_CASES[self.value]]


SplitOption = Annotated[
    Split, typer.Option(help="Tune on `dev`. Report on `heldout`, and never tune on it.")
]


@app.command()
def fetch(force: Annotated[bool, typer.Option(help="Download again to detect changes.")] = False):
    """Download the policies in the manifest and the public HCPCS code names."""
    from authpilot.codes import fetch_hcpcs
    from authpilot.ingest.fetch import fetch_corpus
    from authpilot.ingest.manifest import load_manifest

    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    changed = fetch_corpus(manifest, settings.raw_dir, settings.lock_path, force=force)
    ready = [doc for doc in manifest.documents if doc.raw_path(settings.raw_dir).exists()]
    typer.echo(f"{len(ready)} policy versions ready in {settings.raw_dir}")
    if force or not settings.hcpcs_path.exists():
        count = fetch_hcpcs(settings.hcpcs_url, settings.hcpcs_path)
        typer.echo(f"{count} HCPCS code names in {settings.hcpcs_path}")
    if changed:
        typer.echo("These sources changed since they were locked. Review the golden labels:")
        for key in changed:
            typer.echo(f"  {key}")
        raise typer.Exit(1)


@app.command()
def parse():
    """Parse new or changed policies with Docling. Needs the `ingest` extra."""
    from authpilot.ingest.manifest import load_manifest
    from authpilot.ingest.pipeline import parse_corpus

    settings = get_settings()
    parse_corpus(load_manifest(settings.manifest_path), settings, typer.echo)


@app.command()
def index(
    chunking: Annotated[
        Chunking, typer.Option(help="`windows` is the Phase 1 baseline, for the ablation table.")
    ] = Chunking.SECTIONS,
):
    """Chunk, embed and store the policies, parsing any that are new."""
    import time
    from datetime import UTC, datetime

    from authpilot.ingest.manifest import load_manifest
    from authpilot.ingest.pipeline import index_corpus
    from authpilot.ops.audit import AuditLog, IndexRun
    from authpilot.ops.database import open_database
    from authpilot.retrieval.factory import open_index

    settings = get_settings()
    log = AuditLog(open_database(settings.audit_url))
    started = time.perf_counter()

    def finish(**outcome) -> float:
        seconds = round(time.perf_counter() - started, 1)
        log.record_index_run(IndexRun(at=datetime.now(UTC), seconds=seconds, **outcome))
        return seconds

    try:
        report = index_corpus(
            load_manifest(settings.manifest_path),
            settings,
            open_index(settings, chunking),
            chunking,
            typer.echo,
        )
    except Exception as error:
        finish(error=f"{type(error).__name__}: {error}")  # raises an alert
        raise
    seconds = finish(**vars(report))
    typer.echo(
        f"{report.documents} documents, {report.chunks} chunks in {seconds} s: "
        f"{report.embedded} embedded, {report.reused} reused, {report.deleted} removed"
    )


@app.command()
def check(
    procedure: Annotated[str, typer.Argument(help="Plain-language procedure name")],
    code: Annotated[
        str | None, typer.Option(help="CPT or HCPCS code. Common procedures work without it.")
    ] = None,
    patient: Annotated[str | None, typer.Option(help="Patient number, such as 1042")] = None,
    payer: str = "uhc",
    lob: LineOfBusiness = LineOfBusiness.COMMERCIAL,
    on: Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"], help="Service date")] = None,
    site: Annotated[str | None, typer.Option(help="Site of service")] = None,
    state: str | None = None,
    search_only: Annotated[bool, typer.Option(help="Show excerpts without the model.")] = False,
):
    """Check one request whose parts are known, and print the answer as JSON."""
    from authpilot.services import build_agent, build_rag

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
    with _readable_errors():
        if not search_only:
            typer.echo(build_agent(get_settings()).check(request).model_dump_json(indent=2))
            return
        found = build_rag(get_settings()).retrieve(request)
    for fact in found.facts:
        typer.echo(f"- {fact}")
    for item in found.results:
        chunk = item.chunk
        typer.echo(
            f"\n[{item.score:.3f}] {chunk.policy.title}, {chunk.policy.version}, "
            f"{chunk.locator}\n{chunk.text[:400]}"
        )


@app.command("request")
def draft_from_text(
    text: Annotated[
        str,
        typer.Argument(
            help='Such as "Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare"'
        ),
    ],
    output: Annotated[Path | None, typer.Option(help="Folder for the draft")] = None,
):
    """Check a request written as a sentence and draft it for review. Never submits anything."""
    import asyncio
    import json

    from authpilot.services import build_agent, build_desk

    settings = get_settings()
    with _readable_errors():
        result = asyncio.run(build_agent(settings).run(text))
    if result.question:
        typer.echo(result.question)
        raise typer.Exit(2)
    if picked := result.picked:
        form = build_desk(settings).fill(picked)
        folder = output or settings.drafts_dir / f"{picked.request.patient_id}-cashless"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cashless-form.md").write_text(form.to_text(), encoding="utf-8")
        typer.echo(form.to_text())
        if form.left_out:
            typer.echo(f"In the chart, but not on the form: {'; '.join(form.left_out)}\n")
        typer.echo(f"Form saved in {folder}. Nothing was submitted.")
        return
    check = result.check
    if not result.draft:
        typer.echo(f"{check.requirement.status}: {check.requirement.rationale}")
        for item in check.criteria:
            typer.echo(f"- {item.verdict}: {item.criterion}\n  {item.rationale}")
        for warning in check.warnings:
            typer.echo(f"Check: {warning}")
        typer.echo("\nNo request was drafted.")
        return
    request = check.request
    name = f"{request.patient_id or 'no-patient'}-{request.code}-{request.date_of_service}"
    folder = output or settings.drafts_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.md").write_text(result.draft.packet, encoding="utf-8")
    bundle = json.dumps(result.draft.bundle, indent=2, ensure_ascii=False)
    (folder / "claim-bundle.json").write_text(bundle + "\n", encoding="utf-8")
    typer.echo(f"{result.draft.packet}\nDraft saved in {folder}. Nothing was submitted.")


@app.command("mcp")
def run_mcp_server(
    name: Annotated[
        str, typer.Argument(help="fhir, policy-search, code-lookup or request-drafter")
    ],
):
    """Run one of the agent's MCP servers over stdio, for another MCP client."""
    from authpilot.services import build_server

    try:
        server = build_server(name, get_settings())
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    server.run()


@contextmanager
def _readable_errors():
    from authpilot.codes import UnknownProcedureError
    from authpilot.fhir.record import PatientNotFoundError
    from authpilot.rag.llm import LLMNotConfiguredError, LLMOutputError, LLMUnavailableError

    try:
        yield
    except PatientNotFoundError as error:
        typer.echo(
            f"No patient, or more than one, has the number {error}. "
            "If there are no patients yet, run `authpilot patients build`.",
            err=True,
        )
        raise typer.Exit(1) from error
    except (
        LLMNotConfiguredError,
        LLMOutputError,
        LLMUnavailableError,
        UnknownProcedureError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


@app.command("eval")
def evaluate(
    layer: Annotated[
        Layer,
        typer.Option(
            help="What to score: the search, full `answer`s, how requests written in words are "
            "read (`wording`), or the `cashless` form for India. All but the first call the model."
        ),
    ] = Layer.RETRIEVAL,
    split: SplitOption = Split.DEV,
    pipeline: Annotated[
        Pipeline, typer.Option(help="`single` is Phase 2: one model call for the whole answer.")
    ] = Pipeline.AGENT,
    output: Annotated[Path | None, typer.Option(help="Report path")] = None,
):
    """Score golden cases and write a JSON report."""
    from authpilot.evals.dataset import load_anchors
    from authpilot.evals.run import run_answers, run_retrieval, write_report
    from authpilot.evals.wording import load_messages, run_wording
    from authpilot.rag.llm import LLMNotConfiguredError, LLMUnavailableError
    from authpilot.retrieval.embed import FastEmbedEmbedder
    from authpilot.services import build_agent

    settings = get_settings()
    if layer is Layer.CASHLESS:
        return _score_forms(settings, output or Path("evals/results/cashless.json"))
    cases, rag, chunks = _open_eval(split)
    config = _eval_config(settings, split)
    name = f"{layer}-{split}"
    if layer is Layer.WORDING:
        config |= {"llm": settings.llm_model}
        try:
            reader = build_agent(settings, rag.retriever).read
            section = run_wording(cases, load_messages(), reader, typer.echo)
        except (LLMNotConfiguredError, LLMUnavailableError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error
    elif layer is Layer.ANSWER:
        embedder = FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir)
        checker = rag if pipeline is Pipeline.SINGLE else build_agent(settings, rag.retriever)
        config |= {"llm": settings.llm_model, "pipeline": pipeline.value}
        name += f"-{pipeline}"
        try:
            section = run_answers(cases, checker, embedder, load_anchors(), chunks, typer.echo)
        except (LLMNotConfiguredError, LLMUnavailableError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error
    else:
        section = run_retrieval(cases, rag)

    path = output or Path("evals/results") / f"{name}.json"
    write_report(
        path,
        {layer.value: section},
        config=config,
        case_files=split.files,
        lock_path=settings.lock_path,
    )
    _show_summary(name, section["summary"], path)


def _show_summary(name: str, summary: dict, path: Path) -> None:
    typer.echo(f"\n{name}")
    for metric, result in summary.items():
        interval = result.get("ci95")
        suffix = f"  95% CI {interval[0]:.2f} to {interval[1]:.2f}" if interval else ""
        typer.echo(f"  {metric:<24}{result['value']!s:>8}{suffix}")
    typer.echo(f"\nReport: {path}")


def _score_forms(settings: Settings, path: Path) -> None:
    from authpilot.evals.cashless import load_cashless_cases, run_cashless
    from authpilot.evals.run import write_report
    from authpilot.services import build_desk, build_model, build_records

    cases = load_cashless_cases(GOLDEN_FORMS)
    with _readable_errors():
        section = run_cashless(
            cases, build_model(settings), build_records(settings), build_desk(settings), typer.echo
        )
    write_report(
        path,
        {"cashless": section},
        config={"llm": settings.llm_model},
        case_files=[GOLDEN_FORMS],
        lock_path=settings.lock_path,
    )
    _show_summary("cashless", section["summary"], path)


@app.command()
def ablate(
    layer: Annotated[
        Layer,
        typer.Option(help="`answer` compares simple RAG, better search and the agent."),
    ] = Layer.RETRIEVAL,
    split: SplitOption = Split.DEV,
    output: Annotated[Path | None, typer.Option(help="Report path")] = None,
    calls: Annotated[
        Path, typer.Option(help="Where model calls are saved, for `answer`")
    ] = SAVED_CALLS,
):
    """Measure what each stage adds to the search, or each step to full answers."""
    if layer is Layer.WORDING:
        raise typer.BadParameter("choose `retrieval` or `answer`")
    from authpilot.evals.ablation import run_ablation, to_markdown
    from authpilot.evals.run import write_report
    from authpilot.ingest.manifest import load_manifest
    from authpilot.ingest.pipeline import index_corpus
    from authpilot.retrieval.factory import open_index

    settings = get_settings()
    cases, rag, chunks = _open_eval(split)
    sections = rag.retriever.index
    # The embedded Qdrant allows one client at a time, so both indexes share it.
    windows = open_index(settings, Chunking.WINDOWS, sections.client)
    if not windows.count():
        typer.echo("Building the baseline index first.")
        index_corpus(
            load_manifest(settings.manifest_path), settings, windows, Chunking.WINDOWS, typer.echo
        )
    if layer is Layer.ANSWER:
        _compare_answers(cases, rag, windows, chunks, split, output, calls)
        return
    rows = run_ablation(
        cases, rag, {Chunking.SECTIONS: sections, Chunking.WINDOWS: windows}, typer.echo
    )
    path = output or Path("evals/results") / f"ablation-{split}.json"
    write_report(
        path,
        {"ablation": rows},
        config=_eval_config(settings, split),
        case_files=split.files,
        lock_path=settings.lock_path,
    )
    typer.echo(f"\n{to_markdown(rows)}\n\nReport: {path}")


def _compare_answers(cases, rag, windows, chunks, split: Split, output: Path | None, calls: Path):
    from authpilot.costs import load_costs
    from authpilot.evals.ablation import SIMPLE, answer_ladder
    from authpilot.evals.bench import Recorder, record, score
    from authpilot.evals.dataset import load_anchors
    from authpilot.evals.run import write_report
    from authpilot.rag.llm import LLMUnavailableError, OpenAICompatibleModel
    from authpilot.retrieval.store import Scope
    from authpilot.services import build_agent

    # Without a fixed temperature, two runs of the same code would differ.
    settings = get_settings().model_copy(update={"llm_temperature": 0})
    name = settings.bench_small_model
    model = Recorder(calls).model(name, OpenAICompatibleModel(settings, name))
    agent = build_agent(settings, rag.retriever, model)
    plans = answer_ladder(replace(rag, model=model), windows, agent)
    try:
        record(cases, plans, typer.echo)
    except LLMUnavailableError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    # Both indexes number their chunks in the same way, so each plan needs the texts of its own.
    own = {SIMPLE: {chunk.chunk_id: chunk for chunk in windows.find(Scope())}}
    embedder, anchors = rag.retriever.index.embedder, load_anchors()
    costs = load_costs(settings.costs_path)
    scores = {}
    for plan, checker in plans.items():
        texts = own.get(plan, chunks)
        scores |= score(cases, {plan: checker}, embedder, anchors, texts, costs, same_model=True)
    path = output or Path("evals/results") / f"ladder-{split}.json"
    write_report(
        path,
        {"plans": scores},
        config=_eval_config(settings, split) | {"llm": name},
        case_files=split.files,
        lock_path=settings.lock_path,
    )
    _print_plans(scores)
    typer.echo(f"\nReport: {path}")


def _print_plans(scores: dict):
    for name, result in scores.items():
        typer.echo(f"\n{name}")
        for metric, value in result["summary"].items():
            typer.echo(f"  {metric:<24}{value['value'] if isinstance(value, dict) else value}")


@app.command()
def bench(
    loaded: Annotated[
        str | None, typer.Option(help="The model that the server holds now. None: only score.")
    ] = None,
    split: SplitOption = Split.DEV,
    calls: Annotated[Path, typer.Option(help="Where model calls are saved")] = SAVED_CALLS,
):
    """Compare the small model, the large model and routing between them on full checks.

    Run it with one model loaded, swap the model, and run it again until no case is waiting.
    """
    from authpilot.costs import load_costs
    from authpilot.evals.bench import NotRecordedError, Recorder, record, score
    from authpilot.evals.dataset import load_anchors
    from authpilot.evals.run import write_report
    from authpilot.rag.llm import LLMUnavailableError, OpenAICompatibleModel
    from authpilot.retrieval.embed import FastEmbedEmbedder
    from authpilot.routing import RoutedModel, Tier, load_routes
    from authpilot.services import build_agent

    settings = get_settings()
    names = {Tier.SMALL: settings.bench_small_model, Tier.LARGE: settings.bench_large_model}
    if loaded and loaded not in names.values():
        raise typer.BadParameter(f"choose one of: {', '.join(names.values())}")
    cases, rag, chunks = _open_eval(split)
    cases = [case for case in cases if case.expected.criteria]
    recorder = Recorder(calls)
    models = {
        tier: recorder.model(
            name, OpenAICompatibleModel(settings, name) if name == loaded else None
        )
        for tier, name in names.items()
    }
    routed = RoutedModel(models, load_routes(settings.routing_path))
    plans = {
        name: build_agent(settings, rag.retriever, model)
        for name, model in {**models, "routed": routed}.items()
    }
    if loaded:
        try:
            waiting = record(cases, plans, typer.echo)
        except LLMUnavailableError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error
        for name, count in waiting.items():
            typer.echo(f"{count} checks wait for {name}. Load it and run this again.")
        if waiting:
            return
    embedder = FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir)
    costs = load_costs(settings.costs_path)
    try:
        plan_scores = score(cases, plans, embedder, load_anchors(), chunks, costs)
    except NotRecordedError as error:
        typer.echo(
            f"Some calls are not saved. Load {error.model} and name it with --loaded.", err=True
        )
        raise typer.Exit(1) from error
    path = Path("evals/results") / f"bench-{split}.json"
    write_report(
        path,
        {"plans": plan_scores},
        config=_eval_config(settings, split) | {"models": names},
        case_files=split.files,
        lock_path=settings.lock_path,
    )
    _print_plans(plan_scores)
    typer.echo(f"\nReport: {path}")


@gate_app.command("score")
def score_part(
    output: Annotated[Path, typer.Option(help="Report path")],
    calls: Annotated[Path, typer.Option(help="Where model calls are saved")],
    part: Annotated[str, typer.Option(help="1/8 is the first of eight parts of the cases")] = "1/1",
    replay: Annotated[
        bool, typer.Option(help="Use saved calls only. Exit code 3 means that one is missing.")
    ] = False,
):
    """Score development cases with this version of the code."""
    import json

    from authpilot.evals.bench import NotRecordedError, Recorder
    from authpilot.evals.dataset import load_anchors
    from authpilot.evals.gate import CrashesCount, GateConfig, Part
    from authpilot.evals.run import score_answers, score_retrieval, without_generated_text
    from authpilot.rag.llm import OpenAICompatibleModel
    from authpilot.retrieval.embed import FastEmbedEmbedder
    from authpilot.routing import RoutedModel, Tier, load_routes
    from authpilot.services import build_agent

    # Without a fixed temperature, two runs of the same code would differ.
    settings = get_settings().model_copy(update={"llm_temperature": 0})
    small, large = GateConfig.load(settings.gate_path).model.name, settings.bench_large_model
    chosen = Part.parse(part)
    cases, rag, chunks = _open_eval(Split.DEV)
    cases = chosen.pick(cases)
    recorder = Recorder(calls)
    live = None if replay else OpenAICompatibleModel(settings, small)
    models = {Tier.SMALL: recorder.model(small, live), Tier.LARGE: recorder.model(large)}
    agent = build_agent(
        settings, rag.retriever, RoutedModel(models, load_routes(settings.routing_path))
    )
    embedder = FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir)
    try:
        answers = score_answers(
            cases, CrashesCount(agent), embedder, load_anchors(), chunks, typer.echo
        )
    except NotRecordedError as error:
        if error.model == small:
            typer.echo("A question is new to the model.")
            raise typer.Exit(3) from error
        typer.echo(
            f"configs/routing.yaml sends a task to {large}, which is too big for the gate. "
            "Compare the models with `authpilot bench` instead.",
            err=True,
        )
        raise typer.Exit(1) from error
    report = {
        "part": [chosen.number, chosen.of],
        "asked": recorder.asked,
        "retrieval": {"cases": score_retrieval(cases, rag)},
        "answer": {"cases": answers},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(without_generated_text(report), indent=1) + "\n", encoding="utf-8")
    typer.echo(f"Report: {output}, {recorder.asked} new questions")


@gate_app.command("compare")
def compare_sides(
    after: Annotated[Path, typer.Option(help="Folder with the reports of the new version")],
    before: Annotated[
        Path | None, typer.Option(help="The same for the old version. Leave out if it has none.")
    ] = None,
    limits: Annotated[Path, typer.Option(help="Whose limits apply")] = Path("configs/gate.yaml"),
    report: Annotated[Path | None, typer.Option(help="Where to write the report")] = None,
    touched: Annotated[
        Path | None, typer.Option(help="A list of changed files that the gate is made of")
    ] = None,
):
    """Compare two versions. The exit code is 1 if the new one may not go in."""
    from authpilot.costs import load_costs
    from authpilot.evals.gate import (
        GateConfig,
        IncompleteError,
        Side,
        compare,
        is_blocked,
        to_markdown,
    )

    try:
        old, new = Side.read(before) if before else None, Side.read(after)
        checks = compare(old, new, GateConfig.load(limits).limits)
    except IncompleteError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    files = touched.read_text(encoding="utf-8").split() if touched else []
    text = to_markdown(checks, old, new, load_costs(get_settings().costs_path), files)
    if report:
        report.write_text(text, encoding="utf-8")
    typer.echo(text)
    if is_blocked(checks):
        raise typer.Exit(1)


def _open_eval(split: Split):
    """The cases, the pipeline, and every chunk of the index by ID."""
    from authpilot.evals.dataset import load_cases
    from authpilot.retrieval.store import Scope
    from authpilot.services import build_rag

    cases = [case for file in split.files for case in load_cases(file)]
    rag = build_rag(get_settings())
    if not rag.retriever.index.count():
        typer.echo("The index is empty. Run `authpilot fetch` and `authpilot index`.", err=True)
        raise typer.Exit(1)
    return cases, rag, {chunk.chunk_id: chunk for chunk in rag.retriever.index.find(Scope())}


def _eval_config(settings: Settings, split: Split) -> dict:
    return {
        "split": split.value,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "top_k": settings.top_k,
    }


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
    """Run the page for staff and the HTTP API behind it."""
    import uvicorn

    uvicorn.run("authpilot.api:create_app", factory=True, host=host, port=port)


@app.command("audit")
def show_audit(
    patient: Annotated[str | None, typer.Option(help="Patient number")] = None,
    user: Annotated[str | None, typer.Option(help="Who asked")] = None,
    policy: Annotated[
        str | None, typer.Option(help='An answer cites this policy, such as "uhc/spine-imaging"')
    ] = None,
    version: Annotated[str | None, typer.Option(help="And this version of it")] = None,
    since: Annotated[datetime | None, typer.Option(formats=["%Y-%m-%d"])] = None,
    limit: int = 20,
):
    """Show who asked what, which policy versions were cited, and what the answer was."""
    from authpilot.ops.audit import AuditLog
    from authpilot.ops.database import open_database

    log = AuditLog(open_database(get_settings().audit_url))
    found = log.find(
        patient_id=patient,
        user=user,
        doc_id=policy,
        version=version,
        since=since.date() if since else None,
        limit=limit,
    )
    for row in found:
        verdicts = ", ".join(item["verdict"] for item in row["criteria"])
        typer.echo(
            f"#{row['id']} {row['at']:%Y-%m-%d %H:%M} {row['user']} ({row['team']}) "
            f"{row['route']}: {row['outcome']}, {row['seconds']} s"
        )
        if row["code"]:
            typer.echo(
                f"   {row['payer']} {row['code']} on {row['date_of_service']}, "
                f"patient {row['patient_id'] or 'none'}: {row['requirement'] or 'no answer'}"
                + (f" [{verdicts}]" if verdicts else "")
            )
        for doc_id, cited in dict.fromkeys((c.doc_id, c.version) for c in row["cited"]):
            typer.echo(f"   cites {doc_id} {cited}")


@users_app.command("add")
def add_user(name: str, team: Annotated[str, typer.Option(help="Its budget applies")]):
    """Create an access key and show it once."""
    from authpilot.ops.access import AccessKeys, DuplicateUserError
    from authpilot.ops.database import open_database

    try:
        key = AccessKeys(open_database(get_settings().audit_url)).add(name, team)
    except DuplicateUserError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"The key of {name} is below. It is not stored, so save it now.")
    typer.echo(key)


@users_app.command("block")
def block_user(name: str):
    """Stop a key from working. The name stays in the audit log."""
    from authpilot.ops.access import AccessKeys
    from authpilot.ops.database import open_database

    if not AccessKeys(open_database(get_settings().audit_url)).block(name):
        typer.echo(f"There is no active user called {name!r}.", err=True)
        raise typer.Exit(1)
    typer.echo(f"The key of {name} no longer works.")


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
