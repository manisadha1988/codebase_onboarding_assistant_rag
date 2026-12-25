"""Command-line interface.

python -m codebase_rag serve
python -m codebase_rag ingest --local examples/sample_repo
python -m codebase_rag ingest --repo octocat/Hello-World
python -m codebase_rag ask --repo local/sample_repo "How is proration calculated?"
python -m codebase_rag eval --enforce
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

from codebase_rag.config import Settings, load_settings
from codebase_rag.container import Container, build_container
from codebase_rag.errors import ConfigError, RagError
from codebase_rag.logging_setup import configure_logging
from codebase_rag.sources import parse_github_repo


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config)
        configure_logging(settings.app.log_level, settings.app.log_json)
        return _dispatch(args, settings)
    except RagError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1


def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    if args.command == "serve":
        return _serve(args, settings)

    container = build_container(settings)
    try:
        if args.command == "ingest":
            return _ingest(args, container)
        if args.command == "ask":
            return _ask(args, container)
        if args.command == "eval":
            return _eval(args, container)
        if args.command == "repos":
            return _repos(container)
        if args.command == "seed-faqs":
            count = container.faq_store.seed_from_file(settings.faq.seed_file)
            print(f"seeded {count} FAQ entries from {settings.faq.seed_file}")
            return 0
        raise ConfigError(f"unknown command {args.command}")
    finally:
        container.close()


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from codebase_rag.api.app import build_app

    container = build_container(settings)
    app = build_app(container)
    host = args.host or settings.server.host
    port = args.port or settings.server.port
    print(f"serving on http://{host}:{port}  (docs: /health, /metrics)")
    uvicorn.run(app, host=host, port=port, log_level=settings.app.log_level.lower())
    return 0


def _ingest(args: argparse.Namespace, container: Container) -> int:
    if args.local:
        source = container.build_local_source(args.local)
    else:
        spec = parse_github_repo(args.repo, ref=args.ref)
        source = container.build_github_source(spec)
    stats = container.ingestion.run(source)
    print(json.dumps(stats.to_dict(), indent=2))
    return 0 if not stats.errors else 2


def _ask(args: argparse.Namespace, container: Container) -> int:
    answer = container.orchestrator.answer(
        question=args.question,
        repo_id=args.repo,
        request_id=uuid.uuid4().hex[:12],
        faq_id=args.faq_id,
    )
    print(answer.answer)
    print()
    print(
        f"intent={answer.intent.value} agent={answer.agent} grounded={answer.grounded} "
        f"latency_ms={answer.latency_ms}"
    )
    for source in answer.sources:
        print(f"  [{source.sid}] {source.path}:{source.start_line}-{source.end_line} (score {source.score})")
    if answer.warnings:
        print(f"warnings: {', '.join(answer.warnings)}")
    return 0


def _eval(args: argparse.Namespace, container: Container) -> int:
    from codebase_rag.evals import EvalRunner, load_dataset, write_report

    dataset_path = args.dataset or container.settings.evals.dataset
    dataset = load_dataset(dataset_path)
    repo_path = Path(dataset.repo.path)
    source = container.build_local_source(str(repo_path))
    container.ingestion.run(source)

    runner = EvalRunner(container.orchestrator, container.settings.evals)
    report = runner.run(dataset, repo_id=source.repo_id)
    report_path = write_report(report, container.settings.evals.report_dir)

    print(json.dumps(report.summary, indent=2))
    print(f"report written to {report_path}")
    for failure in report.failures:
        print(f"FAILED threshold: {failure}", file=sys.stderr)
    if args.enforce and not report.passed:
        return 1
    return 0


def _repos(container: Container) -> int:
    repos = container.chunk_store.list_repos()
    if not repos:
        print("no repositories indexed yet")
    for repo in repos:
        print(f"{repo.repo_id}\tfiles={repo.file_count}\tchunks={repo.chunk_count}\tv{repo.version}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codebase-rag", description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="path to settings TOML (default: config/settings.toml)")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API and chat UI")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)

    ingest = sub.add_parser("ingest", help="index a repository")
    source = ingest.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="GitHub repo: owner/name or URL")
    source.add_argument("--local", help="path to a local checkout")
    ingest.add_argument("--ref", help="branch, tag or commit (GitHub only)")

    ask = sub.add_parser("ask", help="ask a question from the terminal")
    ask.add_argument("question")
    ask.add_argument("--repo", required=True, help="indexed repo id, e.g. local/sample_repo")
    ask.add_argument("--faq-id", help="answer from a preloaded FAQ id")

    evaluate = sub.add_parser("eval", help="run the golden dataset and score the pipeline")
    evaluate.add_argument("--dataset", help="path to eval dataset JSON")
    evaluate.add_argument("--enforce", action="store_true", help="exit non-zero if any threshold fails (CI)")

    sub.add_parser("repos", help="list indexed repositories")
    sub.add_parser("seed-faqs", help="(re)load FAQs from the seed file")
    return parser
