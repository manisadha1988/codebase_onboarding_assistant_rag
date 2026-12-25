import json
from pathlib import Path

import pytest

from codebase_rag.cli import main
from codebase_rag.container import Container
from codebase_rag.sources import GitHubRepoSpec, GitHubSource
from tests.support import FAQ_FILE, GOLDEN_FILE, SAMPLE_REPO

pytestmark = pytest.mark.integration


@pytest.fixture
def cli_config(tmp_path: Path) -> Path:
    config = tmp_path / "settings.toml"
    config.write_text(
        "\n".join(
            [
                "[storage]",
                f'sqlite_path = "{(tmp_path / "cli.db").as_posix()}"',
                "[faq]",
                f'seed_file = "{FAQ_FILE.as_posix()}"',
                "[embeddings]",
                "dimensions = 256",
                "[evals]",
                f'report_dir = "{(tmp_path / "reports").as_posix()}"',
                "[app]",
                "log_json = false",
                'log_level = "WARNING"',
            ]
        ),
        encoding="utf-8",
    )
    return config


def test_cli_ingest_ask_repos_flow(cli_config: Path, capsys):
    assert main(["--config", str(cli_config), "ingest", "--local", str(SAMPLE_REPO)]) == 0
    ingest_out = capsys.readouterr().out
    assert '"files_indexed"' in ingest_out

    assert (
        main(
            [
                "--config",
                str(cli_config),
                "ask",
                "--repo",
                "local/sample_repo",
                "Which code writes invoice rows to the database?",
            ]
        )
        == 0
    )
    ask_out = capsys.readouterr().out
    assert "app/repositories/invoice_repo.py" in ask_out
    assert "intent=code_question" in ask_out

    assert main(["--config", str(cli_config), "repos"]) == 0
    assert "local/sample_repo" in capsys.readouterr().out


def test_cli_eval_enforce_passes_on_golden_set(cli_config: Path, capsys):
    rc = main(
        [
            "--config",
            str(cli_config),
            "eval",
            "--dataset",
            str(GOLDEN_FILE),
            "--enforce",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert '"intent_accuracy": 1.0' in out
    assert "report written to" in out


def test_cli_reports_config_errors_with_nonzero_exit(tmp_path: Path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[llm]\nprovider = 'nonsense'\n", encoding="utf-8")
    assert main(["--config", str(bad), "repos"]) == 1
    assert "error [config_error]" in capsys.readouterr().err


def test_cli_ask_for_unknown_repo_is_an_error(cli_config: Path, capsys):
    assert main(["--config", str(cli_config), "ask", "--repo", "x/y", "Where is billing?"]) == 1
    assert "repo_not_indexed" in capsys.readouterr().err


def test_container_builds_a_github_source_from_a_spec(container: Container):
    source = container.build_github_source(GitHubRepoSpec("octo", "demo", "v1"))
    assert isinstance(source, GitHubSource)
    assert source.repo_id == "octo/demo"


def test_seed_faqs_command_reports_count(cli_config: Path, capsys):
    assert main(["--config", str(cli_config), "seed-faqs"]) == 0
    assert "seeded" in capsys.readouterr().out


def test_eval_report_is_valid_json(cli_config: Path, tmp_path: Path, capsys):
    main(["--config", str(cli_config), "eval", "--dataset", str(GOLDEN_FILE)])
    report_dir = tmp_path / "reports"
    report = json.loads(next(report_dir.glob("eval-*.json")).read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["summary"]["cases"] == len(report["cases"])
