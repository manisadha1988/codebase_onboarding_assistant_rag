import hashlib
import os
from pathlib import Path

import pytest

from codebase_rag.config import IngestionSettings
from codebase_rag.errors import SourceError
from codebase_rag.sources import FileFilter, FileRef, LocalSource, parse_github_repo


@pytest.fixture
def file_filter() -> FileFilter:
    return FileFilter.from_settings(IngestionSettings())


def test_supported_source_file_is_accepted(file_filter):
    assert file_filter.skip_reason(FileRef("app/main.py", "x", 100)) is None


def test_dockerfile_is_accepted_by_filename(file_filter):
    assert file_filter.skip_reason(FileRef("deploy/Dockerfile", "x", 100)) is None


def test_excluded_directories_are_skipped_at_any_depth(file_filter):
    assert file_filter.skip_reason(FileRef("web/node_modules/pkg/index.js", "x", 10)) == "excluded_dir"
    assert file_filter.skip_reason(FileRef("a/b/vendor/x.py", "x", 10)) == "excluded_dir"


def test_unsupported_extension_is_skipped(file_filter):
    assert file_filter.skip_reason(FileRef("logo.png", "x", 10)) == "unsupported_type"


def test_glob_exclusion_applies(file_filter):
    assert file_filter.skip_reason(FileRef("static/app.min.js", "x", 10)) == "excluded_glob"


def test_oversized_files_are_skipped(file_filter):
    too_big = IngestionSettings().max_file_bytes + 1
    assert file_filter.skip_reason(FileRef("big.py", "x", too_big)) == "too_large"


def test_local_source_lists_files_with_git_compatible_shas(tmp_path: Path):
    (tmp_path / "a.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("# B\n", encoding="utf-8")
    refs = {r.path: r for r in LocalSource(tmp_path).list_files()}
    assert set(refs) == {"a.py", "sub/b.md"}

    content = b"print('hi')\n"
    expected = hashlib.sha1(b"blob %d\x00" % len(content) + content).hexdigest()
    assert refs["a.py"].sha == expected  # same identity as `git hash-object`


def test_local_source_prunes_excluded_directories(tmp_path: Path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("x", encoding="utf-8")
    (tmp_path / "keep.py").write_text("x", encoding="utf-8")
    paths = {r.path for r in LocalSource(tmp_path, prune_dirs=["node_modules"]).list_files()}
    assert paths == {"keep.py"}


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_local_source_ignores_symlinks_and_refuses_escapes(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    (repo / "link.txt").symlink_to(secret)
    (repo / "real.py").write_text("x = 1", encoding="utf-8")

    source = LocalSource(repo)
    assert {r.path for r in source.list_files()} == {"real.py"}
    with pytest.raises(SourceError, match="escapes"):
        source.read_file(FileRef("../secret.txt", "x", 1))


def test_local_source_rejects_non_directory(tmp_path: Path):
    with pytest.raises(SourceError):
        LocalSource(tmp_path / "missing")


@pytest.mark.parametrize(
    ("value", "owner", "name", "ref"),
    [
        ("octocat/Hello-World", "octocat", "Hello-World", None),
        ("https://github.com/octocat/Hello-World", "octocat", "Hello-World", None),
        ("https://github.com/octocat/Hello-World.git", "octocat", "Hello-World", None),
        ("https://github.com/octocat/Hello-World/tree/feature/x", "octocat", "Hello-World", "feature/x"),
    ],
)
def test_parse_github_repo_accepts_common_forms(value, owner, name, ref):
    spec = parse_github_repo(value)
    assert (spec.owner, spec.name, spec.ref) == (owner, name, ref)
    assert spec.repo_id == f"{owner}/{name}"


def test_explicit_ref_overrides_url_ref():
    assert parse_github_repo("octo/demo", ref="v2").ref == "v2"


@pytest.mark.parametrize("value", ["", "just-one-part", "a/b/c/d", "bad name/x", "../../etc"])
def test_parse_github_repo_rejects_garbage(value):
    with pytest.raises(ValueError):
        parse_github_repo(value)


def test_parse_github_repo_rejects_unsafe_ref():
    with pytest.raises(ValueError, match="invalid git ref"):
        parse_github_repo("octo/demo", ref="main;rm -rf /")


def test_large_files_are_identified_without_being_read(tmp_path: Path):
    (tmp_path / "huge.log").write_text("x" * 5000, encoding="utf-8")
    refs = {r.path: r for r in LocalSource(tmp_path, max_hash_bytes=100).list_files()}
    assert refs["huge.log"].sha.startswith("large:5000:")
    assert refs["huge.log"].size == 5000
