import itertools

from codebase_rag.ingestion.chunker import chunk_text


def test_empty_and_blank_text_produce_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("\n\n   \n") == []


def test_small_file_is_a_single_chunk_with_correct_lines():
    chunks = chunk_text("a = 1\nb = 2\nc = 3", max_chars=100, overlap_lines=2)
    assert len(chunks) == 1
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 3)
    assert chunks[0].text == "a = 1\nb = 2\nc = 3"


def test_large_text_is_split_within_budget_and_covers_every_line():
    lines = [f"value_{i} = {i}" for i in range(200)]
    chunks = chunk_text("\n".join(lines), max_chars=200, overlap_lines=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    covered = {n for c in chunks for n in range(c.start_line, c.end_line + 1)}
    assert covered == set(range(1, 201))


def test_overlap_repeats_lines_between_adjacent_chunks():
    lines = [f"line {i:03d} padded to a predictable width" for i in range(60)]
    chunks = chunk_text("\n".join(lines), max_chars=300, overlap_lines=3)
    for previous, current in itertools.pairwise(chunks):
        assert current.start_line <= previous.end_line  # overlap present
        assert current.start_line > previous.start_line  # always makes progress


def test_prefers_splitting_at_a_definition_boundary():
    body = ["    x = 1"] * 12
    text = "\n".join(["def first():", *body, "", "def second():", *body])
    chunks = chunk_text(text, max_chars=260, overlap_lines=0)
    starts = [c.text.splitlines()[0] for c in chunks]
    assert "def second():" in starts or any(c.start_line > 1 and "def" in c.text for c in chunks)


def test_overlong_single_line_is_hard_split_and_keeps_its_line_number():
    text = "x" * 1000
    chunks = chunk_text(text, max_chars=300, overlap_lines=0)
    assert len(chunks) == 4
    assert all(c.start_line == 1 and c.end_line == 1 for c in chunks)
    assert "".join(c.text for c in chunks) == text


def test_invalid_arguments_raise():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("abc", overlap_lines=-1)
