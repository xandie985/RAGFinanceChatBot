from __future__ import annotations

import random
from itertools import pairwise
from pathlib import Path

import pytest

from conftest import pdf_bytes
from finrag.evaluation.dataset import squash
from finrag.ingest import chunk_pages, load_chunks, read_pages, split_text, title_from_filename
from finrag.schema import Page


def random_document(seed: int) -> str:
    """Lines of very different lengths, including unbroken tokens and blank lines."""
    rng = random.Random(seed)
    lines = []
    for _ in range(rng.randint(1, 40)):
        words = ["x" * rng.choice([1, 3, 8, 30, 90]) for _ in range(rng.randint(0, 12))]
        lines.append(" ".join(words))
    return "\n".join(lines)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize(("size", "overlap"), [(2, 0), (10, 9), (50, 0), (50, 20), (200, 199)])
def test_no_chunk_exceeds_the_size(seed: int, size: int, overlap: int) -> None:
    chunks = split_text(random_document(seed), size, overlap)
    assert all(0 < len(chunk) <= size for chunk in chunks)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("size", [7, 40, 120])
def test_without_overlap_every_character_appears_once_in_order(seed: int, size: int) -> None:
    text = random_document(seed)
    assert squash("".join(split_text(text, size, 0))) == squash(text)


@pytest.mark.parametrize("seed", range(10))
def test_with_overlap_every_line_survives(seed: int) -> None:
    text = "\n".join(f"row {seed}-{i} value {i * 7}" for i in range(40))
    joined = "\n".join(split_text(text, 80, 40))
    assert all(line in joined for line in text.splitlines())


def test_neighbouring_chunks_share_whole_lines_within_the_overlap() -> None:
    lines = [f"line{i:02d}" for i in range(12)]
    chunks = [chunk.split("\n") for chunk in split_text("\n".join(lines), 30, 14)]
    assert len(chunks) > 2
    for left, right in pairwise(chunks):
        assert left[-2:] == right[:2]


def test_overlap_shrinks_so_a_long_next_line_still_fits() -> None:
    chunks = split_text("aaaa\nbbbb\n" + "c" * 17, 20, 15)
    assert chunks == ["aaaa\nbbbb", "c" * 17]


@pytest.mark.parametrize("line", ["word " * 100, "y" * 500, "a " + "b" * 99])
def test_line_longer_than_size_is_wrapped_and_terminates(line: str) -> None:
    chunks = split_text(line, 25, 5)
    assert all(len(chunk) <= 25 for chunk in chunks)
    assert squash(line)[-10:] in squash("".join(chunks))


def test_long_lines_wrap_between_words() -> None:
    chunks = split_text("alpha beta gamma delta epsilon", 12, 0)
    assert " ".join(chunks).split() == ["alpha", "beta", "gamma", "delta", "epsilon"]


@pytest.mark.parametrize("text", ["", "   \n\n  \t "])
def test_blank_text_gives_no_chunks(text: str) -> None:
    assert split_text(text, 100, 10) == []


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("alphabet-2023.pdf", "Alphabet 2023 annual report"),
        ("microsoft_2023.pdf", "Microsoft 2023 annual report"),
        ("NVIDIA-2023.pdf", "NVIDIA 2023 annual report"),
        ("/some/dir/berkshire hathaway.pdf", "Berkshire Hathaway annual report"),
    ],
)
def test_title_comes_from_the_filename(name: str, title: str) -> None:
    assert title_from_filename(name) == title


def test_regression_page_numbers_are_not_off_by_one(report_pdf: Path) -> None:
    first, second = read_pages(report_pdf)
    assert (first.number, second.number) == (1, 2)
    assert "shareholders" in first.text
    assert "4,200" in second.text


def test_blank_pages_are_skipped_without_shifting_later_numbers(tmp_path: Path) -> None:
    path = tmp_path / "gap.pdf"
    path.write_bytes(pdf_bytes([["first"], [], ["third (restated)"]]))
    pages = read_pages(path)
    assert [(page.number, page.text) for page in pages] == [(1, "first"), (3, "third (restated)")]


def test_pdf_without_text_is_rejected_with_a_hint(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    path.write_bytes(pdf_bytes([[], []]))
    with pytest.raises(ValueError, match="OCR"):
        read_pages(path)


def test_chunks_never_cross_pages() -> None:
    pages = [Page("a-2023.pdf", n, f"page{n} row\n" * 8) for n in (1, 2, 3)]
    chunks = chunk_pages(pages, size=60, overlap=30)
    for chunk in chunks:
        assert set(chunk.text.split()) == {f"page{chunk.page}", "row"}
    assert len({chunk.id for chunk in chunks}) == len(chunks) > 3


def test_loaded_chunks_carry_source_page_and_title(report_pdf: Path) -> None:
    chunks = load_chunks([report_pdf], 1000, 200)
    assert [(c.source, c.page, c.title) for c in chunks] == [
        ("acme-2023.pdf", 1, "Acme 2023 annual report"),
        ("acme-2023.pdf", 2, "Acme 2023 annual report"),
    ]
    assert chunks[0].text_with_context.startswith("Acme 2023 annual report\n")
