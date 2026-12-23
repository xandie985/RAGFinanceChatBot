"""PDF to chunks. Chunks never cross a page, so every citation points at one exact page."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from pypdf import PdfReader

from finrag.schema import Chunk, Page


def title_from_filename(name: str) -> str:
    """``alphabet-2023.pdf`` becomes ``Alphabet 2023 annual report``."""
    words = Path(name).stem.replace("_", " ").replace("-", " ").split()
    return " ".join([*(w if w.isupper() else w.capitalize() for w in words), "annual report"])


def read_pages(path: Path) -> list[Page]:
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Page(source=path.name, number=number, text=text))
    if not pages:
        raise ValueError(f"No text found in {path.name}. Scanned PDFs need OCR first.")
    return pages


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack whole lines into chunks of at most ``size`` characters.

    In extracted filings a line is usually a table row or a line of prose, so splitting only
    between lines keeps each figure next to its label.
    """
    if size < 2:
        raise ValueError("size must be at least 2")
    lines = [piece for line in text.splitlines() for piece in _wrap(line.strip(), size) if piece]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for line in lines:
        if current and length + len(line) + 1 > size:
            chunks.append("\n".join(current))
            current = _tail(current, min(overlap, size - len(line) - 1))
            length = sum(len(kept) + 1 for kept in current)
        current.append(line)
        length += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def _wrap(line: str, size: int) -> Iterator[str]:
    while len(line) >= size:
        cut = line.rfind(" ", 0, size - 1)
        cut = cut if cut > 0 else size - 1
        yield line[:cut]
        line = line[cut:].lstrip()
    yield line


def _tail(lines: list[str], budget: int) -> list[str]:
    kept: list[str] = []
    for line in reversed(lines):
        budget -= len(line) + 1
        if budget < 0:
            break
        kept.insert(0, line)
    return kept


def chunk_pages(pages: Iterable[Page], size: int, overlap: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"{page.source}:{page.number}:{position}",
            source=page.source,
            page=page.number,
            title=title_from_filename(page.source),
            text=text,
        )
        for page in pages
        for position, text in enumerate(split_text(page.text, size, overlap))
    ]


def load_chunks(paths: Iterable[Path], size: int, overlap: int) -> list[Chunk]:
    return [chunk for path in paths for chunk in chunk_pages(read_pages(path), size, overlap)]
