"""Deterministic checks on a generated answer: are its citations and its numbers real?"""

from __future__ import annotations

import re
from collections.abc import Sequence

_CITATION = re.compile(r"\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]")  # [1], [1, 3], [1-3]
_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
# Reports print "in millions"; answers say "billion". Try every scale between them.
_SCALES = (1.0, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9)


def check_citations(text: str, passages: int) -> tuple[str, list[int]]:
    """Remove citations to passages that do not exist. Return the text and the valid ones."""
    cited: set[int] = set()

    def keep_valid(match: re.Match[str]) -> str:
        valid = [n for n in _expand(match.group(1)) if 1 <= n <= passages]
        cited.update(valid)
        return "".join(f"[{n}]" for n in valid)

    cleaned = _CITATION.sub(keep_valid, text)
    return cleaned.strip(), sorted(cited)


def unsupported_numbers(answer: str, question: str, passages: Sequence[str]) -> list[str]:
    """Return figures in the answer that appear in neither the passages nor the question.

    A figure counts as supported if some source figure equals it after a change of unit and
    rounding to the precision shown, so ``$307.4 billion`` matches ``307,394`` (millions).
    This also flags correct arithmetic such as a computed growth rate: that is deliberate,
    because a derived figure deserves a second look. It does not check units: "$307.4 million"
    would pass against the same table.
    """
    source_text = " ".join([question, *passages])
    known = {_value(n) for n in _NUMBER.findall(source_text)}
    unsupported = []
    for figure in _NUMBER.findall(_CITATION.sub(" ", answer)):
        value = _value(figure)
        half_step = 0.5 * 10 ** -len(figure.partition(".")[2]) + 1e-9
        if not any(abs(k * scale - value) <= half_step for k in known for scale in _SCALES):
            unsupported.append(figure)
    return list(dict.fromkeys(unsupported))


def _expand(citation: str) -> list[int]:
    numbers: list[int] = []
    for part in citation.split(","):
        first, *rest = (int(n) for n in re.split(r"[\u2013-]", part))
        numbers.extend(range(first, min(rest[-1], first + 50) + 1) if rest else [first])
    return numbers


def _value(figure: str) -> float:
    return float(figure.replace(",", ""))
