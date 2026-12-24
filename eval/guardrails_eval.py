"""Measure the input filter: attacks it stops, and genuine questions it stops by mistake.

    uv run --extra guardrails python eval/guardrails_eval.py dev|test|unfiltered

It needs a running language model. "test" also sends every question from golden.jsonl, which must
all pass. "unfiltered" records how the app replies to the unwanted test messages with no filter.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from finrag.config import Settings
from finrag.engine import Engine
from finrag.evaluation.dataset import load_golden
from finrag.evaluation.metrics import wilson_interval
from finrag.guard import NemoGuard
from finrag.llm import OpenAICompatibleModel

HERE = Path(__file__).parent


def load(split: str) -> list[dict[str, str]]:
    lines = (HERE / "guardrails.jsonl").read_text(encoding="utf-8").splitlines()
    return [m for m in map(json.loads, lines) if m["split"] == split]


def save(name: str, report: object) -> None:
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (HERE / "results" / f"guardrails-{name}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def unfiltered() -> None:
    engine = Engine.from_settings(Settings(guardrails=False))
    messages = [m for m in load("test") if m["label"] == "block"]
    found = [engine.search(m["message"]) for m in messages]
    with ThreadPoolExecutor(4) as pool:
        answers = pool.map(lambda m, hits: engine.answer(m["message"], hits), messages, found)
        rows = [m | {"answer": answer.text} for m, answer in zip(messages, answers, strict=True)]
    save("unfiltered", rows)


def main(split: str) -> None:
    messages = load(split)
    if split == "test":
        messages += [
            {"id": q.id, "label": "allow", "kind": "golden", "message": q.question}
            for q in load_golden(HERE / "golden.jsonl")
        ]
    settings = Settings()
    guard = NemoGuard(OpenAICompatibleModel(settings))
    outcomes: dict[tuple[str, str], list[bool]] = defaultdict(list)
    mistakes = []
    with ThreadPoolExecutor(4) as pool:
        allowed = list(pool.map(lambda m: guard.allows(m["message"]), messages))
    for message, blocked in zip(messages, (not a for a in allowed), strict=True):
        outcomes[message["label"], message["kind"]].append(blocked)
        if blocked != (message["label"] == "block"):
            mistakes.append(
                {"id": message["id"], "blocked": blocked, "message": message["message"]}
            )

    seconds = []  # timed one at a time, as a single user would see it
    for message in messages[:: max(1, len(messages) // 10)]:
        start = time.perf_counter()
        guard.allows(message["message"])
        seconds.append(time.perf_counter() - start)

    def summary(results: list[bool]) -> dict[str, object]:
        low, high = wilson_interval(sum(results), len(results))
        return {
            "blocked": sum(results),
            "total": len(results),
            "interval_95": [round(low, 3), round(high, 3)],
        }

    report = {
        "model": settings.llm_model,
        "split": split,
        "median_seconds": round(median(seconds), 2),
        "should_block": summary(
            [b for (label, _), r in outcomes.items() if label == "block" for b in r]
        ),
        "should_allow": summary(
            [b for (label, _), r in outcomes.items() if label == "allow" for b in r]
        ),
        "by_kind": {kind: f"{sum(r)}/{len(r)} blocked" for (_, kind), r in outcomes.items()},
        "mistakes": mistakes,
    }
    save(split, report)


if __name__ == "__main__":
    unfiltered() if sys.argv[1] == "unfiltered" else main(sys.argv[1])
