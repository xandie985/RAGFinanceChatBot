"""Score the app's answers with RAGAS, using judge verdicts stored in the repository.

RAGAS sends its prompts to a judge model. Here the verdicts are saved in eval/ragas/verdicts.jsonl,
so the scores can be reproduced without an API key. Prompts with no saved verdict are written to
eval/ragas/pending.jsonl instead.

    uv run --group ragas python eval/ragas_eval.py answers   # needs a running language model
    uv run --group ragas python eval/ragas_eval.py score
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # RAGAS reports usage to its authors by default

from finrag.config import Settings
from finrag.engine import Engine
from finrag.evaluation.dataset import load_golden
from finrag.evaluation.metrics import answer_is_correct

HERE = Path(__file__).parent
ANSWERS = HERE / "ragas" / "answers.jsonl"
VERDICTS = HERE / "ragas" / "verdicts.jsonl"
PENDING = HERE / "ragas" / "pending.jsonl"
SCORES = HERE / "ragas" / "scores.jsonl"
METRICS = ("faithfulness", "answer_accuracy")


def read(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [json.loads(line) for line in lines]


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def record_answers() -> None:
    settings = Settings()
    engine = Engine.from_settings(settings)
    questions = load_golden(HERE / "golden.jsonl")
    found = [engine.search(q.question) for q in questions]
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda q, hits: engine.answer(q.question, hits), questions, found))
    rows = [
        {
            "id": q.id,
            "split": q.split,
            "type": q.type,
            "model": settings.llm_model,
            "question": q.question,
            "reference": q.answer,
            "answer": a.text,
            "abstained": a.abstained,
            "flagged": bool(a.warnings),
            "contexts": [hit.chunk.id for hit in a.hits],
        }
        for q, a in zip(questions, answers, strict=True)
    ]
    write(ANSWERS, rows)


def score() -> None:
    from pydantic import BaseModel
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import AnswerAccuracy, Faithfulness

    verdicts = {row["key"]: row["verdict"] for row in read(VERDICTS)}
    pending: dict[str, dict[str, Any]] = {}

    class SavedJudge(InstructorBaseRagasLLM):
        def generate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
            key = hashlib.sha256(prompt.encode()).hexdigest()[:16]
            if key not in verdicts:
                pending[key] = {"key": key, "kind": response_model.__name__, "prompt": prompt}
                raise LookupError(key)
            return response_model.model_validate(verdicts[key])

        async def agenerate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
            return self.generate(prompt, response_model)

    judge = SavedJudge()
    faithfulness = Faithfulness(llm=judge)
    accuracy = AnswerAccuracy(llm=judge, max_retries=1)
    chunks = {chunk.id: chunk for chunk in Engine.from_settings(Settings()).index.chunks}

    golden = {question.id: question for question in load_golden(HERE / "golden.jsonl")}

    async def evaluate(row: dict[str, Any]) -> dict[str, Any]:
        texts = [
            f"{chunks[i].title}, page {chunks[i].page}\n{chunks[i].text}" for i in row["contexts"]
        ]
        values: dict[str, float | None] = {}
        try:
            result = await faithfulness.ascore(
                user_input=row["question"], response=row["answer"], retrieved_contexts=texts
            )
            values["faithfulness"] = result.value
        except LookupError:
            values["faithfulness"] = None
        result = await accuracy.ascore(
            user_input=row["question"], response=row["answer"], reference=row["reference"]
        )
        values["answer_accuracy"] = None if math.isnan(result.value) else result.value
        correct = answer_is_correct(golden[row["id"]], row["answer"], row["abstained"])
        kept = {key: row[key] for key in ("id", "split", "flagged")}
        return kept | {"correct": correct} | values

    async def evaluate_all() -> list[dict[str, Any]]:
        # An abstention makes no claims, so there is nothing for RAGAS to score.
        return [
            await evaluate(row)
            for row in read(ANSWERS)
            if not row["abstained"] and row["type"] != "unanswerable"
        ]

    scores = asyncio.run(evaluate_all())
    if pending:
        write(PENDING, list(pending.values()))
        print(f"{len(pending)} prompts need a verdict. They are in {PENDING}.")
        return
    PENDING.unlink(missing_ok=True)
    write(SCORES, scores)
    report(scores)


def report(scores: list[dict[str, Any]]) -> None:
    """How often does each check catch an answer that the answer key says is wrong?"""
    wrong = [row for row in scores if not row["correct"]]
    right = [row for row in scores if row["correct"]]
    for split in ("dev", "test", "fresh"):
        rows = [row for row in scores if row["split"] == split]
        means = (f"{name} {sum(r[name] for r in rows) / len(rows):.2f}" for name in METRICS)
        print(f"{split}: {len(rows)} answers, {', '.join(means)}")
    checks = {
        "figure check in the app": lambda row: row["flagged"],
        "faithfulness below 1": lambda row: row["faithfulness"] < 1,
        "answer accuracy 0.5 or lower": lambda row: row["answer_accuracy"] <= 0.5,
    }
    for name, fails in checks.items():
        caught, false_alarms = sum(map(fails, wrong)), sum(map(fails, right))
        print(f"{name}: catches {caught}/{len(wrong)}, false alarms {false_alarms}/{len(right)}")


if __name__ == "__main__":
    {"answers": record_answers, "score": score}[sys.argv[1]]()
