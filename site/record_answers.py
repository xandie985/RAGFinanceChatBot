"""Record real answers for the project site. Needs a running language model.

uv run python site/record_answers.py
"""

from __future__ import annotations

import json
from pathlib import Path

from finrag.config import Settings
from finrag.engine import Engine, Turn

NOTES = {
    "What were NVIDIA's total audit fees in fiscal 2023?": "A figure from a table",
    "Compare R&D spending at Microsoft and Alphabet": "A comparison",
    "What was Alphabet's total revenue in 2023?": "A simple lookup",
    "And Microsoft's?": "A follow-up question",
    "What was Apple's revenue in 2023?": "Not in the reports",
    "Compare how much Alphabet spent on advertising and promotion in calendar 2023 "
    "with Microsoft's advertising expense in fiscal 2023.": "A mistake",
}
# Written by hand after checking the page. Check again if the answers are recorded again.
CORRECTIONS = {
    "A mistake": "Wrong. Microsoft's fiscal 2023 figure is $904 million; "
    "$1.5 billion is the year before.",
}


def main() -> None:
    settings = Settings()
    engine = Engine.from_settings(settings)
    history: list[Turn] = []
    records = []
    for question, note in NOTES.items():
        standalone = (
            engine.standalone_question(question, history) if "And " in question else question
        )
        answer = engine.answer(standalone, engine.search(standalone))
        history = [(question, answer.text)]
        records.append(
            {
                "note": note,
                "question": question,
                "searched_for": standalone,
                "answer": answer.text,
                "abstained": answer.abstained,
                "correction": CORRECTIONS.get(note),
                "warnings": answer.warnings,
                "sources": [
                    {
                        "number": number,
                        "title": hit.chunk.title,
                        "page": hit.chunk.page,
                        "text": hit.chunk.text,
                    }
                    for number, hit in enumerate(answer.hits, start=1)
                    if number in answer.cited
                ],
            }
        )
        print(f"{question}\n  {answer.text} {answer.warnings}")
    output = {"model": settings.llm_model.split("/")[-1], "answers": records}
    path = Path(__file__).parent / "answers.json"
    path.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
