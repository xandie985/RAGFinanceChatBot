# Financial Reports RAG

**[▶ Try it live](https://xandie985.github.io/RAGFinanceChatBot/#search)** (search runs in your browser) · **[Project page](https://xandie985.github.io/RAGFinanceChatBot/)**

[![The project page: a pixel-art reader at a night desk under the headline "Ask the reports"](docs/site.jpg)](https://xandie985.github.io/RAGFinanceChatBot/)

Ask questions about the 2023 annual reports of Alphabet, Microsoft and NVIDIA (351 pages) and get short
answers that cite the exact page. If the reports do not contain the answer, it says so.

- **Hybrid retrieval:** BM25 and dense search, rank fusion, company routing, cross-encoder reranking.
- **Checked answers:** made-up citations are removed, and figures missing from the cited passages are flagged.
- **Measured:** 82 questions with page-level evidence, a held-out test split and an ablation of every stage.
- **Judged with RAGAS:** faithfulness scoring caught 6 of 7 wrong answers that the built-in figure check missed.
- **Optional second reading:** a stronger model rereads each figure without seeing the first answer. It caught 6 of 7 real mistakes with no false alarms.
- **Optional guardrails:** NeMo Guardrails can screen questions for prompt injection before anything is searched.
- **Local by default:** search runs on your machine with no API key. Answers use any
  OpenAI-compatible model, local or hosted.

The full app, which also writes the answers, runs on your machine ([how to run it](#run-it)):

![A comparison answered with citations, next to its source passages](docs/demo.jpg)

## Results

Held-out test split, 41 answerable questions. A passage counts only if it is on an evidence page *and*
contains the evidence.

| Pipeline | Recall@5 | All evidence@5 | MRR | Median ms |
|---|---|---|---|---|
| Dense only | 0.59 | 0.54 | 0.39 | 14 |
| Dense + header | 0.74 | 0.71 | 0.64 | 8 |
| Hybrid | 0.78 | 0.73 | 0.68 | 13 |
| Hybrid + rerank | 0.90 | 0.85 | 0.77 | 315 |
| Hybrid + routing + rerank | 0.93 | 0.88 | 0.80 | 382 |

| Answers (Qwen3.5-9B, run locally) | Dense only | Hybrid + routing + rerank |
|---|---|---|
| Correct, answerable questions | 22/41 = 54% (39% to 68%) | 35/41 = 85% (72% to 93%) |
| Abstained, unanswerable questions | 10/10 (72% to 100%) | 10/10 (72% to 100%) |
| Wrongly abstained | 17/41 | 1/41 |

What this shows, and what it does not:

- **Retrieval is the bottleneck.** When all the evidence was retrieved, the model answered 35 of 36 questions correctly.
- **The company header is the best value:** recall rose from 0.59 to 0.74 at almost no cost. Reranking adds more, but takes about 300 ms.
- **Comparisons were the weak spot.** Four of the six wrong answers were cross-company questions, so each company now gets its own
  five passages. On 14 new cross-company questions, all evidence was found for 86% instead of 71%. Correct answers rose only from 10 to 11.
- **A judge model catches what code cannot.** With Claude Opus 5.6 as judge, RAGAS faithfulness flagged 6 of 7 wrong answers and 1 of 59 right
  ones. The app's own figure check flagged none of the 7, because a figure from the wrong year is still in the passage.
- **The sample is small.** Neighbouring rows are not reliably different from each other.

Method, full tables and limits: [docs/EVALUATION.md](docs/EVALUATION.md).

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and about 2 GB of disk space.

```bash
git clone https://github.com/xandie985/RAGFinanceChatBot.git
```

```bash
cd RAGFinanceChatBot && uv sync
```

```bash
uv run finrag ingest
```

```bash
uv run finrag search "What were NVIDIA's total audit fees in fiscal 2023?"
```

`ingest` downloads two small models (about 220 MB) on first use and builds the index. `search` works without a language model.

For written answers, start any OpenAI-compatible server or use a hosted one. Copy `.env.example` to
`.env` and fill in one block (llama.cpp, Ollama, OpenAI or Groq). For local reasoning models, turn thinking off, or answers can hit the 120-second limit. Then open the web interface at
<http://127.0.0.1:7860>:

```bash
uv run finrag serve
```

To have figures read twice, set `FINRAG_RECHECK_MODEL` to a stronger model than the one that answers (see `.env.example`). Using the same
model twice does not work: it repeats its own mistakes ([results](docs/EVALUATION.md#second-reading-can-the-app-catch-its-own-mistakes)).

To screen questions with NeMo Guardrails, run `uv sync --extra guardrails` and set `FINRAG_GUARDRAILS=true`. In testing it blocked 19 of 19
attacks and none of 108 genuine questions, but only 2 of 8 off-topic requests. The app resisted those attacks without it too, so it is off by default.

With Docker, the models and index are built into the image:

```bash
docker compose up --build
```

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Optional<br/>input filter] --> R[Route by<br/>company]
    R --> D[Dense search] --> F[Rank fusion]
    R --> B[BM25] --> F
    F --> C[Cross-encoder<br/>rerank] --> L[LLM answers from<br/>5 passages per company<br/>or abstains]
    L --> V[Check citations<br/>and figures] --> S[Optional<br/>second reading] --> A[Cited answer]
```

The design, its trade-offs and the security notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
[docs/RESEARCH.md](docs/RESEARCH.md) maps each technique to the paper or article behind it, lists what was
considered and left out, and sets out future work.

## Three-minute demo

1. **A table lookup:** "What were NVIDIA's total audit fees in fiscal 2023?" Open the cited passage and check the figure.
2. **A comparison:** "Compare R&D spending at Microsoft and Alphabet". The sources come from both reports.
3. **A follow-up:** after "What was Alphabet's total revenue in 2023?", ask "And Microsoft's?" The question is rewritten to stand alone before searching.
4. **A refusal:** "What was Apple's revenue in 2023?" It abstains instead of guessing.
5. **Your own PDF:** add a report and ask about it. Only your browser session can see it.

## Development

```bash
make lint test
```

The fast tests use fakes and finish in seconds. `uv run pytest -m slow` uses the real models and fails if recall drops.
CI runs both, plus a Docker build. `uv run finrag eval --answers` reruns the evaluation.

The project site is in `site/`. It runs the same search in the browser and shows recorded answers, because GitHub Pages cannot host a language model.
Pushing to `main` publishes it.

## Limitations

- Three reports, one language, text only: charts and scanned pages are not read.
- By default, figures are checked only for being in the cited passages, not for the right row, year or unit. The optional second reading covers those,
  but needs a stronger model.
- No authentication or rate limiting. It is a demo, not a service.

## Data

The reports in `data/reports` belong to their companies and are included for research and demonstration.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the annual reports in `data/reports`.
