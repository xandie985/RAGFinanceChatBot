# Financial Reports RAG

Ask questions about the 2023 annual reports of Alphabet, Microsoft and NVIDIA (351 pages) and get short
answers that cite the exact page. If the reports do not contain the answer, it says so.

![A cited answer next to its source passages](docs/demo.png)

- **Hybrid retrieval:** BM25 and dense search, rank fusion, company routing, cross-encoder reranking.
- **Checked answers:** made-up citations are removed, and figures missing from the cited passages are flagged.
- **Measured:** 68 questions with page-level evidence, a held-out test split and an ablation of every stage.
- **Local by default:** search runs on your machine with no API key. Answers use any
  OpenAI-compatible model, local or hosted.

## Results

Held-out test split, 41 answerable questions. A passage counts only if it is on an evidence page *and*
contains the evidence.

@@RETRIEVAL@@

@@ANSWERS@@

What this shows, and what it does not:

@@FINDINGS@@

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
uv run finrag search "How much did NVIDIA pay its auditor in fiscal 2023?"
```

`ingest` downloads two small models (about 220 MB) on first use and builds the index. `search` works without a language model.

For written answers, start any OpenAI-compatible server or use a hosted one. Copy `.env.example` to
`.env` and fill in one block (llama.cpp, Ollama, OpenAI or Groq). Then open the web interface at
<http://127.0.0.1:7860>:

```bash
uv run finrag serve
```

With Docker, the models and index are built into the image:

```bash
docker compose up --build
```

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Route by<br/>company]
    R --> D[Dense search] --> F[Rank fusion]
    R --> B[BM25] --> F
    F --> C[Cross-encoder<br/>rerank] --> L[LLM answers from<br/>5 passages or abstains]
    L --> V[Check citations<br/>and figures] --> A[Cited answer]
```

The design, its trade-offs and the security notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
[docs/RESEARCH.md](docs/RESEARCH.md) maps each technique to the paper or article behind it, lists what was
considered and left out, and sets out future work.

## Three-minute demo

1. **A table lookup:** "How much did NVIDIA pay its auditor in fiscal 2023?" Open the cited passage and check the figure.
2. **A comparison:** "Compare R&D spending at Microsoft and Alphabet". The sources come from both reports.
3. **A follow-up:** "And NVIDIA?" The question is rewritten to stand alone before searching.
4. **A refusal:** "What was Apple's revenue in 2023?" It abstains instead of guessing.
5. **Your own PDF:** add a report and ask about it. Only your browser session can see it.

## Development

```bash
make lint test
```

The fast tests use fakes and finish in seconds. `uv run pytest -m slow` uses the real models and fails if recall drops.
CI runs both, plus a Docker build. `uv run finrag eval --answers` reproduces the tables above.

## Limitations

- Three reports, one language, text only: charts and scanned pages are not read.
- Figures are checked, but not their units, or whether the right row or year was used.
- No authentication or rate limiting. It is a demo, not a service.

## Background and credit

The first version (July 2024) was adapted from
[RAG-GPT by Farzad Roozitalab](https://github.com/Farzad-R/LLM-Zero-to-Hundred/tree/master/RAG-GPT) and was called "FinGPT". It
is not related to the AI4Finance FinGPT project. In December 2026 it was redesigned and rewritten as the `finrag`
package, with AI coding assistance. The old code and notebook remain in the git history
([ebc14ba](https://github.com/xandie985/RAGFinanceChatBot/tree/ebc14ba)); the evaluation scores in that notebook are not valid and should not be used.

The reports in `data/reports` belong to their companies and are included for research and demonstration.
