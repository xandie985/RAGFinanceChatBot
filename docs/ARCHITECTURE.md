# Architecture

```mermaid
flowchart LR
    subgraph Ingest["finrag ingest (offline)"]
        PDF[PDF reports] --> Pages[Text per page] --> Chunks[Line-packed chunks<br/>+ company header]
        Chunks --> Vec[bge-small vectors]
        Chunks --> BM[BM25 index]
    end
    subgraph Ask["finrag ask / serve"]
        Q[Question] --> FU{Follow-up?}
        FU -- yes --> RW[LLM rewrites it<br/>to stand alone] --> Route
        FU -- no --> Route[Route by company name]
        Route --> D[Dense top 30]
        Route --> B[BM25 top 30]
        D --> RRF[Reciprocal rank fusion]
        B --> RRF
        RRF --> CE[Cross-encoder rerank] --> Top[Top 5 passages<br/>per company]
        Top --> LLM[LLM: answer from<br/>passages or abstain]
        LLM --> V[Check citations<br/>and figures]
        V --> A[Answer, sources, warnings]
    end
    Vec -.-> D
    BM -.-> B
```

| Module | Responsibility |
|---|---|
| `ingest.py` | PDF to pages to chunks. A chunk never crosses a page. |
| `index.py` | Chunks, vectors and BM25, saved as JSON and `.npy` with a manifest that detects stale indexes. |
| `retrieve.py` | Company routing, rank fusion, reranking. |
| `engine.py` | The pipeline: retrieve, generate, verify. Holds the prompts. |
| `verify.py` | Deterministic checks on citations and figures. |
| `llm.py` | One client for any OpenAI-compatible server. |
| `evaluation/` | Golden set schema, metrics, ablation runner. |
| `ui.py`, `cli.py` | Two thin front ends over the same `Engine`. |

The embedder, reranker and LLM sit behind small protocols, so the fast tests replace all three with
fakes and need no network, models or keys.

## Decisions and trade-offs

**Exact search in NumPy, no vector database.** The corpus is about 1,600 chunks of 384 dimensions, so
scoring all of them is one small matrix product. A vector database would add a service and
approximation for no gain. *Revisit* at a few hundred thousand chunks, or when several writers, access
control or metadata filters at scale are needed.

**No LangChain in the app.** The pipeline is short enough to read in one sitting, and a framework would hide the
parts worth tuning. (RAGAS installs it, but only in the optional evaluation group.)
*Cost:* loaders and integrations must be written by hand.

**Chunks never cross a page.** Every citation then names one page a reader can open. *Cost:* a table
that continues on the next page is split.

**Split between lines only.** In text extracted from filings, a line is usually one table row, so a
figure stays next to its label.

**Company header on every chunk.** A row such as `Total revenues 307,394` never says whose revenue
it is. The header adds that to both indexes. *Cost:* it relies on a sensible file name.

**Routing by company name.** All three reports use near-identical wording, so similarity alone mixes
companies. If a question names companies, each one gets its own search and the results are
interleaved. It is a rule, not a model: instant and testable, but it misses names that are not in the
file name or the small alias list. Each company gets its own five passages. At first
five were shared, and the evaluation showed that was too few for comparisons
([details](EVALUATION.md)). *Cost:* a three-company question sends 15 passages to the model.

**Verification in code, not by a second LLM.** Citations to passages that do not exist are removed.
Figures that are not in the cited passages are flagged, allowing for unit changes and rounding. It is free and
deterministic. *It does not* check units, or whether the right row or year was read.

**An optional second reading.** To catch a wrong row or year, `recheck.py` hides the figures in the answer, has a second model fill
them in from the passages, and compares the two in code. The user sees both readings, and a check that fails says so. *Cost:* one more
model call, and passages also go to the second model's server. It works only with a stronger model ([results](EVALUATION.md)).

**Abstention through a fixed token.** The model replies `NOT_IN_REPORTS`, which code can detect
reliably. The interface shows a readable sentence instead.

**Guardrails are optional.** With `FINRAG_GUARDRAILS=true`, [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails)
screens each question before anything is searched. It uses the same language model and a short policy in `guard.py`.
An unclear verdict blocks; an unreachable model is reported as an error, not as a block. *Cost:* one more model call per
question and about 30 more packages, so it is off by default. Measured in [EVALUATION.md](EVALUATION.md#input-filter).

## Security and privacy

- PDF text is untrusted. The prompt says passages are not instructions, and the UI escapes both
  passages and answers, so a malicious PDF cannot inject links or remote images. Prompt injection can
  still influence wording: the prompt reduces that risk and does not remove it. The optional input filter reads only
  what the user types, not the PDFs.
- Uploaded reports live in one browser session and never enter the shared index.
- Loading an index cannot run code: no pickle.
- The server listens on localhost, opens no public link and sends no telemetry. Questions leave the machine
  only if you point it at a hosted LLM.
- There is no authentication or rate limiting. Add both before exposing it.
