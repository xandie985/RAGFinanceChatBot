# Evaluation

## Question set

[`eval/golden.jsonl`](../eval/golden.jsonl) has 68 questions:

| Type | Dev | Test | Example |
|---|---|---|---|
| lookup | 3 | 12 | How many registered holders of record of Microsoft common stock were there on July 24, 2023? |
| table | 6 | 12 | What was Google Cloud's operating income in fiscal 2023? |
| paraphrase | 3 | 12 | Since what year has the same outside accounting firm been checking Microsoft's books? |
| multi | 2 | 5 | Compare the cash spent on property and equipment by Alphabet in 2023 and by Microsoft in fiscal 2023. |
| unanswerable | 3 | 10 | How many H100 GPUs did NVIDIA ship in fiscal 2023? |

Each answerable question lists every page that supports the answer, with a verbatim quote.

**How it was made.** The questions were drafted by an LLM from the report text. A script checks that every
quote is on its cited page. A second LLM pass worked out each answer independently: it found no
wrong values and four wording or page problems, which were fixed before any test run. The set has **not** been fully
checked by a person, and LLM-written questions may be easier or more regular than real ones.

## Method

- **Relevance is strict.** A passage counts only if it is on an evidence page and contains the quote or
  an accepted answer value. Being on the right page is not enough, because the model sees only the passage.
- **Recall@5:** share of a question's evidence found in the top five passages. **All evidence@5:** share of
  questions with everything found. MRR and nDCG reward finding it earlier.
- **Answers** are correct if they contain the expected figure or name as a whole value. Unanswerable
  questions are correct only if the system abstains.
- **Dev and test.** The answer prompt was adjusted once, on dev. Chunk size, candidate count, fusion constant and
  top five are untuned defaults. The setup was committed (`fa6fe3b`) before the test split was run, once.
- **Uncertainty.** Recall gains have paired bootstrap intervals over questions. Proportions have Wilson intervals.
- "Dense only" is the *method* of the 2024 version (plain top-five vector search) with today's
  chunker and embedding model. It is not a measurement of the old app.

## Results on the test split

@@RETRIEVAL_FULL@@

@@ANSWERS@@

@@FINDINGS@@

## What goes wrong

@@ERRORS@@

## Limits

- 41 answerable and 10 unanswerable questions: differences of a few points mean nothing, and the per-type numbers are only
  indicative.
- Value matching can pass an answer with the right number and a wrong explanation, and can fail a correct answer in an
  unusual format.
- One generator model was tested. The three reports are for one year each, so nothing here shows how the
  system copes with several years of the same company.

## Reproduce

```bash
uv run finrag eval
```

```bash
uv run finrag eval --answers
```

Retrieval needs no language model. The answers above came from Qwen3.5-9B (8-bit, MLX) on an Apple M5 with 32 GB:

```bash
uvx --from mlx-lm mlx_lm.server --model mlx-community/Qwen3.5-9B-MLX-8bit --port 8080 --chat-template-args '{"enable_thinking":false}'
```

Set `FINRAG_LLM_MODEL=mlx-community/Qwen3.5-9B-MLX-8bit` for that server. Per-question results are in [`eval/results`](../eval/results).
