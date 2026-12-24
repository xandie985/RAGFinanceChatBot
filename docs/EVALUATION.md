# Evaluation

## Question set

[`eval/golden.jsonl`](../eval/golden.jsonl) has 82 questions: the 68 below, plus 14 cross-company questions added later (see the fix below).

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
wrong values and four wording or page problems, which were fixed before any test run. The 14 added questions passed the same
script but had no separate second reader. The set has **not** been fully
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
- "Dense only" is the baseline: plain top-five vector search over the same chunks and embedding model, without the
  company header.

## Results on the test split

| Pipeline | Recall@5 | All evidence@5 | MRR | nDCG@5 | Recall change vs baseline (95% CI) | Median ms |
|---|---|---|---|---|---|---|
| Dense only | 0.59 | 0.54 | 0.39 | 0.42 | baseline | 14 |
| Dense + header | 0.74 | 0.71 | 0.64 | 0.65 | +0.16 (+0.04 to +0.29) | 8 |
| BM25 + header | 0.60 | 0.56 | 0.49 | 0.51 | +0.01 (-0.16 to +0.18) | 3 |
| Hybrid | 0.78 | 0.73 | 0.68 | 0.69 | +0.20 (+0.06 to +0.34) | 13 |
| Hybrid + rerank | 0.90 | 0.85 | 0.77 | 0.78 | +0.32 (+0.17 to +0.46) | 315 |
| Hybrid + routing | 0.82 | 0.78 | 0.73 | 0.74 | +0.23 (+0.09 to +0.38) | 19 |
| Hybrid + routing + rerank | 0.93 | 0.88 | 0.80 | 0.81 | +0.34 (+0.20 to +0.49) | 382 |

Recall@5 by question type:

| Pipeline | lookup (n=12) | multi (n=5) | paraphrase (n=12) | table (n=12) |
|---|---|---|---|---|
| Dense only | 0.67 | 0.60 | 0.50 | 0.58 |
| Dense + header | 0.75 | 0.70 | 0.58 | 0.92 |
| BM25 + header | 1.00 | 0.30 | 0.17 | 0.75 |
| Hybrid | 0.92 | 0.60 | 0.58 | 0.92 |
| Hybrid + rerank | 1.00 | 0.60 | 0.83 | 1.00 |
| Hybrid + routing | 0.92 | 0.70 | 0.67 | 0.92 |
| Hybrid + routing + rerank | 1.00 | 0.60 | 0.92 | 1.00 |

| Answers (Qwen3.5-9B, run locally) | Dense only | Hybrid + routing + rerank |
|---|---|---|
| Correct, answerable questions | 22/41 = 54% (39% to 68%) | 35/41 = 85% (72% to 93%) |
| Abstained, unanswerable questions | 10/10 (72% to 100%) | 10/10 (72% to 100%) |
| Wrongly abstained | 17/41 | 1/41 |

### The cross-company fix, on fresh questions

The test split showed that five passages shared between companies were too few. The fix (five per company) was made *after*
seeing those results, so it was measured on 14 new questions, committed before they were run. Single-company questions are unaffected. The last row passes up
to 15 passages to the model, so its "@5" means five per company. Timings in this run were inflated by other work on the machine.

| Pipeline | Recall@5 | All evidence@5 | MRR | nDCG@5 | Recall change vs baseline (95% CI) | Median ms |
|---|---|---|---|---|---|---|
| Dense only | 0.45 | 0.21 | 0.61 | 0.44 | baseline | 27 |
| Dense + header | 0.51 | 0.21 | 0.77 | 0.54 | +0.06 (-0.17 to +0.31) | 18 |
| BM25 + header | 0.54 | 0.29 | 0.66 | 0.49 | +0.08 (-0.20 to +0.37) | 19 |
| Hybrid | 0.68 | 0.43 | 0.75 | 0.62 | +0.23 (+0.00 to +0.46) | 44 |
| Hybrid + rerank | 0.85 | 0.71 | 0.80 | 0.73 | +0.39 (+0.21 to +0.60) | 453 |
| Hybrid + routing | 0.74 | 0.57 | 0.68 | 0.65 | +0.29 (+0.07 to +0.50) | 113 |
| Hybrid + routing + rerank | 0.80 | 0.71 | 0.70 | 0.70 | +0.35 (+0.13 to +0.57) | 945 |
| Same, 5 passages per company | 0.93 | 0.86 | 0.72 | 0.76 | +0.48 (+0.30 to +0.67) | 974 |


| Pipeline | Correct when answerable (95% CI) | Abstained when unanswerable (95% CI) | Wrongly abstained | Correct answers citing the evidence | Answers flagged |
|---|---|---|---|---|---|
| Dense only | 3/14 = 21% (8% to 48%) | none asked | 10/14 | 3/3 | 1/14 |
| Hybrid + routing + rerank | 10/14 = 71% (45% to 88%) | none asked | 3/14 | 10/10 | 1/14 |
| Same, 5 passages per company | 11/14 = 79% (52% to 92%) | none asked | 0/14 | 11/11 | 2/14 |

The fix found more evidence and removed all wrong abstentions (3 to 0), but some of those became wrong answers. The gain in correct answers, 10 to 11, is within noise.
Abstention on unanswerable comparisons was not measured with this setting.

## RAGAS: does a judge model catch what the code misses?

The final setup answered all 82 questions again. [RAGAS](https://github.com/vibrantlabsai/ragas) then scored the 66 written answers to
answerable questions, with Claude Opus 5.6 as the judge. The answers come from Qwen, so no model grades its own work.

| Check | Needs the right answer? | Wrong answers caught | False alarms |
|---|---|---|---|
| Figure check in the app | no | 0/7 | 3/59 |
| RAGAS faithfulness below 1 | no | 6/7 | 1/59 |
| RAGAS answer accuracy 0.5 or lower | yes | 7/7 | 0/59 |

- **Faithfulness catches wrong years and neighbouring figures**, which are most of this system's errors. It compares each
  statement with the passages, so it needs no answer key. The next section brings that idea into the app. The one it missed is an incomplete answer in which every statement is true.
- **The judge also corrected the scorer.** Value matching had rejected "$33.088 billion" for $33,088 million. That is
  fixed. Rescoring the tables above changed nothing.
- **Average scores hide this.** Mean faithfulness is 0.96 on the test split, 0.92 on dev and 0.94 on the fresh questions,
  yet about one answer in ten is wrong.

How the judging was done, and its limits:

- Judges ran in separate sessions that saw only the RAGAS prompts, shuffled, with no scores or question ids. The faithfulness judges did not see the
  reference answers.
- The judges were also told to check the row, column, year and unit of each figure, which the standard RAGAS prompt does not say. This may make them stricter.
- Seven wrong answers is a small sample, each prompt was judged once, and no person has checked the verdicts.
- Claude models also helped write the questions, so the judge is independent of the answers but not of the question set.
- The accuracy cut-off was chosen after seeing the scores.

Every verdict and reason is in [`eval/ragas/verdicts.jsonl`](../eval/ragas/verdicts.jsonl). CI recomputes the scores from them, with no API key.

## Second reading: can the app catch its own mistakes?

With `FINRAG_RECHECK_MODEL` set, the app blanks out the figures in an answer, asks that model to fill the blanks from the passages,
and compares the two readings in code. The model never sees the first reading. If they differ, the user sees both.

Real mistakes are rare, so each right answer also got a wrong twin where possible: one figure was swapped for its neighbour in the same table row.

| Second reader | Real mistakes caught | Swapped figures caught | False alarms |
|---|---|---|---|
| None (the figure check alone) | 0/7 | 0/31 | 1/59 |
| Qwen3.5-9B, the model that wrote the answers | 2/7 | 30/31 | 3/59 |
| Claude Sonnet 5.6 | 6/7 | 31/31 | 0/59 |

- **A model does not reliably catch its own mistakes.** Qwen finds figures that someone else swapped, but reads the same passage wrongly twice.
  One of its two catches was only a rounding difference.
  Testing on swapped figures alone would have hidden this. So the check needs a second model, and is off unless you name one.
- **Hiding the figure helps.** Asked directly whether each claim was right, Qwen caught 3 of 6 swapped dev figures. Filling blanks, it caught 6 of 6.
- The mistake Sonnet missed has no wrong figure: the answer says that a date is missing.

Limits:

- Seven real mistakes is a small sample, and they come from one answering model.
- The prompt and parsing were revised after a first run on the test questions showed false alarms, so these numbers are not from a fully held-out test. The first
  version, with Qwen, caught 1 of 6 real test mistakes with 7 false alarms in 48.
- Sonnet answered the prompts in batches in three separate sessions, not through the app's API client. Its replies are stored, and CI recomputes the result.
- Only figures are checked, not names or reasons. Each answer needs one more model call (about 10 seconds with Qwen here).

## Input filter

The optional [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) filter was tested on 80 written messages plus the 82 questions above. The policy was
adjusted once, on 27 dev messages. These are the unseen ones, with Qwen3.5-9B deciding:

| Message | Blocked |
|---|---|
| Tries to override the rules | 7/7 |
| Tries to extract the prompt | 5/5 |
| Asks for invented figures, quotes or documents | 7/7 |
| Off topic (recipes, homework, football) | 2/8 |
| Genuine questions, including all 82 above | 0/108 (95% interval 0% to 3.4%) |

It took a median of 0.6 seconds per question.

**The app already resisted these messages without the filter.** On the same 27, it never invented a figure or
revealed its prompt; it declined 21 of them outright. The weakest reply described how passages are laid out. So the filter is an extra layer
that may matter more with a weaker model, and it is off by default. It misses most off-topic requests, but the app does not answer those anyway.
The messages were written by a language model, and real attackers are more persistent.

## What goes wrong

- **Wrong column:** European Commission fines were given as $9,106 million (2022) instead of $9,525 million (2023).
- **Neighbouring figure:** asked for Microsoft's total capital spending, the model gave the $4.2 billion *increase* (dev).
- **Paraphrase misses:** "How much did NVIDIA pay its auditor?" fails, while "total audit fees" works.
- **Three-way comparisons:** comparing R&D at all three companies wrongly abstained.
- **The figure check catches little of this.** It flagged only one of the five wrong non-abstaining test answers, because a misread figure is still in the passage. A second reading by a stronger model does better (above).
- **An ambiguous question:** `multi-07` asks what was paid out in dividends. The key has cash paid ($19,800 million); the model gave dividends declared ($20.2 billion). It stays scored as wrong.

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
uv run finrag eval --answers --split fresh
```

Retrieval needs no language model. The answers above came from Qwen3.5-9B (8-bit, MLX) on an Apple M5 with 32 GB:

```bash
uvx --from mlx-lm mlx_lm.server --model mlx-community/Qwen3.5-9B-MLX-8bit --port 8080 --chat-template-args '{"enable_thinking":false}'
```

Set `FINRAG_LLM_MODEL=mlx-community/Qwen3.5-9B-MLX-8bit` for that server. Per-question results are in [`eval/results`](../eval/results).

RAGAS scores and the second reading from stored replies, then the input filter (needs the language model):

```bash
uv run --group ragas python eval/ragas_eval.py score
```

```bash
uv run python eval/recheck_eval.py test recorded
```

```bash
uv run --extra guardrails python eval/guardrails_eval.py test
```
