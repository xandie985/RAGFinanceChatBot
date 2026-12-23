### Retrieval, 41 answerable questions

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
