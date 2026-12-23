### Retrieval, 14 answerable questions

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

Recall@5 by question type:

| Pipeline | multi (n=14) |
|---|---|
| Dense only | 0.45 |
| Dense + header | 0.51 |
| BM25 + header | 0.54 |
| Hybrid | 0.68 |
| Hybrid + rerank | 0.85 |
| Hybrid + routing | 0.74 |
| Hybrid + routing + rerank | 0.80 |
| Same, 5 passages per company | 0.93 |
