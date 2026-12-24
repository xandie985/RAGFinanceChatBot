# Research behind this system

This page maps the design of this RAG system over the Alphabet, Microsoft and NVIDIA annual reports to published work, and lists what was left out and why.
Numbers below come from the cited sources, not from this project; "(abstract only)" means only the abstract was read.

## Implemented

| Idea | Source | What the source found | How it is used here, and what we simplified |
|---|---|---|---|
| Retrieval-augmented generation | [Lewis et al.](https://arxiv.org/abs/2005.11401) (abstract only) | A generator plus a dense retriever over Wikipedia beat a parametric-only baseline on knowledge tasks. | Same retrieve-then-generate split. We train nothing. |
| Dense retrieval with bge-small-en-v1.5 | [C-Pack](https://arxiv.org/abs/2309.07597) (abstract only), [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) | The BGE release reported state-of-the-art English results on MTEB at the time. The card lists 384 dimensions and a 512-token limit. | Used off the shelf, not fine-tuned on filings. |
| BM25 | [Robertson and Zaragoza](https://staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) | Term frequency should saturate, with soft normalisation for document length. | Lexical leg, for exact names, line items and figures. |
| Reciprocal rank fusion | [Cormack et al.](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) | RRF beat Condorcet fusion and the best single system, by about 4 to 5% on average in the TREC experiments. | Merges dense and BM25 rankings without calibrating their scores. |
| Cross-encoder reranking | [Nogueira and Cho](https://arxiv.org/abs/1901.04085) (abstract only) | BERT reranking improved MRR@10 on MS MARCO by 27% (relative) over the previous best. | Second stage over fused candidates. No finance-specific training. |
| Context header on each chunk | [Anthropic, Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) | LLM-written chunk context cut top-20 retrieval failures by 35% with embeddings, 49% adding contextual BM25, 67% adding reranking. | Only a fixed header with the company and year, taken from the file name. Cheap and deterministic, but far less informative; the post's gains should not be assumed. |
| Page-aware, line-packed chunking | [Yepes et al.](https://arxiv.org/html/2402.05131), [Wang et al.](https://arxiv.org/html/2407.01219) | Chunking choices changed results on financial filings in both studies. | Whole lines are packed into chunks that never cross a page, so table rows stay intact and a citation names an exact page. The cost: a table or sentence that spans pages is split. |
| Cited, context-only answers with abstention | [Joren et al., Sufficient Context](https://arxiv.org/abs/2411.06037) (abstract only) | Strong models often answered wrongly instead of abstaining when context was insufficient. | A prompt rule asks for abstention; citations are validated after generation. Validation checks that cited passages exist and contain the figures, not that each claim is supported. |
| Put the best evidence where the model uses it | [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172) (abstract only) | Models used information at the start or end of long contexts better than in the middle. | Reranking keeps the context short. No special reordering is claimed. |
| Retrieval metrics and ablations | [Wang et al.](https://arxiv.org/html/2407.01219) | Compared RAG modules one at a time; recommended hybrid search with HyDE for quality and plain hybrid for efficiency. | Recall@5, all-evidence@5, MRR and nDCG on passages that hold the evidence, an ablation table, value-match correctness and abstention rate. |
| Paired bootstrap confidence intervals | [Urbano et al.](https://arxiv.org/pdf/1905.11096) | For significance testing, the bootstrap-shift test leaned toward small p-values; t-test and permutation test held error rates well. | Intervals on paired per-question differences. Read borderline results with caution (see below). |
| Faithfulness scored by a judge model | [Es et al., RAGAS](https://arxiv.org/abs/2309.15217) (abstract only) | Automated scoring of RAG answers, without needing reference answers. | Used offline with stored verdicts, next to value matching. Results are in [EVALUATION.md](EVALUATION.md). |
| Programmable input rails | [Rebedea et al., NeMo Guardrails](https://arxiv.org/abs/2310.10501) (abstract only) | A toolkit that adds user-defined, model-independent rails to LLM apps at run time. | One optional input rail with our own policy. No dialogue or output rails. |
| Exact vector search | Engineering choice | Not a research claim. | About 1,600 chunks: brute force is fast enough and adds no approximation error. |

## Considered, not implemented

| Idea | Source | What it offers | Why not now |
|---|---|---|---|
| ColBERT late interaction | [Khattab and Zaharia](https://arxiv.org/abs/2004.12832) (abstract only) | Competitive with BERT rankers at far lower query cost. | A cross-encoder over a small candidate set is affordable here; multi-vector storage adds complexity. |
| HyDE | [Gao et al.](https://arxiv.org/abs/2212.10496) (abstract only) | Embeds a model-written hypothetical answer; helps zero-shot retrieval. | Extra LLM call per query, and invented figures could steer retrieval. |
| Trained query rewriting | [Ma et al.](https://arxiv.org/abs/2305.14283) (abstract only) | A trained rewriter improved QA over plain retrieve-then-read. | Needs a trained rewriter. We only rewrite follow-up questions, with a prompt. |
| LLM query decomposition | [Ammann et al.](https://arxiv.org/abs/2507.00355) (abstract only) | On multi-hop sets, MRR@10 rose 36.7% and answer F1 11.6%. | [Wang et al.](https://arxiv.org/html/2407.01219) saw it hurt on TREC DL, so it should be gated to multi-part questions. We do the cheap part: one search per company named in the question. |
| ARES | [Saad-Falcon et al.](https://arxiv.org/abs/2311.09476) (abstract only) | Corrects its judge models with a few hundred human labels. | We have no human labels yet. |
| GraphRAG | [Edge et al.](https://arxiv.org/abs/2404.16130) (abstract only) | Better coverage on corpus-wide summary questions, on datasets of about 1M tokens. | Our questions target specific facts; LLM graph indexing is extra cost. |
| Visual page retrieval | [Faysse et al., ColPali](https://arxiv.org/abs/2407.01449) (abstract only) | Retrieves page images directly, keeping tables and layout. | Heavier model and index; first measure how often text extraction actually fails. |
| Agentic and hierarchical retrieval | [Lumer et al.](https://arxiv.org/abs/2511.18177), [Choe et al.](https://arxiv.org/abs/2505.20368) (both abstract only) | Preprint: agentic vector RAG won 68% of LLM-judged comparisons against tree navigation. HiREC picks documents first to cope with near-duplicate filing text. | Built for hundreds or more filings; we have three, and agent loops are harder to evaluate. |
| Public finance benchmarks | [FinanceBench](https://arxiv.org/abs/2311.11944), [FinQA](https://arxiv.org/abs/2109.00122) (both abstract only) | GPT-4-Turbo with retrieval failed or refused on 81% of FinanceBench questions. FinQA showed models well behind experts on numerical reasoning. | Their documents differ from ours, so a small purpose-made set is used instead. |

## Future scope

Tune on the dev split, report on the test split. Effort: S, M, L.

| # | Item | Problem it solves | Source | Effort | Success measure |
|---|---|---|---|---|---|
| 1 | Grow the eval set; add a paired permutation test | Wide intervals, fragile conclusions | [Urbano et al.](https://arxiv.org/pdf/1905.11096) | S | Narrower intervals; both methods agree on each ablation |
| 2 | Sufficient-context check before answering | Confident answers from incomplete evidence | [Joren et al.](https://arxiv.org/abs/2411.06037) | M | Higher abstention on `unanswerable` without more refusals on answerable ones |
| 3 | Table-aware, element-based chunking. The paper reports page accuracy of 84.40% (combined element strategies) vs 68.09% (512 tokens), on 141 questions | Split or garbled tables | [Yepes et al.](https://arxiv.org/html/2402.05131) | M | Recall@k and correctness on `table` questions |
| 4 | Decompose questions that ask for several facts | Routing splits by company, not by metric | [Ammann et al.](https://arxiv.org/abs/2507.00355) | M | All-evidence recall@k on `multi` questions |
| 5 | LLM-written chunk context | Header says nothing about section or table | [Anthropic](https://www.anthropic.com/news/contextual-retrieval) | S | New ablation row: recall@k and MRR against the header-only version |
| 6 | Long-context baseline (no retrieval) | Shows whether RAG is justified at this size. Anthropic suggests it under 200k tokens; count ours first | [Anthropic](https://www.anthropic.com/news/contextual-retrieval) | S | Correctness, abstention, cost and latency side by side |
| 7 | Run the faithfulness check in the app, with a local judge, after checking it against human labels | It worked offline ([EVALUATION.md](EVALUATION.md)), but with a large hosted model | [ARES](https://arxiv.org/abs/2311.09476), [Ragas](https://arxiv.org/abs/2309.15217) | M | Agreement with hand labels, added delay, false warnings |
| 8 | Visual page retrieval | Facts in charts and complex layouts | [ColPali](https://arxiv.org/abs/2407.01449) | L | Page recall on `table` questions the text pipeline misses |

## What the literature warns about

- **Small evals mislead.** In [Urbano et al.](https://arxiv.org/pdf/1905.11096), at 50 topics the bootstrap-shift test ran at 0.059 false positives against a nominal 0.05. That study tested p-values, not intervals, but it is a reason not to over-read a narrow win, especially on small subsets by question type.
- **Many comparisons.** Every extra ablation row or subset is another chance of a lucky result. This is standard statistics rather than a finding of the sources above.
- **LLM judges are biased.** [Zheng et al.](https://arxiv.org/abs/2306.05685) name position, verbosity and self-enhancement bias, although agreement with humans exceeded 80% in their chat setting. [Wang et al.](https://arxiv.org/abs/2305.17926) showed that swapping answer order can change the ranking (both abstract only).
- **Retrieval success is not answer success.** A retrieved page may still be insufficient, and models may answer anyway ([Joren et al.](https://arxiv.org/abs/2411.06037)).
- **Results do not transfer automatically.** Gains on web-search or multi-hop benchmarks may not hold on filings; decomposition is one case where two papers, on different datasets, point opposite ways.
- **Value matching is narrow.** (Our own caveat.) It can pass an answer that has the right number with the wrong reasoning, or fail a correct one in a different unit.

## References

- Ammann, Golde, Akbik. Question Decomposition for Retrieval-Augmented Generation. ACL SRW 2025. <https://arxiv.org/abs/2507.00355>
- Anthropic. Introducing Contextual Retrieval. Engineering blog, 2024. <https://www.anthropic.com/news/contextual-retrieval>
- BAAI. bge-small-en-v1.5 model card. Hugging Face. <https://huggingface.co/BAAI/bge-small-en-v1.5>
- Chen et al. FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP 2021. <https://arxiv.org/abs/2109.00122>
- Choe, Kim, Jung. Hierarchical Retrieval with Evidence Curation for Open-Domain Financial QA. Findings of ACL 2025. <https://arxiv.org/abs/2505.20368>
- Cormack, Clarke, Büttcher. Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. SIGIR 2009. <http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf>
- Edge et al. From Local to Global: A Graph RAG Approach to Query-Focused Summarization. arXiv 2024. <https://arxiv.org/abs/2404.16130>
- Es et al. Ragas: Automated Evaluation of Retrieval Augmented Generation. arXiv 2023. <https://arxiv.org/abs/2309.15217>
- Faysse et al. ColPali: Efficient Document Retrieval with Vision Language Models. ICLR 2025. <https://arxiv.org/abs/2407.01449>
- Gao et al. Precise Zero-Shot Dense Retrieval without Relevance Labels. arXiv 2022. <https://arxiv.org/abs/2212.10496>
- Islam et al. FinanceBench: A New Benchmark for Financial Question Answering. arXiv 2023. <https://arxiv.org/abs/2311.11944>
- Joren et al. Sufficient Context: A New Lens on RAG Systems. arXiv 2024. <https://arxiv.org/abs/2411.06037>
- Khattab, Zaharia. ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. SIGIR 2020. <https://arxiv.org/abs/2004.12832>
- Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020. <https://arxiv.org/abs/2005.11401>
- Liu et al. Lost in the Middle: How Language Models Use Long Contexts. TACL 2023. <https://arxiv.org/abs/2307.03172>
- Lumer et al. Rethinking Retrieval: From Traditional RAG to Agentic and Non-Vector Reasoning Systems in the Financial Domain. arXiv 2025. <https://arxiv.org/abs/2511.18177>
- Ma et al. Query Rewriting for Retrieval-Augmented Large Language Models. EMNLP 2023. <https://arxiv.org/abs/2305.14283>
- Nogueira, Cho. Passage Re-ranking with BERT. arXiv 2019. <https://arxiv.org/abs/1901.04085>
- Rebedea et al. NeMo Guardrails: A Toolkit for Controllable and Safe LLM Applications with Programmable Rails. EMNLP 2023 (demo). <https://arxiv.org/abs/2310.10501>
- Robertson, Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR, 2009. <https://staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf>
- Saad-Falcon et al. ARES: An Automated Evaluation Framework for RAG Systems. NAACL 2024. <https://arxiv.org/abs/2311.09476>
- Urbano, Lima, Hanjalic. Statistical Significance Testing in Information Retrieval. SIGIR 2019. <https://arxiv.org/abs/1905.11096>
- Wang, P. et al. Large Language Models are not Fair Evaluators. arXiv 2023. <https://arxiv.org/abs/2305.17926>
- Wang, X. et al. Searching for Best Practices in Retrieval-Augmented Generation. arXiv 2024. <https://arxiv.org/abs/2407.01219>
- Xiao et al. C-Pack: Packed Resources For General Chinese Embeddings. SIGIR 2024. <https://arxiv.org/abs/2309.07597>
- Yepes et al. Financial Report Chunking for Effective Retrieval Augmented Generation. arXiv 2024. <https://arxiv.org/abs/2402.05131>
- Zheng et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks. <https://arxiv.org/abs/2306.05685>
