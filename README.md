# How Much Do You Need to Know? API-Hint Sensitivity in Technical-Documentation Retrieval

Developers ask about software in very different ways. Some paste a stack trace, some name the exact method, and some only describe what they want. This project measures **how much API vocabulary a query needs before retrieval over technical documentation works**, and how lexical, dense and hybrid retrievers differ in that sensitivity.

It builds on the [FreshStack](https://arxiv.org/abs/2504.13128) benchmark (NeurIPS 2025 Datasets & Benchmarks): real Stack Overflow questions over recent, niche codebases, with nugget-level relevance judgments.

![Hint-sensitivity crossover](results/fig_crossover.png)

<!-- RESULTS_TABLE -->

## Research questions
- **RQ1, hint sensitivity:** How does retrieval quality change as a query carries more or fewer API names?
- **RQ2, hint coverage:** What fraction of the facts (nuggets) an answer needs are retrieved at each hint level?
- **RQ3, robustness:** What happens when the API hint is *misleading*?

## Hint levels
Every level is derived deterministically from the same original question (rule-based, no LLM paraphrasing, so there are no paraphrase confounds):

| Level | Query contains |
|---|---|
| **H0** no hint | Prose only, with code and every API-like identifier removed |
| **H1** prose | Prose only, keeping identifiers mentioned in the prose |
| **H2** original | The question as asked, including pasted code |
| **H3** oracle | Original plus the API identifiers used in the accepted answer (upper bound: "the user knows which API to look up") |
| **HM** misleading | Prose plus API identifiers from a *different* question's answer |

## Retrievers
- **BM25** (`bm25s`), with code-aware tokenization: identifiers are kept whole *and* split on `.`, `_` and camelCase.
- **Dense:** `BAAI/bge-small-en-v1.5`. Docs are truncated to 256 tokens and queries to 512.
- **Hybrid:** reciprocal rank fusion (k = 60) of the top 100 from each.

## Metrics
FreshStack definitions, re-implemented in [`src/metrics.py`](src/metrics.py): **Coverage@20** (fraction of a question's nuggets supported in the top 20), **Recall@50**, and **α-nDCG@10** (α = 0.5). Significance uses paired randomization tests (10k permutations) on per-query scores.

## Run it
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use .venv/bin/activate on macOS/Linux
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt gradio
python run_experiment.py --domains yolo godot langchain   # CPU: about 1 h per 50k docs
python make_report.py                                     # table + figure in results/
python app.py                                             # interactive explorer at http://127.0.0.1:7860
```

## Interactive prototype
`app.py` is a Gradio app. Pick a real FreshStack question, switch hint levels, and watch the three retrievers' top 10 change side by side. Results that support a gold nugget are marked, along with per-system coverage. You can also type your own question.

## Limitations and next steps
- The dense model is small (bge-small) because everything runs on CPU. Next: a code-specific embedder (for example jina-code or nomic-embed-code) and a cross-encoder reranker.
- The HM hints come from the same domain, so they often still share common APIs with the real answer. Next: harder near-miss hints (deprecated or wrong-version names, sibling methods).
- The H3 oracle uses identifiers from the accepted answer, so it is an upper bound, not a realistic query.
- Domains so far are yolo, godot and langchain. laravel and angular (117k docs) need a GPU.
- Downstream impact on code generation (does better retrieval produce better answers?) is not yet measured.
