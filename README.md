# How Much Do You Need to Know? API-Hint Sensitivity in Technical-Documentation Retrieval

Developers ask about software in very different ways. Some paste a stack trace, some name the exact method, and some only describe what they want. This project measures **how much API vocabulary a query needs before retrieval over technical documentation works**, and how lexical, dense and hybrid retrievers differ in that sensitivity.

It builds on the [FreshStack](https://arxiv.org/abs/2504.13128) benchmark (NeurIPS 2025 Datasets & Benchmarks): real Stack Overflow questions over recent, niche codebases, with nugget-level relevance judgments.

![Hint-sensitivity crossover](results/fig_crossover.png)

## Key findings (FreshStack yolo, godot and langchain; 359 questions; CPU models)
1. **Which retriever wins flips with the question's API vocabulary.** With no API names (H0), dense retrieval beats BM25 by 6.5 points of Coverage@20 (p < 0.01). The two tie at about 3–4 API names (H1, p = 0.67). BM25 leads by 6 points on the original questions (p = 0.01) and by 12 points with the exact API named (H3, p < 0.001).
2. **BM25 is about 2.4× as hint-sensitive as dense retrieval:** +0.32 vs +0.13 Coverage@20 from H0 to H3. **Hybrid fusion is significantly best at every hint level.**
3. **Partial API knowledge still helps.** A *near-miss* hint (the right class with the wrong member, e.g. `move_and_collide` for `move_and_slide`) significantly improves every retriever over prose alone (+4 to +6 points). An unrelated API hint slightly hurts, though not significantly.
4. **Selective API-PRF helps lexical search on novice questions without hurting experts, but adds little to hybrid retrieval.** Mining API names from the top-ranked docs and injecting them only when the query has none raises BM25 on hint-free questions by +9.2 points (p < 0.001), closing 28% of its gap to the oracle. Gains for dense (+0.6, p = 0.65) and hybrid (+1.3, p = 0.38) are not significant. Applied to everyone, expansion hurts queries that already contain API names (hybrid −3.4, p < 0.05).
5. **Filtering helps but is not sufficient.** Naive identifier feedback drifts toward URLs, file names and generic terms, and in YOLO it even lowers hybrid coverage. Filtering reduces the damage on queries that already name APIs.
6. **Caveat:** in the *unmodified* questions, the number of API names a developer wrote does not predict BM25's advantage (ρ ≈ 0). Real questions with few identifiers still carry lexical signals such as error messages and code fragments, which is why the controlled hint levels are needed.

> **Correction (2026-12-04):** an earlier version of the expansion code re-inserted each question's *original* title into H0 queries, which leaked API names back in and inflated the API-PRF results (previously reported as +6.6 points for hybrid). This has been fixed (`src/expansion.py: inject_terms`), all PRF experiments have been re-run, and a regression test now guards against it (`tests/test_no_hint_leak.py`). Findings 1–3 were never affected.

**Table 1.** Retrieval on FreshStack (godot, langchain, yolo; 359 queries) as API hints in the query vary. Micro-averaged over queries. Best per row and metric in **bold**; † = best is significantly better than the runner-up (paired randomization test, p < 0.05). Δ row = sensitivity (H3 − H0).

| Hint level | BM25 COV@20 | Dense (bge-small) COV@20 | Hybrid (RRF) COV@20 | BM25 REC@50 | Dense (bge-small) REC@50 | Hybrid (RRF) REC@50 |
|---|---|---|---|---|---|---|
| H0 no hint | 0.218 | 0.284 | **0.334**† | 0.139 | 0.153 | **0.192**† |
| H1 prose only | 0.349 | 0.338 | **0.439**† | 0.212 | 0.188 | **0.269**† |
| H2 original | 0.430 | 0.367 | **0.503**† | 0.283 | 0.202 | **0.317**† |
| H3 oracle API | 0.541 | 0.418 | **0.592**† | 0.354 | 0.226 | **0.385**† |
| HM misleading | 0.342 | 0.318 | **0.417**† | 0.203 | 0.172 | **0.245**† |
| *Δ sensitivity (H3−H0)* | +0.322 | +0.134 | +0.258 | +0.215 | +0.073 | +0.193 |

α-nDCG@10 (same setting): H0 no hint: BM25 0.077, Dense 0.107, Hybrid 0.130; H1 prose only: BM25 0.147, Dense 0.129, Hybrid 0.192; H2 original: BM25 0.208, Dense 0.150, Hybrid 0.222; H3 oracle API: BM25 0.275, Dense 0.179, Hybrid 0.276; HM misleading: BM25 0.144, Dense 0.112, Hybrid 0.162

**Table 2.** Robustness to wrong API hints (Coverage@20; FreshStack godot, langchain, yolo; n=359). HM = identifiers from another question's answer; HS = near-miss *siblings* of the true answer's APIs (same class/prefix, different member). Δ vs H1 prose; † p<0.05 (paired randomization).

| Retriever | H1 prose | HM misleading | Δ | HS near-miss | Δ |
|---|---|---|---|---|---|
| BM25 | 0.349 | 0.342 | -0.007 | 0.404 | +0.055† |
| Dense | 0.338 | 0.318 | -0.021 | 0.373 | +0.035† |
| Hybrid | 0.439 | 0.417 | -0.022 | 0.480 | +0.042† |

**Table 3.** API-name pseudo-relevance feedback (API-PRF) as a mitigation (Coverage@20; godot, langchain, yolo; n=359). API identifiers are mined from the hybrid top-10 and injected into the query; no labels or LLM. *Naive* = any identifier-like token (10 terms); *filtered* = code identifiers only, no hosts/file names/acronyms, rarer terms, ≤5. *Selective* = apply filtered API-PRF only when the query contains no API identifiers (decided from the query alone). Gap closed (filtered) = (PRF − base) / (H3 oracle − base). † differs from base, p<0.05.

| Retriever | Level | Base | +naive PRF | Δ | +filtered API-PRF | Δ | Gap closed | +selective | Δ |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | H0 | 0.218 | 0.303 | +0.084† | 0.310 | +0.092† | +28% | 0.310 | +0.092† |
| BM25 | H1 | 0.349 | 0.384 | +0.035† | 0.398 | +0.049† | +25% | 0.368 | +0.019† |
| BM25 | H2 | 0.430 | 0.426 | -0.003 | 0.444 | +0.015 | +13% | 0.435 | +0.005 |
| Dense | H0 | 0.284 | 0.295 | +0.011 | 0.290 | +0.006 | +5% | 0.290 | +0.006 |
| Dense | H1 | 0.338 | 0.353 | +0.014 | 0.355 | +0.016 | +20% | 0.343 | +0.005 |
| Dense | H2 | 0.367 | 0.358 | -0.009 | 0.364 | -0.003 | -6% | 0.369 | +0.002 |
| Hybrid | H0 | 0.334 | 0.341 | +0.007 | 0.347 | +0.013 | +5% | 0.347 | +0.013 |
| Hybrid | H1 | 0.439 | 0.409 | -0.030† | 0.425 | -0.014 | -9% | 0.440 | +0.002 |
| Hybrid | H2 | 0.503 | 0.448 | -0.055† | 0.469 | -0.034† | -38% | 0.502 | -0.000 |

**Table 4.** Natural hint variation: unmodified questions (H2) grouped by how many API identifiers the developer wrote. Positive = BM25 covers more nuggets than dense. Spearman ρ = -0.01 (p = 0.866, n = 359).

| API identifiers in question | Questions | BM25 − Dense (Coverage@20) | BM25 wins | Dense wins |
|---|---|---|---|---|
| 0–5 | 85 | +0.045 | 27 | 20 |
| 6–10 | 61 | +0.085 | 22 | 12 |
| 11–20 | 89 | +0.069 | 25 | 19 |
| 21–40 | 85 | +0.067 | 26 | 13 |
| 41+ | 39 | +0.043 | 11 | 9 |

![Natural variation](results/fig_natural.png)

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
| **HS** near-miss | Prose plus *sibling* identifiers of the true answer's APIs (same class or prefix, different member) |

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
python run_extended.py --domains yolo godot langchain      # near-miss hints + API-PRF mitigation
python make_report.py && python make_ext_report.py         # tables + figures in results/
python app.py                                             # interactive explorer at http://127.0.0.1:7860
```

## Interactive prototype
`app.py` is a Gradio app. Pick a real FreshStack question, switch hint levels, and watch the three retrievers' top 10 change side by side. Results that support a gold nugget are marked, along with per-system coverage. You can also type your own question.

## Limitations and next steps
- The dense model is small (bge-small) because everything runs on CPU. Next: a code-specific embedder (for example jina-code or nomic-embed-code) and a cross-encoder reranker.
- Next for misleading hints: deprecated and wrong-version API names (Angular 16 vs 18, YOLO v5 vs v8).
- An LLM-based API-name prediction baseline (HyDE-style) to compare against API-PRF. Related prior work to compare: NLP2API (Rahman & Roy, ICSME 2018).
- The H3 oracle uses identifiers from the accepted answer, so it is an upper bound, not a realistic query.
- Domains so far are yolo, godot and langchain. laravel and angular (117k docs) need a GPU.
- Downstream impact on code generation (does better retrieval produce better answers?) is not yet measured.
