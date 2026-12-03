**Table 3.** API-name pseudo-relevance feedback (API-PRF) as a mitigation (Coverage@20; godot, langchain, yolo; n=359). API identifiers are mined from the hybrid top-10 and injected into the query; no labels or LLM. *Naive* = any identifier-like token (10 terms); *filtered* = code identifiers only, no hosts/file names/acronyms, rarer terms, ≤5. *Selective* = apply filtered API-PRF only when the query contains no API identifiers (decided from the query alone). Gap closed (filtered) = (PRF − base) / (H3 oracle − base). † differs from base, p<0.05.

| Retriever | Level | Base | +naive PRF | Δ | +filtered API-PRF | Δ | Gap closed | +selective | Δ |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | H0 | 0.218 | 0.323 | +0.105† | 0.354 | +0.136† | +42% | 0.354 | +0.136† |
| BM25 | H1 | 0.349 | 0.384 | +0.035† | 0.398 | +0.049† | +25% | 0.368 | +0.019† |
| BM25 | H2 | 0.430 | 0.426 | -0.003 | 0.444 | +0.015 | +13% | 0.435 | +0.005 |
| Dense | H0 | 0.284 | 0.319 | +0.036† | 0.322 | +0.039† | +29% | 0.322 | +0.039† |
| Dense | H1 | 0.338 | 0.353 | +0.014 | 0.355 | +0.016 | +20% | 0.343 | +0.005 |
| Dense | H2 | 0.367 | 0.358 | -0.009 | 0.364 | -0.003 | -6% | 0.369 | +0.002 |
| Hybrid | H0 | 0.334 | 0.388 | +0.054† | 0.400 | +0.066† | +25% | 0.400 | +0.066† |
| Hybrid | H1 | 0.439 | 0.409 | -0.030† | 0.425 | -0.014 | -9% | 0.440 | +0.002 |
| Hybrid | H2 | 0.503 | 0.448 | -0.055† | 0.469 | -0.034† | -38% | 0.502 | -0.000 |
