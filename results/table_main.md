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
