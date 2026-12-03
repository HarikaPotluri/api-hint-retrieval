**Table 1.** Retrieval on FreshStack (godot, yolo; 156 queries) as API hints in the query vary. Micro-averaged over queries. Best per row and metric in **bold**; † = best is significantly better than the runner-up (paired randomization test, p < 0.05). Δ row = sensitivity (H3 − H0).

| Hint level | BM25 COV@20 | Dense (bge-small) COV@20 | Hybrid (RRF) COV@20 | BM25 REC@50 | Dense (bge-small) REC@50 | Hybrid (RRF) REC@50 |
|---|---|---|---|---|---|---|
| H0 no hint | 0.239 | 0.251 | **0.313**† | 0.180 | 0.169 | **0.218**† |
| H1 prose only | 0.305 | 0.302 | **0.385**† | 0.234 | 0.194 | **0.282**† |
| H2 original | 0.352 | 0.318 | **0.407**† | 0.295 | 0.193 | **0.300** |
| H3 oracle API | 0.470 | 0.362 | **0.525**† | 0.373 | 0.219 | **0.388** |
| HM misleading | 0.305 | 0.290 | **0.359**† | 0.240 | 0.186 | **0.270**† |
| *Δ sensitivity (H3−H0)* | +0.231 | +0.111 | +0.213 | +0.193 | +0.051 | +0.171 |

α-nDCG@10 (same setting): H0 no hint: BM25 0.077, Dense 0.104, Hybrid 0.123; H1 prose only: BM25 0.121, Dense 0.109, Hybrid 0.172; H2 original: BM25 0.164, Dense 0.124, Hybrid 0.176; H3 oracle API: BM25 0.222, Dense 0.145, Hybrid 0.217; HM misleading: BM25 0.127, Dense 0.094, Hybrid 0.156
