**Table 2.** Robustness to wrong API hints (Coverage@20; FreshStack godot, langchain, yolo; n=359). HM = identifiers from another question's answer; HS = near-miss *siblings* of the true answer's APIs (same class/prefix, different member). Δ vs H1 prose; † p<0.05 (paired randomization).

| Retriever | H1 prose | HM misleading | Δ | HS near-miss | Δ |
|---|---|---|---|---|---|
| BM25 | 0.349 | 0.342 | -0.007 | 0.404 | +0.055† |
| Dense | 0.338 | 0.318 | -0.021 | 0.373 | +0.035† |
| Hybrid | 0.439 | 0.417 | -0.022 | 0.480 | +0.042† |
