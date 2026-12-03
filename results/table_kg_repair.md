**KG near-miss repair** (Coverage@20; godot, langchain, yolo; n=359). HS = near-miss hint (right class, wrong member). † vs HS, ‡ vs HS+API-PRF, p<0.05.

| Retriever | H1 prose | HS near-miss | HS+API-PRF | HS+KG-repair | H3 oracle |
|---|---|---|---|---|---|
| bm25 | 0.349 | 0.404 | 0.434† | 0.414† | 0.541 |
| dense | 0.338 | 0.373 | 0.371 | 0.373 | 0.418 |
| hybrid | 0.439 | 0.480 | 0.468 | 0.486 | 0.592 |
