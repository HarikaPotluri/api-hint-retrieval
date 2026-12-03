**KG near-miss repair** (Coverage@20; langchain, yolo; n=260). HS = near-miss hint (right class, wrong member). † vs HS, ‡ vs HS+API-PRF, p<0.05.

| Retriever | H1 prose | HS near-miss | HS+API-PRF | HS+KG-repair | H3 oracle |
|---|---|---|---|---|---|
| bm25 | 0.389 | 0.445 | 0.472 | 0.453 | 0.579 |
| dense | 0.344 | 0.391 | 0.389 | 0.394 | 0.427 |
| hybrid | 0.460 | 0.513 | 0.489 | 0.518 | 0.620 |
