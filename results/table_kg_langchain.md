**KG-guided expansion, langchain** (Coverage@20; selective: only queries with no API names are expanded). † vs base, ‡ vs API-PRF, p<0.05 (paired randomization).

| Level | Retriever | Base | API-PRF | KG-PRF | KG-only (no member-of) | H3 oracle |
|---|---|---|---|---|---|---|
| H0 | bm25 | 0.202 | 0.332† | 0.271†‡ | 0.277†‡ | 0.595 |
| H0 | dense | 0.309 | 0.304 | 0.307 | 0.306 | 0.461 |
| H0 | hybrid | 0.351 | 0.368 | 0.353 | 0.355 | 0.643 |
| H1 | bm25 | 0.383 | 0.402† | 0.394 | 0.394 | 0.595 |
| H1 | dense | 0.367 | 0.368 | 0.369 | 0.369 | 0.461 |
| H1 | hybrid | 0.481 | 0.479 | 0.481 | 0.482 | 0.643 |
| H2 | bm25 | 0.489 | 0.495 | 0.495 | 0.495 | 0.595 |
| H2 | dense | 0.405 | 0.404 | 0.406 | 0.406 | 0.461 |
| H2 | hybrid | 0.576 | 0.574 | 0.575 | 0.575 | 0.643 |
