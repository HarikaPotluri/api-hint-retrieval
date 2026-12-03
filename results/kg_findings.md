# API knowledge graph: exploratory results (updated 2026-12-04)

The graph is built automatically from each FreshStack corpus (`src/apikg.py`):
- **Python source** for LangChain and YOLO, parsed with `ast`, with a regex fallback for partial files.
- **Godot's XML class reference** (`doc/classes/*.xml`): classes, inherits, methods, members and signals.

| Domain | Classes | Functions | Member names | member-of edges | inherits edges |
|---|---|---|---|---|---|
| LangChain (Python) | 13,130 | 12,119 | 8,410 | 36,193 | 13,603 |
| YOLO (Python) | 6,223 | 13,495 | 21,753 | 31,501 | 5,111 |
| Godot (XML class ref.) | 900 | 206 | 9,504 | 13,027 | 843 |

## 1. The KG as a filter for expansion terms (H0, LangChain, n=203): negative
Restricting feedback terms to API entities defined in the graph is **worse** than plain API-PRF for BM25 (Coverage@20 0.271 vs 0.332, p<0.05) and has no effect for hybrid (0.353 vs base 0.351). Useful names from notebooks and docs get discarded. See `table_kg_langchain.md`.

## 2. KG near-miss repair (HS, all 3 domains, n=359): a modest, significant BM25 gain
Near-miss queries name the right class but the wrong member. KG-repair adds *other members of the named classes and their base classes* that appear in the first-pass results. It uses no answer information.

| Coverage@20 | HS | HS+API-PRF | HS+KG-repair | H3 oracle |
|---|---|---|---|---|
| BM25 (all 359) | .404 | .434† | .414† | .541 |
| Hybrid (all 359) | .480 | .468 | .486 | .592 |
| BM25 (92 changed) | .548 | .578 | **.585 (p=.03)** | .654 |
| Hybrid (92 changed) | .637 | .637 | .657 (p=.52) | .734 |

- The repair changed the results of 92 queries: Godot 33, LangChain 49, YOLO 10.
- It significantly improves BM25. It is not significantly better than generic API-PRF for BM25 (p = .81).
- It is safer for hybrid: API-PRF lowers hybrid on near-miss queries (.480 → .468), while repair does not (→ .486). Neither difference is significant.
- Example: *"Do LOWER results from Chroma's similarity_with_score mean HIGHER accuracy?"* gets `similarity_search_with_score_by_vector`, the real method name.

**Next:** graphs for Angular (TypeScript) and Laravel (PHP), version and deprecation edges for wrong-version hints, and a stronger dense model.
