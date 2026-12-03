# API knowledge graph: exploratory results (2026-12-04)

The graph is built automatically from the Python source in each FreshStack corpus (`src/apikg.py`). Nodes are classes, functions and methods. Edges are member-of, inherits-from and defined-in.

| Domain | Files parsed (AST / regex fallback) | Classes | Functions | Method names | member-of edges | inherits edges |
|---|---|---|---|---|---|---|
| LangChain | 9,544 / 2,412 | 13,130 | 12,119 | 8,410 | 36,193 | 13,603 |
| YOLO | 2,657 / 1,358 | 6,223 | 13,495 | 21,753 | 31,501 | 5,111 |

## 1. The KG as a filter for expansion terms (H0, LangChain, n=203): negative

Restricting feedback terms to API entities defined in the graph is **worse** than plain API-PRF for BM25 (Coverage@20 0.271 vs 0.332, p<0.05) and has no effect for hybrid (0.353 vs base 0.351). The filter discards useful names that appear in notebooks and docs but are not defined in the Python source. See `table_kg_langchain.md`.

## 2. KG near-miss repair (HS, LangChain + YOLO, n=260): promising, underpowered

Near-miss queries name the right class but the wrong member. KG-repair adds *other members of the named classes* that appear in the first-pass results. It uses no answer information.

| Coverage@20 | HS | HS+API-PRF | HS+KG-repair | H3 oracle |
|---|---|---|---|---|
| BM25 (all 260) | .445 | .472 | .453 | .579 |
| Hybrid (all 260) | .513 | .489 | .518 | .620 |
| BM25 (37 changed) | .561 | .586 | .615 (p=.25) | .655 |
| Hybrid (37 changed) | .588 | .602 | .618 (p=.59) | .706 |

- The repair fires only when the graph recognizes a named class (58 of 260 queries). Its results changed for 37.
- On those 37 it moves every retriever toward the oracle, but **no difference is significant**. Against API-PRF on the full set, hybrid is p = 0.08.
- Unlike generic API-PRF, which lowers hybrid on near-miss queries (−2.4), KG-repair does not hurt.
- Example: *"Do LOWER results from Chroma's similarity_with_score mean HIGHER accuracy?"* gets `similarity_search_with_score_by_vector`, the real method name.

**Next:** graphs for the other domains (Godot's XML class reference, Angular's TypeScript, Laravel's PHP) to reach enough repairable questions for a powered test, plus version and deprecation edges for wrong-version hints.
