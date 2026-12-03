"""Retrieval metrics for FreshStack-style nugget judgments.

Re-implemented (no pyndeval / pytrec_eval dependency) following the FreshStack
reference definitions:
  * Coverage@k  - fraction of a query's nuggets supported by >=1 doc in top-k
  * Recall@k    - fraction of query-level relevant docs (relevant to any nugget) in top-k
  * alpha-nDCG@k - novelty-aware nDCG with nuggets as subtopics (alpha = 0.5)

All functions return a dict {query_id: score} so callers can do paired
significance tests; use `mean()` for the aggregate.
"""
from __future__ import annotations

import math
from typing import Dict, List

Run = Dict[str, List[str]]                 # qid -> ranked doc ids
NuggetQrels = Dict[str, Dict[str, set]]    # qid -> nugget_id -> set(relevant doc ids)


def coverage_at_k(run: Run, nq: NuggetQrels, k: int) -> Dict[str, float]:
    out = {}
    for qid, nuggets in nq.items():
        top = set(run.get(qid, [])[:k])
        if not nuggets:
            continue
        covered = sum(1 for docs in nuggets.values() if docs & top)
        out[qid] = covered / len(nuggets)
    return out


def recall_at_k(run: Run, nq: NuggetQrels, k: int) -> Dict[str, float]:
    out = {}
    for qid, nuggets in nq.items():
        rel = set().union(*nuggets.values()) if nuggets else set()
        if not rel:
            continue
        top = set(run.get(qid, [])[:k])
        out[qid] = len(rel & top) / len(rel)
    return out


def _alpha_dcg(ranking: List[str], nuggets: Dict[str, set], k: int, alpha: float) -> float:
    seen = {n: 0 for n in nuggets}
    score = 0.0
    for i, doc in enumerate(ranking[:k]):
        gain = 0.0
        for n, docs in nuggets.items():
            if doc in docs:
                gain += (1 - alpha) ** seen[n]
                seen[n] += 1
        score += gain / math.log2(i + 2)
    return score


def _ideal_ranking(nuggets: Dict[str, set], k: int, alpha: float) -> List[str]:
    """Greedy ideal ranking (standard approximation used by ndeval)."""
    pool = set().union(*nuggets.values()) if nuggets else set()
    seen = {n: 0 for n in nuggets}
    ranking = []
    for _ in range(min(k, len(pool))):
        best, best_gain = None, -1.0
        for doc in pool:
            g = sum((1 - alpha) ** seen[n] for n, d in nuggets.items() if doc in d)
            if g > best_gain:
                best, best_gain = doc, g
        ranking.append(best)
        pool.discard(best)
        for n, d in nuggets.items():
            if best in d:
                seen[n] += 1
    return ranking


def alpha_ndcg_at_k(run: Run, nq: NuggetQrels, k: int, alpha: float = 0.5) -> Dict[str, float]:
    out = {}
    for qid, nuggets in nq.items():
        if not nuggets or not any(nuggets.values()):
            continue
        ideal = _alpha_dcg(_ideal_ranking(nuggets, k, alpha), nuggets, k, alpha)
        out[qid] = _alpha_dcg(run.get(qid, []), nuggets, k, alpha) / ideal if ideal > 0 else 0.0
    return out


def mean(scores: Dict[str, float]) -> float:
    return sum(scores.values()) / len(scores) if scores else 0.0
