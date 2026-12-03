"""Run BM25 / dense / hybrid retrieval over FreshStack at every hint level.

Usage:
    python run_experiment.py --domains yolo godot langchain
Outputs per-query scores to results/per_query_<domain>.json and a summary CSV.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import datasets

from src import metrics as M
from src.hints import build_variants, identifiers
from src.retrievers import BM25Retriever, DenseRetriever, rrf

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)
LEVELS = ["H0", "H1", "H2", "H3", "HM"]
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_PREFIX = "Represent this sentence for searching relevant passages: "
DEPTH = 100   # candidates per retriever fed into fusion
EVAL_K = 50


def load_domain(domain: str):
    qds = datasets.load_dataset("freshstack/queries-oct-2024", domain)["test"]
    cds = datasets.load_dataset("freshstack/corpus-oct-2024", domain)
    cds = cds[list(cds.keys())[0]]
    queries, nq = [], {}
    for r in qds:
        queries.append({"query_id": r["query_id"], "title": r["query_title"],
                        "body": r["query_text"], "answer": r["answer_text"]})
        nq[r["query_id"]] = {n["_id"]: set(n["relevant_corpus_ids"]) for n in r["nuggets"]}
    return queries, nq, list(cds["_id"]), list(cds["text"])


def evaluate(run, nq):
    return {
        "alpha_ndcg@10": M.alpha_ndcg_at_k(run, nq, 10),
        "coverage@20": M.coverage_at_k(run, nq, 20),
        "recall@50": M.recall_at_k(run, nq, 50),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["yolo", "godot", "langchain"])
    args = ap.parse_args()

    for domain in args.domains:
        t0 = time.time()
        queries, nq, doc_ids, docs = load_domain(domain)
        print(f"[{domain}] {len(queries)} queries, {len(docs)} docs")
        variants = build_variants(queries)
        json.dump(variants, open(RESULTS / f"variants_{domain}.json", "w", encoding="utf-8"), indent=1)

        bm25 = BM25Retriever(doc_ids, docs)
        dense = DenseRetriever(DENSE_MODEL, doc_ids, docs, cache_key=f"freshstack_{domain}",
                               query_prefix=DENSE_PREFIX)
        print(f"[{domain}] indexes ready in {time.time() - t0:.0f}s")

        out = {"domain": domain, "n_queries": len(queries), "n_docs": len(docs), "levels": {}}
        for level in LEVELS:
            qids = [q["query_id"] for q in queries]
            texts = [variants[level][qid] for qid in qids]
            b = dict(zip(qids, bm25.search(texts, DEPTH)))
            d = dict(zip(qids, dense.search(texts, DEPTH)))
            h = {qid: rrf([b[qid], d[qid]], EVAL_K) for qid in qids}
            stats = {
                "avg_chars": sum(map(len, texts)) / len(texts),
                "avg_identifiers": sum(len(identifiers(t)) for t in texts) / len(texts),
            }
            out["levels"][level] = {
                "stats": stats,
                "bm25": evaluate({q: r[:EVAL_K] for q, r in b.items()}, nq),
                "dense": evaluate({q: r[:EVAL_K] for q, r in d.items()}, nq),
                "hybrid": evaluate(h, nq),
            }
            summ = {s: round(M.mean(out["levels"][level][s]["coverage@20"]), 3) for s in ["bm25", "dense", "hybrid"]}
            print(f"[{domain}] {level} coverage@20 {summ}  idents/query={stats['avg_identifiers']:.1f}")
        json.dump(out, open(RESULTS / f"per_query_{domain}.json", "w"), indent=1)
        print(f"[{domain}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
