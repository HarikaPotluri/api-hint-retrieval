"""Extended experiments: near-miss hints (HS), API-PRF mitigation, optional stronger models.

    # CPU, default small model (same as the baseline run)
    python run_extended.py --domains yolo godot langchain

    # GPU (Kaggle/Colab): stronger dense model + cross-encoder reranker, all domains
    python run_extended.py --domains yolo godot langchain laravel angular \
        --dense-model jinaai/jina-embeddings-v2-base-code --doc-len 512 \
        --reranker BAAI/bge-reranker-base --tag gpu

Writes results/per_query_ext_<domain>_<tag>.json with the same schema as run_experiment.py.
Levels: H0 H1 H2 H3 HM (baseline), HS (near-miss sibling hint),
        H0+PRF H1+PRF H2+PRF (API-name pseudo-relevance feedback).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from run_experiment import DENSE_PREFIX, evaluate, load_domain
from src import metrics as M
from src.expansion import CorpusVocab, api_prf, near_miss_variants
from src.hints import build_variants, identifiers
from src.retrievers import BM25Retriever, DenseRetriever, rrf

RESULTS = Path(__file__).parent / "results"
DEPTH, EVAL_K, PRF_K = 100, 50, 10
PREFIXES = {"BAAI/bge-small-en-v1.5": DENSE_PREFIX, "BAAI/bge-base-en-v1.5": DENSE_PREFIX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["yolo", "godot", "langchain"])
    ap.add_argument("--dense-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--doc-len", type=int, default=256)
    ap.add_argument("--reranker", default=None, help="cross-encoder to rerank hybrid top-50")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="cpu")
    args = ap.parse_args()

    for domain in args.domains:
        t0 = time.time()
        queries, nq, doc_ids, docs = load_domain(domain)
        text = dict(zip(doc_ids, docs))
        print(f"[{domain}] {len(queries)} queries, {len(docs)} docs", flush=True)
        vocab = CorpusVocab(docs)
        variants = build_variants(queries)
        variants["HS"] = near_miss_variants(queries, vocab)
        print(f"[{domain}] vocab {len(vocab.df)} identifiers ({time.time() - t0:.0f}s)", flush=True)

        bm25 = BM25Retriever(doc_ids, docs)
        dense = DenseRetriever(args.dense_model, doc_ids, docs, cache_key=f"freshstack_{domain}",
                               query_prefix=PREFIXES.get(args.dense_model, ""), max_seq_length=args.doc_len,
                               device=args.device)
        reranker = None
        if args.reranker:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder(args.reranker, device=args.device, max_length=512)
        qids = [q["query_id"] for q in queries]
        titles = {q["query_id"]: q["title"] for q in queries}

        def run_level(texts_by_qid):
            texts = [texts_by_qid[q] for q in qids]
            b = dict(zip(qids, bm25.search(texts, DEPTH)))
            d = dict(zip(qids, dense.search(texts, DEPTH)))
            h = {q: rrf([b[q], d[q]], DEPTH) for q in qids}
            res = {"bm25": evaluate({q: r[:EVAL_K] for q, r in b.items()}, nq),
                   "dense": evaluate({q: r[:EVAL_K] for q, r in d.items()}, nq),
                   "hybrid": evaluate({q: r[:EVAL_K] for q, r in h.items()}, nq)}
            if reranker is not None:
                rr = {}
                for q, t in zip(qids, texts):
                    cand = h[q][:EVAL_K]
                    scores = reranker.predict([(t[:2000], text[c][:2000]) for c in cand], batch_size=32)
                    rr[q] = [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])]
                res["rerank"] = evaluate(rr, nq)
            res["stats"] = {"avg_chars": sum(map(len, texts)) / len(texts),
                            "avg_identifiers": sum(len(identifiers(t)) for t in texts) / len(texts)}
            return res, h

        out = {"domain": domain, "n_queries": len(queries), "n_docs": len(docs),
               "dense_model": args.dense_model, "reranker": args.reranker, "levels": {}}
        hybrid_runs = {}
        for level in ["H0", "H1", "H2", "H3", "HM", "HS"]:
            out["levels"][level], hybrid_runs[level] = run_level(variants[level])
            print(f"[{domain}] {level:7s} cov@20 " + " ".join(
                f"{s}={M.mean(out['levels'][level][s]['coverage@20']):.3f}"
                for s in out["levels"][level] if s != "stats"), flush=True)

        for base in ["H0", "H1", "H2"]:
            for name, filt in [("PRFnaive", False), ("PRF", True)]:
                lvl = f"{base}+{name}"
                expanded = {q: api_prf(variants[base][q], titles[q],
                                       [text[d] for d in hybrid_runs[base][q][:PRF_K]], vocab,
                                       filtered=filt) for q in qids}
                variants[lvl] = expanded
                out["levels"][lvl], _ = run_level(expanded)
                print(f"[{domain}] {lvl:12s} cov@20 " + " ".join(
                    f"{s}={M.mean(out['levels'][lvl][s]['coverage@20']):.3f}"
                    for s in out["levels"][lvl] if s != "stats"), flush=True)

        json.dump(out, open(RESULTS / f"per_query_ext_{domain}_{args.tag}.json", "w"), indent=1)
        json.dump(variants, open(RESULTS / f"variants_ext_{domain}.json", "w", encoding="utf-8"), indent=1)
        print(f"[{domain}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
