"""Prototype: API knowledge graph (KG) guided expansion vs API-PRF on hint-free questions.

    python run_kg.py --domain langchain

Conditions on H0 (no API names) and, selectively, on H1/H2:
  base        no expansion
  api-prf     filtered identifier PRF (the paper's method)
  kg-prf      feedback terms restricted to API entities defined in the corpus source,
              plus the owning class of unambiguous methods (member-of edge)
  kg-only     same KG filter without the member-of neighbor step (ablation)
Writes results/kg_<domain>.json and prints a summary table with paired randomization tests.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from make_report import paired_randomization as paired_p
from run_experiment import DENSE_MODEL, DENSE_PREFIX, evaluate, load_domain
from src import metrics as M
from src.apikg import APIKG, kg_prf
from src.expansion import CorpusVocab, api_prf
from src.hints import build_variants, identifiers
from src.retrievers import BM25Retriever, DenseRetriever, rrf

RESULTS = Path(__file__).parent / "results"
DEPTH, EVAL_K, PRF_K = 100, 50, 10
SYSTEMS = ["bm25", "dense", "hybrid"]
EXAMPLE = "78503869"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="langchain")
    args = ap.parse_args()
    t0 = time.time()
    queries, nq, doc_ids, docs = load_domain(args.domain)
    text = dict(zip(doc_ids, docs))
    variants = build_variants(queries)
    titles = {q["query_id"]: q["title"] for q in queries}
    qids = [q["query_id"] for q in queries]

    kg = APIKG.from_corpus(doc_ids, docs)
    print(f"[kg] {kg.stats()} ({time.time() - t0:.0f}s)", flush=True)
    df_kg: Counter = Counter()
    for d in docs:
        df_kg.update({r[1] for i in identifiers(d[:4000]) if (r := kg.resolve(i))})
    vocab = CorpusVocab(docs)
    print(f"[kg] entity doc-frequencies ready ({time.time() - t0:.0f}s)", flush=True)

    bm25 = BM25Retriever(doc_ids, docs)
    dense = DenseRetriever(DENSE_MODEL, doc_ids, docs, cache_key=f"freshstack_{args.domain}",
                           query_prefix=DENSE_PREFIX)

    def run(texts_by_qid):
        texts = [texts_by_qid[q] for q in qids]
        b = dict(zip(qids, bm25.search(texts, DEPTH)))
        d = dict(zip(qids, dense.search(texts, DEPTH)))
        h = {q: rrf([b[q], d[q]], DEPTH) for q in qids}
        res = {"bm25": evaluate({q: r[:EVAL_K] for q, r in b.items()}, nq),
               "dense": evaluate({q: r[:EVAL_K] for q, r in d.items()}, nq),
               "hybrid": evaluate({q: r[:EVAL_K] for q, r in h.items()}, nq)}
        return res, h

    out = {"domain": args.domain, "kg": kg.stats(), "levels": {}, "examples": {}}
    for level in ["H0", "H1", "H2", "H3"]:
        base, first = run(variants[level])
        out["levels"][level] = {"base": base}
        if level == "H3":
            continue
        # selective: only expand queries without API identifiers (all of H0)
        expand = {q: not identifiers(variants[level][q]) for q in qids}
        feedback = {q: [text[d] for d in first[q][:PRF_K]] for q in qids}
        conds = {
            "api-prf": lambda q: api_prf(variants[level][q], titles[q], feedback[q], vocab, filtered=True),
            "kg-prf": lambda q: kg_prf(variants[level][q], titles[q], feedback[q], kg, df_kg, len(docs)),
            "kg-only": lambda q: kg_prf(variants[level][q], titles[q], feedback[q], kg, df_kg, len(docs),
                                        neighbors=False),
        }
        for name, fn in conds.items():
            expanded = {q: fn(q) if expand[q] else variants[level][q] for q in qids}
            out["levels"][level][name], _ = run(expanded)
            if level == "H0":
                out["examples"].setdefault(name, {})[EXAMPLE] = expanded.get(EXAMPLE, "")[:300]
        print(f"[{level}] " + " | ".join(
            f"{c}: " + ",".join(f"{M.mean(out['levels'][level][c][s]['coverage@20']):.3f}" for s in SYSTEMS)
            for c in out["levels"][level]) + f"  ({time.time() - t0:.0f}s)", flush=True)

    json.dump(out, open(RESULTS / f"kg_{args.domain}.json", "w"), indent=1)

    # ---- summary table (Coverage@20) with significance
    lines = [f"**KG-guided expansion, {args.domain}** (Coverage@20; selective: only queries with no API names "
             f"are expanded). † vs base, ‡ vs API-PRF, p<0.05 (paired randomization).",
             "", "| Level | Retriever | Base | API-PRF | KG-PRF | KG-only (no member-of) | H3 oracle |",
             "|---|---|---|---|---|---|---|"]
    order = lambda d: [d[q] for q in sorted(d)]
    for level in ["H0", "H1", "H2"]:
        for s in SYSTEMS:
            L = out["levels"][level]
            base = order(L["base"][s]["coverage@20"])
            cells = []
            for c in ["api-prf", "kg-prf", "kg-only"]:
                v = order(L[c][s]["coverage@20"])
                mark = ("†" if paired_p(v, base, 5000) < 0.05 else "")
                if c != "api-prf":
                    mark += ("‡" if paired_p(v, order(L["api-prf"][s]["coverage@20"]), 5000) < 0.05 else "")
                cells.append(f"{sum(v) / len(v):.3f}{mark}")
            h3 = M.mean(out["levels"]["H3"]["base"][s]["coverage@20"])
            lines.append(f"| {level} | {s} | {sum(base) / len(base):.3f} | " + " | ".join(cells) + f" | {h3:.3f} |")
    (RESULTS / f"table_kg_{args.domain}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nExample", EXAMPLE, json.dumps(out["examples"], indent=1, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
