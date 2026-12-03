"""Can an API knowledge graph repair near-miss hints?

    python run_kg_repair.py --domains langchain yolo

Near-miss queries (HS) name the right class/prefix but the wrong member. We compare:
  HS            near-miss query as is
  HS+API-PRF    generic identifier feedback (filtered), for reference
  HS+KG-repair  other members of the named classes (member-of edges) found in the first-pass results
  H1 / H3       prose-only lower reference and oracle upper reference
Writes results/kg_repair_<domain>.json and results/table_kg_repair.md (pooled, with tests).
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
from src.apikg import APIKG, kg_repair
from src.expansion import CorpusVocab, api_prf, near_miss_variants
from src.hints import build_variants, identifiers
from src.retrievers import BM25Retriever, DenseRetriever, rrf

RESULTS = Path(__file__).parent / "results"
DEPTH, EVAL_K, PRF_K = 100, 50, 10
SYSTEMS = ["bm25", "dense", "hybrid"]
CONDS = ["H1", "HS", "HS+API-PRF", "HS+KG-repair", "H3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["langchain", "yolo"])
    args = ap.parse_args()
    all_runs = []
    for domain in args.domains:
        t0 = time.time()
        queries, nq, doc_ids, docs = load_domain(domain)
        text = dict(zip(doc_ids, docs))
        qids = [q["query_id"] for q in queries]
        titles = {q["query_id"]: q["title"] for q in queries}
        vocab = CorpusVocab(docs)
        variants = build_variants(queries)
        variants["HS"] = near_miss_variants(queries, vocab)
        kg = APIKG.from_corpus(doc_ids, docs)
        df_kg: Counter = Counter()
        for d in docs:
            df_kg.update({r[1] for i in identifiers(d[:4000]) if (r := kg.resolve(i))})
        print(f"[{domain}] kg {kg.stats()} ({time.time() - t0:.0f}s)", flush=True)

        bm25 = BM25Retriever(doc_ids, docs)
        dense = DenseRetriever(DENSE_MODEL, doc_ids, docs, cache_key=f"freshstack_{domain}",
                               query_prefix=DENSE_PREFIX)

        def run(tq):
            texts = [tq[q] for q in qids]
            b = dict(zip(qids, bm25.search(texts, DEPTH)))
            d = dict(zip(qids, dense.search(texts, DEPTH)))
            h = {q: rrf([b[q], d[q]], DEPTH) for q in qids}
            return {"bm25": evaluate({q: r[:EVAL_K] for q, r in b.items()}, nq),
                    "dense": evaluate({q: r[:EVAL_K] for q, r in d.items()}, nq),
                    "hybrid": evaluate({q: r[:EVAL_K] for q, r in h.items()}, nq)}, h

        out = {"domain": domain, "levels": {}, "changed": {}}
        for lvl in ["H1", "H3"]:
            out["levels"][lvl], _ = run(variants[lvl])
        out["levels"]["HS"], first = run(variants["HS"])
        fb = {q: [text[d] for d in first[q][:PRF_K]] for q in qids}
        prf = {q: api_prf(variants["HS"][q], titles[q], fb[q], vocab, filtered=True) for q in qids}
        rep = {q: kg_repair(variants["HS"][q], titles[q], fb[q], kg, df_kg, len(docs)) for q in qids}
        out["levels"]["HS+API-PRF"], _ = run(prf)
        out["levels"]["HS+KG-repair"], _ = run(rep)
        out["changed"]["HS+KG-repair"] = sum(rep[q] != variants["HS"][q] for q in qids)
        changed = [q for q in qids if rep[q] != variants["HS"][q]]
        out["examples"] = {q: {"HS": variants["HS"][q][:200], "repair": rep[q][:260]} for q in changed[:5]}
        print(f"[{domain}] " + " | ".join(
            f"{c}: " + ",".join(f"{M.mean(out['levels'][c][s]['coverage@20']):.3f}" for s in SYSTEMS)
            for c in CONDS) + f" | repaired {out['changed']['HS+KG-repair']}/{len(qids)} ({time.time() - t0:.0f}s)",
              flush=True)
        json.dump(out, open(RESULTS / f"kg_repair_{domain}.json", "w"), indent=1)
        all_runs.append(out)

    def pool(c, s):
        v = []
        for r in all_runs:
            d = r["levels"][c][s]["coverage@20"]
            v += [d[q] for q in sorted(d)]
        return v

    n = sum(len(r["levels"]["HS"]["bm25"]["coverage@20"]) for r in all_runs)
    lines = [f"**KG near-miss repair** (Coverage@20; {', '.join(a['domain'] for a in all_runs)}; n={n}). "
             "HS = near-miss hint (right class, wrong member). † vs HS, ‡ vs HS+API-PRF, p<0.05.",
             "", "| Retriever | H1 prose | HS near-miss | HS+API-PRF | HS+KG-repair | H3 oracle |",
             "|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        hs, pr, kr = pool("HS", s), pool("HS+API-PRF", s), pool("HS+KG-repair", s)
        m = lambda v: sum(v) / len(v)
        mark_p = "†" if paired_p(pr, hs, 5000) < 0.05 else ""
        mark_k = ("†" if paired_p(kr, hs, 5000) < 0.05 else "") + ("‡" if paired_p(kr, pr, 5000) < 0.05 else "")
        lines.append(f"| {s} | {m(pool('H1', s)):.3f} | {m(hs):.3f} | {m(pr):.3f}{mark_p} | "
                     f"{m(kr):.3f}{mark_k} | {m(pool('H3', s)):.3f} |")
    (RESULTS / "table_kg_repair.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
