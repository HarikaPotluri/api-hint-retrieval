"""Interactive prototype: compare BM25 / dense / hybrid retrieval as API hints change.

    python app.py            # opens http://127.0.0.1:7860

Pick a real FreshStack question and a hint level (or type your own question) and
see the three retrievers' top results side by side. Results that support one of
the question's gold nuggets are marked, with per-system nugget coverage.
Domains appear once their embeddings exist (created by run_experiment.py).
"""
from __future__ import annotations

import html
import threading
from functools import lru_cache

import gradio as gr

from run_experiment import DENSE_MODEL, DENSE_PREFIX, load_domain
from src.hints import build_variants, identifiers
from src.retrievers import CACHE, BM25Retriever, DenseRetriever, rrf

TOPK = 10
LEVEL_LABELS = {
    "H0": "H0 · no API names",
    "H1": "H1 · prose only (code removed)",
    "H2": "H2 · original question",
    "H3": "H3 · oracle API hint",
    "HM": "HM · misleading API hint",
}
SYSTEMS = [("bm25", "BM25 (identifier-aware)", "#2a78d6"),
           ("dense", "Dense (bge-small)", "#eb6834"),
           ("hybrid", "Hybrid (RRF)", "#1baf7a")]


def available_domains():
    doms = [d for d in ["yolo", "godot", "langchain", "laravel", "angular"]
            if any(CACHE.glob(f"freshstack_{d}__*.npy"))]
    return doms or ["yolo"]


_LOCK = threading.Lock()


def domain_state(domain: str):
    with _LOCK:                      # page-load and click events can arrive together
        return _domain_state(domain)


@lru_cache(maxsize=2)
def _domain_state(domain: str):
    queries, nq, doc_ids, docs = load_domain(domain)
    variants = build_variants(queries)
    bm25 = BM25Retriever(doc_ids, docs)
    dense = DenseRetriever(DENSE_MODEL, doc_ids, docs, cache_key=f"freshstack_{domain}",
                           query_prefix=DENSE_PREFIX)
    text = dict(zip(doc_ids, docs))
    choices = [(f"{q['title'][:90]}", q["query_id"]) for q in queries]
    return dict(queries={q["query_id"]: q for q in queries}, nq=nq, variants=variants,
                bm25=bm25, dense=dense, text=text, choices=choices)


def render_column(name, color, ranked, text, nuggets):
    covered = set()
    rows = []
    for i, did in enumerate(ranked[:TOPK], 1):
        hits = [n for n, docs in nuggets.items() if did in docs]
        covered.update(hits)
        badge = (f"<span style='background:#1baf7a22;color:#0b6b48;border-radius:4px;padding:1px 6px;"
                 f"font-size:11px'>✓ supports {len(hits)} nugget{'s' * (len(hits) > 1)}</span>") if hits else ""
        snippet = html.escape(" ".join(text.get(did, "").split())[:260])
        path = html.escape(did.rsplit("_", 2)[0])
        rows.append(f"<div style='padding:8px 0;border-bottom:1px solid #8883'>"
                    f"<div style='font-size:12px'><b>{i}.</b> <code>{path}</code> {badge}</div>"
                    f"<div style='font-size:12px;opacity:.8;margin-top:3px'>{snippet}…</div></div>")
    cov = f"{len(covered)}/{len(nuggets)} nuggets covered in top-{TOPK}" if nuggets else "free-text query (no gold labels)"
    return (f"<div style='border-top:4px solid {color};padding:6px 4px'>"
            f"<div style='font-weight:600'>{name}</div>"
            f"<div style='font-size:12px;margin:2px 0 6px'>{cov}</div>{''.join(rows)}</div>")


def run(domain, qid, level, free_text):
    st = domain_state(domain)
    if free_text and free_text.strip():
        query, nuggets, info = free_text.strip(), {}, "Free-text query."
    else:
        query = st["variants"][level][qid]
        nuggets = st["nq"].get(qid, {})
        info = f"FreshStack query `{qid}` at **{LEVEL_LABELS[level]}** · {len(nuggets)} gold nuggets."
    ids = identifiers(query)
    info += f"\n\n**API-like identifiers in the query ({len(ids)}):** " + (", ".join(f"`{x}`" for x in ids[:25]) or "none")
    b = st["bm25"].search([query], 100)[0]
    d = st["dense"].search([query], 100)[0]
    h = rrf([b, d], TOPK)
    cols = [render_column(n, c, r, st["text"], nuggets) for (k, n, c), r in zip(SYSTEMS, [b, d, h])]
    return query, info, *cols


def on_domain(domain):
    st = domain_state(domain)
    return gr.update(choices=st["choices"], value=st["choices"][0][1])


with gr.Blocks(title="API Hint Sensitivity Explorer") as demo:
    gr.Markdown("# API Hint Sensitivity Explorer\n"
                "How much does a developer's question need to *know* about the API for retrieval to work? "
                "Compare lexical, dense and hybrid retrieval over the FreshStack technical-documentation corpus "
                "as API hints are removed, added or made misleading.")
    with gr.Row():
        domain = gr.Dropdown(available_domains(), value=available_domains()[0], label="Domain (FreshStack)")
        level = gr.Radio(list(LEVEL_LABELS), value="H2", label="Hint level",
                         info="H0 none → H3 oracle; HM = misleading")
    qid = gr.Dropdown([], label="FreshStack question")
    free = gr.Textbox(label="…or type your own question (overrides the selection above)", lines=2)
    go = gr.Button("Retrieve", variant="primary")
    query_box = gr.Textbox(label="Query sent to the retrievers", lines=4, interactive=False)
    info = gr.Markdown()
    with gr.Row():
        c1, c2, c3 = gr.HTML(), gr.HTML(), gr.HTML()
    domain.change(on_domain, domain, qid)
    demo.load(on_domain, domain, qid)
    go.click(run, [domain, qid, level, free], [query_box, info, c1, c2, c3])
    level.change(run, [domain, qid, level, free], [query_box, info, c1, c2, c3])

if __name__ == "__main__":
    print("Loading", available_domains()[0], "indexes…", flush=True)
    domain_state(available_domains()[0])          # warm up before serving
    print("Ready.", flush=True)
    demo.launch()
