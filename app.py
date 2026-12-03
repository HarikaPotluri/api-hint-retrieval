"""Interactive prototype: compare BM25 / dense / hybrid retrieval as API hints change.

    python app.py            # opens http://127.0.0.1:7860

Pick a real FreshStack question and a hint level (or type your own question) and see the
three retrievers' top results side by side. Results that support one of the question's
gold nuggets are marked, with per-system nugget coverage. The API-PRF switch shows the
mitigation from the paper: API identifiers mined from first-pass results are injected
into the query (selectively = only when the query names no APIs).

Domains appear once their embeddings exist (created by run_experiment.py, or shipped in
./embeddings for the hosted demo; set AHR_CACHE to point there).
"""
from __future__ import annotations

import html
import threading
from functools import lru_cache

import gradio as gr

from run_experiment import DENSE_MODEL, DENSE_PREFIX, load_domain
from src.expansion import CorpusVocab, api_prf, near_miss_variants
from src.hints import build_variants, identifiers
from src.retrievers import CACHE, BM25Retriever, DenseRetriever, rrf

TOPK = 10
PRF_K = 10
EXAMPLE = ("godot", "78288487", "H0")   # TileMap/Camera2D example from the paper
LEVEL_LABELS = {
    "H0": "H0 · no API names",
    "H1": "H1 · prose only (code removed)",
    "H2": "H2 · original question",
    "H3": "H3 · oracle API hint",
    "HM": "HM · misleading API hint",
    "HS": "HS · near-miss API hint",
}
PRF_MODES = ["Off", "Selective (only if the query names no APIs)", "Always"]
SYSTEMS = [("bm25", "BM25 (identifier-aware)", "#2a78d6"),
           ("dense", "Dense (bge-small)", "#eb6834"),
           ("hybrid", "Hybrid (RRF)", "#1baf7a")]


def available_domains():
    order = ["godot", "langchain", "yolo", "laravel", "angular"]
    doms = [d for d in order if any(CACHE.glob(f"freshstack_{d}__*.npy"))]
    return doms or ["yolo"]


_LOCK = threading.Lock()


def domain_state(domain: str):
    with _LOCK:                      # page-load and click events can arrive together
        return _domain_state(domain)


@lru_cache(maxsize=3)
def _domain_state(domain: str):
    queries, nq, doc_ids, docs = load_domain(domain)
    vocab = CorpusVocab(docs)
    variants = build_variants(queries)
    variants["HS"] = near_miss_variants(queries, vocab)
    bm25 = BM25Retriever(doc_ids, docs)
    dense = DenseRetriever(DENSE_MODEL, doc_ids, docs, cache_key=f"freshstack_{domain}",
                           query_prefix=DENSE_PREFIX)
    text = dict(zip(doc_ids, docs))
    choices = [(f"{q['title'][:90]}", q["query_id"]) for q in queries]
    return dict(queries={q["query_id"]: q for q in queries}, nq=nq, variants=variants, vocab=vocab,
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
    cov = (f"<b>{len(covered)}/{len(nuggets)}</b> nuggets covered in top-{TOPK}" if nuggets
           else "free-text query (no gold labels)")
    return (f"<div style='border-top:4px solid {color};padding:6px 4px'>"
            f"<div style='font-weight:600'>{name}</div>"
            f"<div style='font-size:12px;margin:2px 0 6px'>{cov}</div>{''.join(rows)}</div>")


def run(domain, qid, level, prf_mode, free_text):
    st = domain_state(domain)
    if free_text and free_text.strip():
        query, title, nuggets = free_text.strip(), free_text.strip()[:80], {}
        info = "Free-text query."
    else:
        query, title = st["variants"][level][qid], st["queries"][qid]["title"]
        nuggets = st["nq"].get(qid, {})
        info = f"FreshStack question `{qid}` at **{LEVEL_LABELS[level]}** · {len(nuggets)} gold nuggets."
    ids = identifiers(query)
    info += f"\n\n**API-like identifiers in the query ({len(ids)}):** " + (", ".join(f"`{x}`" for x in ids[:25]) or "none")

    expand = prf_mode == PRF_MODES[2] or (prf_mode == PRF_MODES[1] and not ids)
    if expand:
        b = st["bm25"].search([query], 100)[0]
        d = st["dense"].search([query], 100)[0]
        first = rrf([b, d], PRF_K)
        new_query = api_prf(query, title, [st["text"][x] for x in first], st["vocab"], filtered=True)
        added = [x for x in identifiers(new_query) if x not in ids]
        info += ("\n\n**API-PRF added:** " + ", ".join(f"`{x}`" for x in added)) if added else "\n\n**API-PRF:** no confident API names found."
        query = new_query
    elif prf_mode == PRF_MODES[1]:
        info += "\n\n**API-PRF (selective):** skipped. The query already names APIs."

    b = st["bm25"].search([query], 100)[0]
    d = st["dense"].search([query], 100)[0]
    h = rrf([b, d], TOPK)
    cols = [render_column(n, c, r, st["text"], nuggets) for (k, n, c), r in zip(SYSTEMS, [b, d, h])]
    return query, info, *cols


def on_domain(domain):
    st = domain_state(domain)
    value = EXAMPLE[1] if domain == EXAMPLE[0] else st["choices"][0][1]
    return gr.update(choices=st["choices"], value=value)


INTRO = """# API Hint Sensitivity Explorer
How much does a developer's question need to *know* about the API for retrieval to work?
Compare **lexical (BM25)**, **dense** and **hybrid** retrieval over the [FreshStack](https://arxiv.org/abs/2504.13128)
technical-documentation corpus as API names are removed, added, or made misleading, and try the
**API-PRF** fix for questions that name no APIs.
✓ marks a retrieved document that supports one of the answer's facts (nuggets).
Paper results and code: [github.com/HarikaPotluri/api-hint-retrieval](https://github.com/HarikaPotluri/api-hint-retrieval)

**Try this:** the preselected Godot question ("Jitter when moving camera over tileset map") at *H0 (no API names)*
with API-PRF **Off**: no retriever finds either of its two nuggets in the top 10. Switch API-PRF to **Selective**:
it adds `TileMap`, `Camera2D` and `TileSet`, and BM25 finds one of the two, more than BM25 finds with the full original question."""

with gr.Blocks(title="API Hint Sensitivity Explorer") as demo:
    gr.Markdown(INTRO)
    doms = available_domains()
    with gr.Row():
        domain = gr.Dropdown(doms, value=doms[0], label="Domain (FreshStack)")
        level = gr.Radio(list(LEVEL_LABELS), value=EXAMPLE[2], label="Hint level",
                         info="H0 none → H3 oracle; HM misleading; HS near-miss")
    with gr.Row():
        qid = gr.Dropdown([], label="FreshStack question", scale=3)
        prf = gr.Radio(PRF_MODES, value=PRF_MODES[0], label="API-PRF (mitigation)", scale=2)
    free = gr.Textbox(label="…or type your own question (overrides the selection above)", lines=2)
    go = gr.Button("Retrieve", variant="primary")
    query_box = gr.Textbox(label="Query sent to the retrievers", lines=4, interactive=False)
    info = gr.Markdown()
    with gr.Row():
        c1, c2, c3 = gr.HTML(), gr.HTML(), gr.HTML()
    inputs, outputs = [domain, qid, level, prf, free], [query_box, info, c1, c2, c3]
    domain.change(on_domain, domain, qid)
    demo.load(on_domain, domain, qid).then(run, inputs, outputs)
    go.click(run, inputs, outputs)
    level.change(run, inputs, outputs)
    prf.change(run, inputs, outputs)

if __name__ == "__main__":
    print("Loading", available_domains()[0], "indexes…", flush=True)
    domain_state(available_domains()[0])          # warm up before serving
    print("Ready.", flush=True)
    demo.launch()
