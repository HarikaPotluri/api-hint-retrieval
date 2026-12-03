"""Week-2 analysis: robustness (HM vs HS), mitigation (API-PRF), natural hint variation.

    python make_ext_report.py [--tag cpu]

Outputs (results/):
  table_robustness.md   - H1 vs HM vs HS, Coverage@20 per retriever
  table_mitigation.md   - H0/H1/H2 with and without API-PRF, gap closed toward H3
  table_natural.md      - original queries binned by #API identifiers: BM25 - dense advantage
  fig_natural.png/.pdf  - the same as a figure
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from src.hints import identifiers

RESULTS = Path(__file__).parent / "results"
SYSTEMS = ["bm25", "dense", "hybrid"]
NAMES = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "rerank": "Hybrid+rerank"}
M = "coverage@20"


def paired_p(a, b, n=10000, seed=0):
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def pooled(runs, level, system, metric=M):
    """List of per-query scores pooled over domains, in a stable order."""
    out = []
    for r in runs:
        d = r["levels"][level][system][metric]
        out += [d[q] for q in sorted(d)]
    return out


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def star(p):
    return "†" if p < 0.05 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cpu")
    args = ap.parse_args()
    sfx = "" if args.tag == "cpu" else f"_{args.tag}"
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(RESULTS / f"per_query_ext_*_{args.tag}.json")))]
    if not runs:
        raise SystemExit("no extended results yet")
    systems = [s for s in SYSTEMS + ["rerank"] if s in runs[0]["levels"]["H0"]]
    doms = ", ".join(r["domain"] for r in runs)
    n = sum(r["n_queries"] for r in runs)

    # ---------- Table 2: robustness
    L = [f"**Table 2.** Robustness to wrong API hints (Coverage@20; FreshStack {doms}; n={n}). "
         "HM = identifiers from another question's answer; HS = near-miss *siblings* of the true answer's APIs "
         "(same class/prefix, different member). Δ vs H1 prose; † p<0.05 (paired randomization).\n",
         "| Retriever | H1 prose | HM misleading | Δ | HS near-miss | Δ |", "|---|---|---|---|---|---|"]
    for s in systems:
        h1, hm, hs = (pooled(runs, l, s) for l in ["H1", "HM", "HS"])
        L.append(f"| {NAMES[s]} | {mean(h1):.3f} | {mean(hm):.3f} | {mean(hm) - mean(h1):+.3f}{star(paired_p(hm, h1))} "
                 f"| {mean(hs):.3f} | {mean(hs) - mean(h1):+.3f}{star(paired_p(hs, h1))} |")
    (RESULTS / f"table_robustness{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), "\n")

    # ---------- Table 3: mitigation
    L = [f"**Table 3.** API-name pseudo-relevance feedback (API-PRF) as a mitigation (Coverage@20; {doms}; n={n}). "
         "API identifiers are mined from the hybrid top-10 and injected into the query; no labels or LLM. "
         "*Naive* = any identifier-like token (10 terms); *filtered* = code identifiers only, no hosts/file names/"
         "acronyms, rarer terms, ≤5. *Selective* = apply filtered API-PRF only when the query contains no API "
         "identifiers (decided from the query alone). Gap closed (filtered) = (PRF − base) / (H3 oracle − base). "
         "† differs from base, p<0.05.\n",
         "| Retriever | Level | Base | +naive PRF | Δ | +filtered API-PRF | Δ | Gap closed | +selective | Δ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    variants = {r["domain"]: json.load(open(RESULTS / f"variants_ext_{r['domain']}.json", encoding="utf-8"))
                for r in runs}

    def selective(level, system):
        out = []
        for r in runs:
            b = r["levels"][level][system][M]
            p = r["levels"][f"{level}+PRF"][system][M]
            v = variants[r["domain"]][level]
            out += [p[q] if not identifiers(v[q]) else b[q] for q in sorted(b)]
        return out

    for s in systems:
        h3 = mean(pooled(runs, "H3", s))
        for lvl in ["H0", "H1", "H2"]:
            base = pooled(runs, lvl, s)
            naive, prf = pooled(runs, f"{lvl}+PRFnaive", s), pooled(runs, f"{lvl}+PRF", s)
            sel = selective(lvl, s)
            gap = h3 - mean(base)
            closed = (mean(prf) - mean(base)) / gap if gap > 1e-9 else float("nan")
            L.append(f"| {NAMES[s]} | {lvl} | {mean(base):.3f} | {mean(naive):.3f} | "
                     f"{mean(naive) - mean(base):+.3f}{star(paired_p(naive, base))} | {mean(prf):.3f} | "
                     f"{mean(prf) - mean(base):+.3f}{star(paired_p(prf, base))} | {closed:+.0%} | "
                     f"{mean(sel):.3f} | {mean(sel) - mean(base):+.3f}{star(paired_p(sel, base))} |")
    (RESULTS / f"table_mitigation{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), "\n")

    # ---------- Natural variation: original (H2) queries binned by #identifiers
    rows = []   # (n_idents, bm25 - dense coverage)
    for r in runs:
        var = json.load(open(RESULTS / f"variants_ext_{r['domain']}.json", encoding="utf-8"))["H2"]
        b = r["levels"]["H2"]["bm25"][M]
        d = r["levels"]["H2"]["dense"][M]
        rows += [(len(identifiers(var[q])), b[q] - d[q]) for q in b if q in var]
    bins = [(0, 5), (6, 10), (11, 20), (21, 40), (41, 10**6)]
    rho, p_rho = spearmanr([x for x, _ in rows], [y for _, y in rows])
    L = [f"**Table 4.** Natural hint variation: unmodified questions (H2) grouped by how many API identifiers "
         f"the developer wrote. Positive = BM25 covers more nuggets than dense. Spearman ρ = {rho:.2f} "
         f"(p = {p_rho:.3g}, n = {len(rows)}).\n",
         "| API identifiers in question | Questions | BM25 − Dense (Coverage@20) | BM25 wins | Dense wins |",
         "|---|---|---|---|---|"]
    xs, ys, ns = [], [], []
    for lo, hi in bins:
        g = [y for x, y in rows if lo <= x <= hi]
        if not g:
            continue
        lab = f"{lo}–{hi}" if hi < 10**6 else f"{lo}+"
        L.append(f"| {lab} | {len(g)} | {mean(g):+.3f} | {sum(y > 0 for y in g)} | {sum(y < 0 for y in g)} |")
        xs.append(lab); ys.append(mean(g)); ns.append(len(g))
    (RESULTS / f"table_natural{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    colors = ["#2a78d6" if y >= 0 else "#eb6834" for y in ys]
    ax.bar(range(len(xs)), ys, color=colors, width=0.6)
    for i, (y, k) in enumerate(zip(ys, ns)):
        ax.annotate(f"n={k}", (i, y), textcoords="offset points", xytext=(0, 4 if y >= 0 else -12),
                    ha="center", fontsize=8, color="#52514e")
    ax.axhline(0, color="#b5b4ad", lw=1)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, fontsize=8.5)
    ax.set_xlabel("API identifiers the developer wrote in the question", fontsize=9, color="#52514e")
    ax.set_ylabel("BM25 − Dense Coverage@20", fontsize=9, color="#52514e")
    ax.set_title(f"Natural hint variation (unmodified questions, ρ={rho:.2f})", fontsize=10, loc="left")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=8.5)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    sfx = "" if args.tag == "cpu" else f"_{args.tag}"
    fig.savefig(RESULTS / f"fig_natural{sfx}.png", dpi=200)
    fig.savefig(RESULTS / f"fig_natural{sfx}.pdf")


if __name__ == "__main__":
    main()
