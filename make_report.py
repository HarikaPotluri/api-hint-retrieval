"""Aggregate per-query results into the headline table and crossover plot.

Outputs (results/):
  table_main.md / table_main.csv   - Coverage@20, Recall@50, alpha-nDCG@10 per hint level x retriever
  table_per_domain.csv             - same, broken out by domain
  fig_crossover.png / .pdf         - Coverage@20 vs hint level, one line per retriever
"""
from __future__ import annotations

import glob
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results"
SYSTEMS = ["bm25", "dense", "hybrid"]
NAMES = {"bm25": "BM25", "dense": "Dense (bge-small)", "hybrid": "Hybrid (RRF)"}
COLORS = {"bm25": "#2a78d6", "dense": "#eb6834", "hybrid": "#1baf7a"}   # validated slots 1-3
MARKERS = {"bm25": "o", "dense": "s", "hybrid": "D"}
LEVELS = ["H0", "H1", "H2", "H3"]
LEVEL_NAMES = {"H0": "H0 no hint", "H1": "H1 prose only", "H2": "H2 original",
               "H3": "H3 oracle API", "HM": "HM misleading"}
METRICS = ["coverage@20", "recall@50", "alpha_ndcg@10"]


def paired_randomization(a: list, b: list, n: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomization (sign-flip) test on per-query differences."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs))
    hits = 0
    for _ in range(n):
        s = abs(sum(d if rng.random() < 0.5 else -d for d in diffs))
        hits += s >= obs - 1e-12
    return (hits + 1) / (n + 1)


def load():
    rows = []
    for f in sorted(glob.glob(str(RESULTS / "per_query_*.json"))):
        r = json.load(open(f))
        for level, d in r["levels"].items():
            for sys_ in SYSTEMS:
                for metric in METRICS:
                    for qid, v in d[sys_][metric].items():
                        rows.append(dict(domain=r["domain"], level=level, system=sys_,
                                         metric=metric, qid=qid, score=v))
    return pd.DataFrame(rows)


def main():
    df = load()
    domains = sorted(df.domain.unique())
    nq = df[(df.level == "H2") & (df.system == "bm25") & (df.metric == "coverage@20")].shape[0]

    # ---- per-domain table
    per_dom = df.groupby(["domain", "level", "system", "metric"]).score.mean().unstack("system").reset_index()
    per_dom.round(4).to_csv(RESULTS / "table_per_domain.csv", index=False)

    # ---- main table: per-query pooled over domains, macro over domains also reported
    lines = []
    header = "| Hint level | " + " | ".join(
        f"{NAMES[s]} {m.split('@')[0][:3].upper()}@{m.split('@')[1]}" for m in METRICS[:2] for s in SYSTEMS) + " |"
    lines.append(f"**Table 1.** Retrieval on FreshStack ({', '.join(domains)}; {nq} queries) as API hints in the query vary. "
                 "Micro-averaged over queries. Best per row and metric in **bold**; † = best is significantly better than the "
                 "runner-up (paired randomization test, p < 0.05). Δ row = sensitivity (H3 − H0).\n")
    lines.append(header)
    lines.append("|" + "---|" * (1 + 2 * len(SYSTEMS)))
    csv_rows = []
    for level in LEVELS + ["HM"]:
        cells = []
        for m in METRICS[:2]:
            sub = df[(df.level == level) & (df.metric == m)]
            per_sys = {s: sub[sub.system == s].sort_values(["domain", "qid"]).score.tolist() for s in SYSTEMS}
            means = {s: sum(v) / len(v) for s, v in per_sys.items()}
            ranked = sorted(SYSTEMS, key=lambda s: -means[s])
            p = paired_randomization(per_sys[ranked[0]], per_sys[ranked[1]])
            for s in SYSTEMS:
                txt = f"{means[s]:.3f}"
                if s == ranked[0]:
                    txt = f"**{txt}**" + ("†" if p < 0.05 else "")
                cells.append(txt)
                csv_rows.append(dict(level=level, metric=m, system=s, mean=round(means[s], 4),
                                     best=s == ranked[0], p_vs_runner_up=round(p, 4) if s == ranked[0] else None))
        lines.append(f"| {LEVEL_NAMES[level]} | " + " | ".join(cells) + " |")
    # sensitivity row
    cells = []
    for m in METRICS[:2]:
        for s in SYSTEMS:
            g = df[(df.metric == m) & (df.system == s)].groupby("level").score.mean()
            cells.append(f"{g['H3'] - g['H0']:+.3f}")
    lines.append("| *Δ sensitivity (H3−H0)* | " + " | ".join(cells) + " |")

    # alpha-nDCG summary as a compact second block
    lines.append("\nα-nDCG@10 (same setting): " + "; ".join(
        f"{LEVEL_NAMES[l]}: " + ", ".join(
            f"{NAMES[s].split(' ')[0]} {df[(df.level == l) & (df.metric == 'alpha_ndcg@10') & (df.system == s)].score.mean():.3f}"
            for s in SYSTEMS) for l in LEVELS + ["HM"]))
    (RESULTS / "table_main.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(RESULTS / "table_main.csv", index=False)
    print("\n".join(lines))

    # ---- crossover plot: Coverage@20 vs hint level, one panel per domain + pooled
    metric = "coverage@20"
    panels = [(d, df[df.domain == d], f"{d} (n={df[(df.domain == d) & (df.level == 'H2') & (df.system == 'bm25') & (df.metric == metric)].shape[0]})")
              for d in domains] + [("all", df, f"all domains (n={nq})")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.7), sharey=True)
    for ax, (_, dsub, title) in zip(axes, panels):
        x = list(range(len(LEVELS)))
        for s in SYSTEMS:
            g = dsub[(dsub.metric == metric) & (dsub.system == s)].groupby("level").score.mean()
            y = [g[l] for l in LEVELS]
            ax.plot(x, y, color=COLORS[s], lw=2, marker=MARKERS[s], ms=7, label=NAMES[s],
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            # misleading hint shown as an off-axis point next to H1
            hm_x = len(LEVELS) + 0.3
            ax.scatter([hm_x], [g["HM"]], color=COLORS[s], marker=MARKERS[s], s=45, facecolors="none",
                       linewidths=1.6, zorder=3)
        ax.axvline(len(LEVELS) - 0.35, color="#d8d7d0", lw=1, ls=(0, (3, 3)))
        ax.set_xticks(x + [len(LEVELS) + 0.3])
        ax.set_xticklabels(["H0\nnone", "H1\nprose", "H2\norig.", "H3\noracle", "HM\nmislead."],
                           fontsize=8)
        ax.set_title(title, fontsize=10.5, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#b5b4ad")
        ax.tick_params(colors="#52514e", labelsize=8.5)
        ax.set_xlim(-0.3, len(LEVELS) + 0.7)
    axes[0].set_ylabel("Coverage@20 (nugget coverage)", color="#52514e", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("API-hint sensitivity on FreshStack: Coverage@20 as API names are added to the query "
                 "(hollow = misleading hint)", fontsize=10, x=0.01, ha="left", color="#52514e")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_crossover.png", dpi=200)
    fig.savefig(RESULTS / "fig_crossover.pdf")
    print("saved", RESULTS / "fig_crossover.png")


if __name__ == "__main__":
    main()
