"""Assemble a self-contained Hugging Face Space for the interactive demo, and optionally upload it.

    python deploy/build_space.py                      # build ./space_build only
    python deploy/build_space.py --push <hf-username> # build and upload to huggingface.co/spaces/<user>/api-hint-explorer

Before --push, log in once with your own token:  huggingface-cli login
The Space ships the precomputed bge-small document embeddings, so it starts in about 2 minutes
instead of re-embedding ~100k chunks.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space_build"
CACHE = Path.home() / ".cache" / "api-hint-retrieval"
DOMAINS = ["langchain", "godot", "yolo"]

LAUNCHER = '''import os
from pathlib import Path

# Point the retriever cache at the shipped embeddings before anything imports it.
os.environ.setdefault("AHR_CACHE", str(Path(__file__).parent / "embeddings"))

from main_app import available_domains, demo, domain_state  # noqa: E402

domain_state(available_domains()[0])   # warm up the default domain before serving
demo.launch()
'''

README = """---
title: API Hint Sensitivity Explorer
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
short_description: How much must a developer's question know about the API?
---

# API Hint Sensitivity Explorer

Interactive companion to *How Much Do You Need to Know? API-Hint Sensitivity in Retrieval over
Technical Documentation*. Compare BM25, dense (bge-small) and hybrid (RRF) retrieval on real
Stack Overflow questions from [FreshStack](https://arxiv.org/abs/2504.13128) as API names are
removed, added, or made misleading, and try **selective API-PRF**, which recovers missing API
names for vague questions.

- Code, results and paper materials: https://github.com/HarikaPotluri/api-hint-retrieval
- Data: FreshStack (Thakur et al., NeurIPS 2025 Datasets & Benchmarks), CC BY-SA 4.0, loaded from the Hugging Face Hub.

The Space sleeps when idle; the first visit may take a couple of minutes to wake up.
"""

REQUIREMENTS = """sentence-transformers
datasets
bm25s
PyStemmer
numpy
gradio
"""


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "src").mkdir(parents=True)
    (OUT / "embeddings").mkdir()
    shutil.copy(ROOT / "app.py", OUT / "main_app.py")
    shutil.copy(ROOT / "run_experiment.py", OUT / "run_experiment.py")
    for f in ["__init__.py", "hints.py", "retrievers.py", "expansion.py", "metrics.py"]:
        shutil.copy(ROOT / "src" / f, OUT / "src" / f)
    for d in DOMAINS:
        emb = CACHE / f"freshstack_{d}__BAAI_bge-small-en-v1.5__256.npy"
        if not emb.exists():
            raise SystemExit(f"missing embeddings for {d}: {emb} (run run_experiment.py first)")
        shutil.copy(emb, OUT / "embeddings" / emb.name)
    (OUT / "app.py").write_text(LAUNCHER, encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"built {OUT} ({size:.0f} MB)")


def push(user: str):
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{user}/api-hint-explorer"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy API Hint Sensitivity Explorer")
    print(f"deployed: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", metavar="HF_USERNAME")
    args = ap.parse_args()
    build()
    if args.push:
        push(args.push)
