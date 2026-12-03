"""BM25, dense, and hybrid (RRF) retrievers over a FreshStack corpus."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

CACHE = Path(os.environ.get("AHR_CACHE", Path.home() / ".cache" / "api-hint-retrieval"))
CACHE.mkdir(parents=True, exist_ok=True)

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def code_aware_tokenize(text: str) -> List[str]:
    """Lowercased tokens; identifiers are kept whole AND split into sub-words.

    `ChatOpenAI.invoke` -> chatopenai.invoke, chatopenai, invoke, chat, open, ai
    so BM25 can match both exact API names and their natural-language parts.
    """
    toks: List[str] = []
    for raw in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]|[A-Za-z0-9]", text):
        toks.append(raw.lower())
        for part in re.split(r"[._]", raw):
            if not part:
                continue
            if part != raw:
                toks.append(part.lower())
            sub = _CAMEL.split(part)
            if len(sub) > 1:
                toks.extend(s.lower() for s in sub if s)
    return toks


class BM25Retriever:
    def __init__(self, doc_ids: List[str], docs: List[str]):
        import bm25s

        self.doc_ids = doc_ids
        self.model = bm25s.BM25(k1=0.9, b=0.4)
        self.model.index([code_aware_tokenize(d) for d in docs], show_progress=False)

    def search(self, queries: List[str], k: int) -> List[List[str]]:
        import bm25s

        toks = [code_aware_tokenize(q) or ["_empty_"] for q in queries]
        idx, _ = self.model.retrieve(toks, k=k, show_progress=False, n_threads=-1)
        return [[self.doc_ids[i] for i in row] for row in idx]


class DenseRetriever:
    def __init__(self, model_name: str, doc_ids: List[str], docs: List[str], cache_key: str,
                 query_prefix: str = "", max_seq_length: int = 256, batch_size: int = 64,
                 device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.doc_ids = doc_ids
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
        self.model.max_seq_length = max_seq_length
        path = CACHE / f"{cache_key}__{model_name.replace('/', '_')}__{max_seq_length}.npy"
        if path.exists():
            self.emb = np.load(path)
        else:
            # Encode in shards saved to disk so a sleep/crash resumes instead of restarting.
            shard_dir = path.with_suffix(".shards")
            shard_dir.mkdir(exist_ok=True)
            shard, parts = 4096, []
            for start in range(0, len(docs), shard):
                sp = shard_dir / f"{start:08d}.npy"
                if not sp.exists():
                    e = self.model.encode(docs[start:start + shard], batch_size=batch_size,
                                          normalize_embeddings=True, convert_to_numpy=True)
                    np.save(sp, e.astype(np.float32))
                    print(f"  embedded {min(start + shard, len(docs))}/{len(docs)}", flush=True)
                parts.append(np.load(sp))
            self.emb = np.concatenate(parts)
            np.save(path, self.emb)

    def search(self, queries: List[str], k: int) -> List[List[str]]:
        self.model.max_seq_length = 512          # docs are indexed at 256; queries keep full length
        q = self.model.encode([self.query_prefix + x for x in queries], batch_size=32,
                              normalize_embeddings=True, convert_to_numpy=True)
        scores = q @ self.emb.T
        top = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
        out = []
        for row, cand in zip(scores, top):
            order = cand[np.argsort(-row[cand])]
            out.append([self.doc_ids[i] for i in order])
        return out


def rrf(runs: List[List[str]], k: int, c: int = 60) -> List[str]:
    """Reciprocal rank fusion of several ranked lists for one query."""
    score: Dict[str, float] = {}
    for run in runs:
        for rank, doc in enumerate(run):
            score[doc] = score.get(doc, 0.0) + 1.0 / (c + rank + 1)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]
