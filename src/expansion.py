"""Corpus-side API vocabulary, near-miss (sibling) hints, and API-name pseudo-relevance feedback.

* Near-miss hints (HS): for each API the accepted answer uses, substitute a *sibling*
  identifier from the corpus - same parent/prefix, different member
  (e.g. ``CharacterBody2D.move_and_slide`` -> ``CharacterBody2D.move_and_collide``).
  These look plausible to a reader but point at the wrong documentation, unlike HM,
  whose "wrong" identifiers are often generic enough to still help.

* API-PRF: retrieve once, collect API-like identifiers from the top-k results,
  rank them by (#top-k docs containing them) x idf, and inject the best ones after
  the title. It predicts the hint a novice user does not know, without labels or an LLM.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from typing import Dict, List

from .hints import answer_apis, identifiers, plain, strip_code_blocks

_SPLIT = re.compile(r"(?:\.|::|->)")


def _parent_member(ident: str):
    parts = _SPLIT.split(ident.lstrip("@$"))
    if len(parts) >= 2:
        return ".".join(parts[:-1]), parts[-1]
    m = re.match(r"([a-z]+_|[a-z]+(?=[A-Z])|[A-Z][a-z]+(?=[A-Z]))", ident.lstrip("@$"))
    return (m.group(1), ident) if m else (None, ident)


class CorpusVocab:
    """Identifier document frequencies and sibling index over the corpus."""

    def __init__(self, docs: List[str], max_chars: int = 4000):
        self.n_docs = len(docs)
        self.df: Counter = Counter()
        for d in docs:
            self.df.update(set(identifiers(d[:max_chars])))
        self.siblings: Dict[str, List[str]] = defaultdict(list)
        for ident, c in self.df.items():
            if c >= 2:
                parent, _ = _parent_member(ident)
                if parent:
                    self.siblings[parent].append(ident)

    def idf(self, ident: str) -> float:
        return math.log((self.n_docs + 1) / (self.df.get(ident, 0) + 1))

    def sibling(self, ident: str, exclude: set, rng: random.Random) -> str | None:
        parent, _ = _parent_member(ident)
        cands = [s for s in self.siblings.get(parent, []) if s not in exclude and s != ident] if parent else []
        return rng.choice(sorted(cands)) if cands else None


def near_miss_variants(queries: List[dict], vocab: CorpusVocab, seed: int = 13, k: int = 5) -> Dict[str, str]:
    """HS level: prose (H1) + up to k sibling identifiers of the true answer APIs."""
    rng = random.Random(seed)
    out = {}
    for q in queries:
        truth = answer_apis(q["answer"])
        excl = set(truth)
        wrong = []
        for api in truth:
            s = vocab.sibling(api, excl | set(wrong), rng)
            if s:
                wrong.append(s)
            if len(wrong) >= k:
                break
        t = plain(q["title"])
        prose = plain(f"{q['title']}\n{strip_code_blocks(q['body'])}")
        out[q["query_id"]] = f"{t} {' '.join(wrong)} {prose[len(t):].strip()}" if wrong else prose
    return out


_NOT_API = re.compile(
    r"(^www\.|\.(com|org|net|io|ai|dev|edu|gov|co|ly|me)$|"              # hosts / URLs
    r"\.(md|rst|txt|ya?ml|json|toml|cfg|ini|png|jpe?g|gif|svg|avif|webp|pt|pth|onnx|"
    r"ipynb|html?|csv|zip|tar|gz|lock|xml|tscn|tres|godot|import)$)", re.I)  # file names


def looks_like_api(ident: str) -> bool:
    """Reject hosts, file names, and plain words/acronyms (e.g. 'YOLO', 'BibTeX')."""
    if _NOT_API.search(ident):
        return False
    core = ident.lstrip("@$")
    if re.fullmatch(r"[A-Z0-9]+", core) or len(core) < 4:
        return False          # bare acronyms ('YOLO') and very short tokens
    return True


def api_prf(query: str, title: str, top_docs: List[str], vocab: CorpusVocab,
            n_terms: int = 10, min_docs: int = 2, filtered: bool = False) -> str:
    """Inject the most indicative API identifiers from the top-ranked docs.

    filtered=False : naive identifier PRF (10 terms, df < 5%).
    filtered=True  : API-PRF - only code-like identifiers (no hosts/file names/plain words),
                     rarer terms (df < 1%), and at most 5 of them, to limit query drift.
    """
    present = set(identifiers(query))
    counts: Counter = Counter()
    for d in top_docs:
        counts.update(set(identifiers(d[:4000])))
    max_df = (0.01 if filtered else 0.05) * vocab.n_docs
    if filtered:
        n_terms = min(n_terms, 5)
    scored = [(c * vocab.idf(i), i) for i, c in counts.items()
              if c >= min_docs and i not in present and vocab.df.get(i, 0) < max_df
              and (not filtered or looks_like_api(i))]
    terms = [i for _, i in sorted(scored, reverse=True)[:n_terms]]
    return inject_terms(query, title, terms)


def inject_terms(query: str, title: str, terms: List[str]) -> str:
    """Insert expansion terms without adding any other text to the query.

    If the query still begins with the original title (H1/H2 keep it), the terms go right
    after it; otherwise (e.g. H0, whose title had its API names stripped) they go first.
    The original title is NEVER re-inserted: doing so would leak the API names that the
    hint level removed.
    """
    if not terms:
        return query
    t = plain(title)
    if t and query.startswith(t):
        return f"{t} {' '.join(terms)} {query[len(t):].strip()}"
    return f"{' '.join(terms)} {query}"
