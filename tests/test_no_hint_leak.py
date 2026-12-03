"""Regression tests: query expansion must never re-insert API names that a hint level removed.

Bug fixed 2026-12-04: api_prf / kg_prf re-prepended the ORIGINAL question title, which leaked
the title's API names (e.g. 'RunnableSequences', 'LangChain') into H0 (no-hint) queries.

    python tests/test_no_hint_leak.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.expansion import CorpusVocab, api_prf, inject_terms  # noqa: E402
from src.hints import build_variants, identifiers  # noqa: E402

STOPWORDS = set("""a an the and or but if of to in on at by for with from into through about as is are was
were be been being do does did how what why when where which who can could should would will i my me we
our you your it its this that these those not no there here than then so just very""".split())

TITLE = "How to pass input parameters through RunnableSequences in LangChain v0.2?"
BODY = "I have two chains code_chain and test_chain. How do I pass the language input?"


def test_inject_never_adds_title_when_query_lacks_it():
    h0 = "How to pass input parameters through in v0.2? I have two chains and ."
    out = inject_terms(h0, TITLE, ["PromptTemplate"])
    assert out == "PromptTemplate " + h0
    assert "RunnableSequences" not in out and "LangChain" not in out


def test_inject_after_title_when_query_keeps_it():
    h1 = TITLE + " I have two chains."
    out = inject_terms(h1, TITLE, ["PromptTemplate"])
    assert out.startswith(TITLE + " PromptTemplate ")
    assert out.count("RunnableSequences") == 1


def test_api_prf_on_h0_adds_only_feedback_terms():
    q = {"query_id": "1", "title": TITLE, "body": BODY, "answer": "use RunnablePassthrough.assign"}
    h0 = build_variants([q])["H0"]["1"]
    assert not identifiers(h0), "H0 must contain no API identifiers"
    docs = ["from langchain_core.prompts import PromptTemplate\nPromptTemplate.from_template(x)"] * 3
    out = api_prf(h0, TITLE, docs, CorpusVocab(docs * 100 + ["filler"] * 5000), filtered=True)
    added = set(identifiers(out)) - set(identifiers(h0))
    feedback = set().union(*(set(identifiers(d)) for d in docs))
    assert added <= feedback, f"leaked non-feedback identifiers: {added - feedback}"
    assert "RunnableSequences" not in out


def test_saved_h0_expansions_have_no_title_leak():
    """Every saved H0+PRF query must be H0 plus feedback terms only (checked after re-runs)."""
    # An expansion may only insert ONE contiguous block, made entirely of identifiers, somewhere
    # in the H0 text. A leaked title would add ordinary words ("How to pass ...") and fail.
    checked = 0
    for f in sorted((ROOT / "results").glob("variants_ext_*.json")):
        v = json.load(open(f, encoding="utf-8"))
        if "H0+PRF" not in v:
            continue
        for qid, h0 in v["H0"].items():
            for lvl in ("H0+PRF", "H0+PRFnaive"):
                exp, checked = v[lvl][qid], checked + 1
                if exp == h0:
                    continue
                h, e = h0.split(), exp.split()
                k = 0
                while k < len(h) and k < len(e) and h[k] == e[k]:
                    k += 1
                inserted = e[k:len(e) - (len(h) - k)]
                assert e[len(e) - (len(h) - k):] == h[k:] if len(h) > k else True, \
                    f"{f.name} {qid} {lvl}: H0 text altered beyond one inserted block"
                # Feedback terms are code names, some of which look like words out of context
                # ('Document', 'print', '@rpc'). A leaked title always brings English function
                # words ('How', 'to', 'in', 'my'), which code names never are.
                bad = [w for w in inserted if re.sub(r"\W", "", w.lower()) in STOPWORDS]
                assert not bad, f"{f.name} {qid} {lvl}: non-identifier words inserted {bad[:5]}"
    assert checked, "no saved expansions found"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
