"""Deterministic, rule-based API-hint variants of a query.

Hint levels (ordered from least to most API information):
  H0  no-hint     : code removed AND API-like identifiers removed from prose
  H1  prose       : code blocks removed; identifiers mentioned in prose kept
  H2  original    : the developer's query as asked (title + body incl. code)
  H3  oracle-hint : original + API identifiers used in the accepted answer's
                    code that the query did not already mention (upper bound:
                    "the user already knows which API to look up")
  HM  misleading  : prose (H1) + identifiers from a *different* query's answer
                    in the same domain (a plausible but wrong API hint)

Rule-based (not LLM) rewriting keeps the variants reproducible and free of
paraphrase confounds; every level is derived from the same original text.
"""
from __future__ import annotations

import html
import random
import re
from typing import Dict, List

FENCED = re.compile(r"```.*?(```|$)", re.S)
HTML_PRE = re.compile(r"<pre[^>]*>.*?</pre>", re.S | re.I)
INLINE = re.compile(r"`([^`\n]+)`")
HTML_CODE = re.compile(r"<code[^>]*>(.*?)</code>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")

# An "API-like identifier": dotted path, snake_case, CamelCase/camelCase with an
# inner capital, a call foo(...), or an @decorator / $var / ::static form.
IDENT = re.compile(
    r"(?:[@$]?[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::|->)[A-Za-z_][A-Za-z0-9_]*)+)"   # a.b.c, A::b, $a->b
    r"|(?:[@$]?[A-Za-z]*_[A-Za-z0-9_]+)"                                          # snake_case, _private
    r"|(?:[@$]?[a-z]+[A-Z][A-Za-z0-9]*)"                                          # camelCase
    r"|(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)"                                       # CamelCase
    r"|(?:[@$]?[A-Za-z_][A-Za-z0-9_]*(?=\())"                                     # call()
)
STOP_IDENTS = {"e.g", "i.e", "etc", "vs", "e.g."}


def _indented_code(text: str) -> re.Pattern:
    return re.compile(r"(?m)(^(?: {4}|\t).*\n?)+")


CODE_START = re.compile(
    r"^(def |class |import |from \S+ import|return\b|if\s*\(|for\s*\(|for \w+ in |while |with |try:|except|"
    r"public |private |protected |static |function |const |let |var |\$|@|#include|<\?php|use [A-Z\\]|namespace |"
    r"func |extends |export |async |await |print\(|console\.|[)}\]{]|//|/\*|\*|<[a-zA-Z/!])")
SYMBOLS = set("(){}[];=<>$:\"'`.,_/\\|&*+-#@")


def is_code_line(line: str) -> bool:
    """Heuristic: FreshStack bodies are plain text with code pasted inline (no fences)."""
    s = line.strip()
    if not s:
        return False
    if CODE_START.match(s):
        return True
    if s[-1] in ":;{}()[],=>" and not re.search(r"[.?!]\s*$", s):
        return True
    words = re.findall(r"[A-Za-z]{2,}", s)
    sym = sum(c in SYMBOLS for c in s) / len(s)
    if sym > 0.12 and len(words) < 15:
        return True
    if re.search(r"\w+\(.*\)|\w+\s*=\s*\S|=>|->|::", s) and len(words) <= 8:
        return True
    return False


def strip_code_blocks(text: str) -> str:
    text = FENCED.sub(" ", text)
    text = HTML_PRE.sub(" ", text)
    return "\n".join(l for l in text.splitlines() if not is_code_line(l))


def plain(text: str) -> str:
    text = HTML_CODE.sub(r"\1", text)
    text = INLINE.sub(r"\1", text)
    text = TAG.sub(" ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def code_spans(text: str) -> List[str]:
    """All code (fenced, <pre>, indented, inline) in a markdown/HTML text."""
    spans = [m.group(0) for m in FENCED.finditer(text)]
    spans += [m.group(0) for m in HTML_PRE.finditer(text)]
    spans += [m.group(0) for m in _indented_code(text).finditer(text)]
    spans += INLINE.findall(text) + HTML_CODE.findall(text)
    return spans


def identifiers(text: str) -> List[str]:
    seen, out = set(), []
    for m in IDENT.finditer(text):
        tok = m.group(0).strip(".")
        if len(tok) < 3 or tok.lower() in STOP_IDENTS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def remove_identifiers(text: str) -> str:
    text = IDENT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


URL = re.compile(r"https?://\S+")


def answer_apis(answer_text: str) -> List[str]:
    """API-like identifiers used in the accepted answer (code lines and prose), URLs removed."""
    return identifiers(URL.sub(" ", answer_text))


def build_variants(queries: List[dict], seed: int = 13) -> Dict[str, Dict[str, str]]:
    """queries: dicts with query_id, title, body, answer.  Returns level -> qid -> text."""
    rng = random.Random(seed)
    levels: Dict[str, Dict[str, str]] = {k: {} for k in ["H0", "H1", "H2", "H3", "HM"]}
    apis = {q["query_id"]: answer_apis(q["answer"]) for q in queries}
    qids = [q["query_id"] for q in queries]

    for q in queries:
        qid, title, body = q["query_id"], q["title"], q["body"]
        original = plain(f"{title}\n{body}")
        prose = plain(f"{title}\n{strip_code_blocks(body)}")
        no_hint = remove_identifiers(prose) or plain(title)

        mentioned = set(identifiers(original))
        extra = [a for a in apis[qid] if a not in mentioned][:15]
        # Hints go right after the title so truncation (dense: 512 tokens) never drops them.
        t = plain(title)
        oracle = f"{t} {' '.join(extra)} {original[len(t):].strip()}" if extra else original

        others = [o for o in qids if o != qid and apis[o]]
        wrong = apis[rng.choice(others)][:5] if others else []
        misleading = f"{t} {' '.join(wrong)} {prose[len(t):].strip()}" if wrong else prose

        levels["H0"][qid] = no_hint
        levels["H1"][qid] = prose
        levels["H2"][qid] = original
        levels["H3"][qid] = oracle
        levels["HM"][qid] = misleading
    return levels
