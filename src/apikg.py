"""A lightweight API knowledge graph built from the Python source in a FreshStack corpus,
and KG-guided query expansion (KG-PRF).

Graph (one module per corpus/library, built automatically):
  nodes : module, class, function, method
  edges : defined-in (class/function -> module), member-of (method -> class),
          inherits-from (class -> base class name)
Documentation chunks link to API nodes through the identifiers they mention.

KG-PRF differs from API-PRF in two ways:
  1. candidate expansion terms must resolve to an API entity *defined* in the corpus source
     (classes, functions, methods), which removes variables, file names, hosts and other
     identifier-shaped noise;
  2. method candidates bring their owning class along (member-of edge) when the method name is
     unambiguous, so the query gets the qualified concept, not a bare verb like ``invoke``.
"""
from __future__ import annotations

import ast
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .expansion import inject_terms
from .hints import identifiers

_SPAN = re.compile(r"_(\d+)_(\d+)$")


@dataclass
class APIKG:
    classes: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))    # class -> modules
    bases: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))      # class -> base names
    methods: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))    # method -> classes
    functions: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))  # function -> modules
    defined_in_doc: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))  # entity -> doc ids
    files_parsed: int = 0
    files_failed: int = 0

    # ------------------------------------------------------------------ build
    @classmethod
    def from_corpus(cls, doc_ids: List[str], docs: List[str]) -> "APIKG":
        kg = cls()
        files: Dict[str, list] = defaultdict(list)
        for did, text in zip(doc_ids, docs):
            m = _SPAN.search(did)
            path = did[: m.start()] if m else did
            if path.endswith(".py"):
                files[path].append((int(m.group(1)) if m else 0, did, text))
        # Godot-style XML class reference (doc/classes/*.xml): class, inherits, methods, members
        xml_files: Dict[str, list] = defaultdict(list)
        for did, text in zip(doc_ids, docs):
            m = _SPAN.search(did)
            path = did[: m.start()] if m else did
            if path.endswith(".xml") and "/doc/classes/" in path:
                xml_files[path].append((int(m.group(1)) if m else 0, did, text))
        for path, parts in xml_files.items():
            parts.sort()
            kg._add_class_xml("".join(t for _, _, t in parts), path, [d for _, d, _ in parts])
        for path, parts in files.items():
            parts.sort()
            source = "".join(t for _, _, t in parts)
            module = path[:-3].replace("/", ".")
            try:
                tree = ast.parse(source)
            except (SyntaxError, ValueError):
                kg.files_failed += 1
                kg._regex_fallback(source, module)
                continue
            kg.files_parsed += 1
            kg._visit(tree, module)
            for _, did, text in parts:          # which chunk defines which entity
                for name in re.findall(r"^\s*(?:class|def|async def)\s+([A-Za-z_]\w*)", text, re.M):
                    kg.defined_in_doc[name].add(did)
        return kg

    def _add_class_xml(self, xml: str, path: str, chunk_ids: List[str]):
        """Parse one Godot class-reference XML file (regex, so split/partial files still work)."""
        m = re.search(r'<class\s+name="([^"]+)"(?:\s+inherits="([^"]+)")?', xml)
        if not m:
            return
        cls, base = m.group(1), m.group(2)
        self.classes[cls].add(path)
        if base:
            self.bases[cls].add(base)
        for tag in ("method", "member", "signal"):
            for name in re.findall(rf'<{tag}\s+name="([^"]+)"', xml):
                if not name.startswith("_"):
                    self.methods[name].add(cls)
        for did in chunk_ids:
            self.defined_in_doc[cls].add(did)
        self.files_parsed += 1

    def _visit(self, tree: ast.AST, module: str):
        for node in tree.body if isinstance(tree, ast.Module) else []:
            if isinstance(node, ast.ClassDef):
                self._add_class(node, module)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("__"):
                self.functions[node.name].add(module)

    def _add_class(self, node: ast.ClassDef, module: str):
        self.classes[node.name].add(module)
        for b in node.bases:
            name = b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", None)
            if name:
                self.bases[node.name].add(name)
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                self.methods[item.name].add(node.name)
            elif isinstance(item, ast.ClassDef):
                self._add_class(item, module)

    def _regex_fallback(self, source: str, module: str):
        current = None
        for line in source.splitlines():
            m = re.match(r"class\s+([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?", line)
            if m:
                current = m.group(1)
                self.classes[current].add(module)
                for b in (m.group(2) or "").split(","):
                    b = b.strip().split(".")[-1].split("[")[0]
                    if re.fullmatch(r"[A-Za-z_]\w*", b or ""):
                        self.bases[current].add(b)
                continue
            m = re.match(r"(\s*)(?:async\s+)?def\s+([A-Za-z_]\w*)", line)
            if m:
                if m.group(1) and current and not m.group(2).startswith("_"):
                    self.methods[m.group(2)].add(current)
                elif not m.group(1) and not m.group(2).startswith("__"):
                    self.functions[m.group(2)].add(module)
                    current = None

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        return {
            "files_parsed": self.files_parsed, "files_regex_fallback": self.files_failed,
            "classes": len(self.classes), "functions": len(self.functions), "methods": len(self.methods),
            "member_of_edges": sum(len(v) for v in self.methods.values()),
            "inherits_edges": sum(len(v) for v in self.bases.values()),
        }

    # ------------------------------------------------------------------ lookup
    def resolve(self, ident: str) -> Optional[tuple]:
        """Map an identifier to (kind, canonical name, owner) if it is a known API entity."""
        parts = [p for p in re.split(r"\.|::|->", ident.lstrip("@$")) if p]
        if not parts:
            return None
        last = parts[-1]
        if last in self.classes:
            return ("class", last, None)
        if len(parts) >= 2 and parts[-2] in self.classes and last in self.methods \
                and parts[-2] in self.methods[last]:
            return ("method", last, parts[-2])
        if last in self.methods:
            owners = self.methods[last]
            return ("method", last, next(iter(owners)) if len(owners) == 1 else None)
        if last in self.functions:
            return ("function", last, None)
        return None


def kg_repair(query: str, title: str, top_docs: List[str], kg: APIKG, df: Counter, n_docs: int,
              n_terms: int = 3, min_docs: int = 2, max_df: float = 0.05) -> str:
    """Near-miss repair: for API entities the query names, find *other members of the same
    classes* (member-of edges) that appear in the first-pass results, and add the best ones.

    A query naming `CharacterBody2D.move_and_collide` when the answer needs `move_and_slide`
    gets the right class's other members as candidates; feedback documents pick among them.
    Uses only the query, the graph, and the first-pass results (no answer information).
    """
    owners: Set[str] = set()
    present = set()
    for ident in identifiers(query):
        parts = [p for p in re.split(r"\.|::|->", ident.lstrip("@$")) if p]
        if len(parts) >= 2 and parts[-2] in kg.classes:   # 'Class.member': the user named the class
            owners.add(parts[-2])
        r = kg.resolve(ident)
        if not r:
            continue
        kind, name, own = r
        present.add(name)
        if kind == "class":
            owners.add(name)
        elif kind == "method":
            if own:
                owners.add(own)
            elif len(kg.methods.get(name, ())) <= 5:      # ambiguous names: only small owner sets
                owners.update(kg.methods[name])
    if not owners:
        return query
    for cls in list(owners):                              # inherited members: up to two base levels
        frontier = set(kg.bases.get(cls, ()))
        for _ in range(2):
            owners |= frontier
            frontier = {b for f in frontier for b in kg.bases.get(f, ())} - owners
    counts: Counter = Counter()
    for d in top_docs:
        seen = set()
        for ident in identifiers(d[:4000]):
            r = kg.resolve(ident)
            if r and r[0] == "method" and r[1] not in present and len(r[1]) >= 4 \
                    and kg.methods.get(r[1], set()) & owners:
                seen.add(r[1])
        counts.update(seen)
    scored = sorted(((c * math.log((n_docs + 1) / (df.get(m, 0) + 1)), m) for m, c in counts.items()
                     if c >= min_docs and df.get(m, 0) < max_df * n_docs), reverse=True)
    return inject_terms(query, title, [m for _, m in scored[:n_terms]])


def kg_prf(query: str, title: str, top_docs: List[str], kg: APIKG, df: Counter, n_docs: int,
           n_terms: int = 5, min_docs: int = 2, max_df: float = 0.01, neighbors: bool = True) -> str:
    """KG-guided expansion: keep only feedback identifiers that are API entities defined in the
    corpus; for methods, add the owning class (member-of) when it is unambiguous."""
    present = {r[1] for i in identifiers(query) if (r := kg.resolve(i))}
    counts: Counter = Counter()
    owner: Dict[str, Optional[str]] = {}
    for d in top_docs:
        seen = set()
        for ident in identifiers(d[:4000]):
            r = kg.resolve(ident)
            if not r or len(r[1]) < 4:
                continue
            kind, name, own = r
            seen.add(name)
            if kind == "method" and own:
                owner[name] = own
        counts.update(seen)
    scored = []
    for name, c in counts.items():
        if c < min_docs or name in present or df.get(name, 0) >= max_df * n_docs:
            continue
        idf = math.log((n_docs + 1) / (df.get(name, 0) + 1))
        scored.append((c * idf, name))
    terms: List[str] = []
    for _, name in sorted(scored, reverse=True):
        if len(terms) >= n_terms:
            break
        if name not in terms:
            terms.append(name)
        own = owner.get(name)
        if neighbors and own and own not in terms and own not in present and len(terms) < n_terms:
            terms.append(own)
    return inject_terms(query, title, terms)
