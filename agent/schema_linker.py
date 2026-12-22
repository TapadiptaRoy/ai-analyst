"""Find the tables and metrics a question needs (schema linking).

Hybrid search over schema_docs:
  1. meaning search (pgvector, cosine distance)
  2. keyword search (Postgres full-text)
  3. merge with Reciprocal Rank Fusion (RRF)
  4. collect the tables of the top cards
  5. add tables the question explicitly mentions ("seller", "category", ...)
  6. add tables needed to join them (shortest paths over the relationships)
"""

import re
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

from sqlalchemy import text

from agent.db import engine
from agent.embeddings import embed_text
from agent.semantic import load_semantic_layer

VECTOR_K = 5      # cards from meaning search
KEYWORD_K = 5     # cards from keyword search
TOP_N = 6         # cards kept after merging
RRF_K = 60        # standard RRF constant


@dataclass
class LinkResult:
    tables: list[str]
    metrics: list[str]
    hits: list[tuple[str, str, float]] = field(default_factory=list)  # (kind, name, score)
    mentioned: list[str] = field(default_factory=list)
    fallback: bool = False


# ---------- Searches ----------

def _to_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


VECTOR_SQL = text("""
    SELECT id, kind, name, tables
    FROM schema_docs
    ORDER BY embedding <=> CAST(:qvec AS vector)
    LIMIT :k
""")

# plainto_tsquery joins words with AND; replacing & with | makes it "any word matches"
KEYWORD_SQL = text("""
    SELECT d.id, d.kind, d.name, d.tables
    FROM schema_docs d,
         to_tsquery('english', replace(plainto_tsquery('english', :q)::text, '&', '|')) AS query
    WHERE d.tsv @@ query
    ORDER BY ts_rank(d.tsv, query) DESC
    LIMIT :k
""")


def _search(question: str) -> tuple[list, list]:
    qvec = _to_pgvector(embed_text(question))
    with engine.connect() as conn:
        vector_rows = conn.execute(VECTOR_SQL, {"qvec": qvec, "k": VECTOR_K}).fetchall()
        keyword_rows = conn.execute(KEYWORD_SQL, {"q": question, "k": KEYWORD_K}).fetchall()
    return vector_rows, keyword_rows


def _rrf(*ranked_lists: list) -> list[tuple]:
    """Merge ranked lists: each row scores 1 / (RRF_K + rank) per list it appears in."""
    scores: dict[int, float] = {}
    rows: dict[int, tuple] = {}
    for ranked in ranked_lists:
        for rank, row in enumerate(ranked, start=1):
            scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (RRF_K + rank)
            rows[row.id] = row
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [(rows[i], scores[i]) for i in ordered]


# ---------- Explicit mentions ----------

@lru_cache(maxsize=1)
def _mention_map() -> list[tuple[re.Pattern, str]]:
    """(pattern, table) pairs from each table's `mentions` in the semantic layer."""
    layer = load_semantic_layer()
    pairs = []
    for table in layer["tables"]:
        words = set(table.get("mentions", [])) | {table["name"]}
        for word in words:
            # whole word, optional plural "s", case-insensitive
            pattern = re.compile(rf"\b{re.escape(str(word).lower())}s?\b")
            pairs.append((pattern, table["name"]))
    return pairs


def _mentioned_tables(question: str) -> set[str]:
    q = question.lower().replace("_", " ")
    return {table for pattern, table in _mention_map() if pattern.search(q)}


# ---------- Join paths ----------

@lru_cache(maxsize=1)
def _graph() -> tuple[dict[str, set[str]], frozenset[str]]:
    """Undirected table graph from the semantic layer's relationships."""
    layer = load_semantic_layer()
    all_tables = frozenset(t["name"] for t in layer["tables"])
    graph: dict[str, set[str]] = {t: set() for t in all_tables}
    for rel in layer["relationships"]:
        a = rel["from"].split(".")[0]
        b = rel["to"].split(".")[0]
        if "geolocation" in (a, b):
            continue  # zip-code links are for maps only, never a join path between other tables
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    return graph, all_tables


def _shortest_path(graph: dict[str, set[str]], sources: set[str], target: str) -> list[str]:
    """Shortest path from any table in `sources` to `target` (BFS)."""
    queue = deque([[s] for s in sources])
    seen = set(sources)
    while queue:
        path = queue.popleft()
        if path[-1] == target:
            return path
        for nxt in graph.get(path[-1], ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(path + [nxt])
    return [target]  # not reachable: add it alone


def connect_tables(tables: set[str]) -> set[str]:
    """Add the tables needed so that all chosen tables can be joined."""
    graph, _ = _graph()
    if len(tables) <= 1:
        return set(tables)
    remaining = sorted(tables)
    connected = {remaining.pop(0)}
    for target in remaining:
        if target not in connected:
            connected.update(_shortest_path(graph, connected, target))
    return connected


# ---------- Public ----------

def link(question: str) -> LinkResult:
    _, all_tables = _graph()
    vector_rows, keyword_rows = _search(question)
    merged = _rrf(vector_rows, keyword_rows)[:TOP_N]
    mentioned = _mentioned_tables(question) & all_tables

    chosen: set[str] = set(mentioned)
    metrics: list[str] = []
    for row, _score in merged:
        chosen.update(t for t in row.tables if t in all_tables)
        if row.kind == "metric":
            metrics.append(row.name)

    if not chosen:
        return LinkResult(tables=sorted(all_tables), metrics=metrics, fallback=True)

    tables = connect_tables(chosen)
    hits = [(row.kind, row.name, round(score, 4)) for row, score in merged]
    return LinkResult(tables=sorted(tables), metrics=metrics, hits=hits, mentioned=sorted(mentioned))


if __name__ == "__main__":
    for q in [
        "What was the total revenue in 2017?",
        "Which state has the most customers?",
        "Top 5 categories by revenue",
        "How many reviews gave a score of 5?",
        "Average delivery time for sellers in SP",
        "Kitne orders cancel hue?",
    ]:
        r = link(q)
        print(f"\nQ: {q}")
        print(f"   tables:    {r.tables}{'  (fallback)' if r.fallback else ''}")
        print(f"   mentioned: {r.mentioned}")
        print(f"   metrics:   {r.metrics}")