"""Build the schema-linking index: one card per table and metric, embedded into pgvector.

Run from the project root (as admin), and again whenever the semantic layer changes:
    uv run python -m agent.schema_index

To build it on Neon instead of local Docker (PowerShell):
    $env:ENV_FILE=".env.neon"
    uv run python -m agent.schema_index
"""

import os

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Importing agent.config loads the env file (ENV_FILE, default .env)
from agent.config import EMBEDDING_DIM, ENV_FILE, ssl_connect_args
from agent.embeddings import embed_texts
from agent.semantic import load_semantic_layer

# ---------- Admin connection (creates a table, so not the read-only user) ----------

admin_url = URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    database=os.environ["POSTGRES_DB"],
)
engine = create_engine(admin_url, connect_args=ssl_connect_args())
READONLY_USER = os.environ["READONLY_USER"]

CREATE_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_docs (
    id        SERIAL PRIMARY KEY,
    kind      VARCHAR(10) NOT NULL CHECK (kind IN ('table', 'metric')),
    name      VARCHAR(100) NOT NULL,
    tables    TEXT[] NOT NULL,
    content   TEXT NOT NULL,
    embedding vector({EMBEDDING_DIM}) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, content)) STORED
);

CREATE INDEX IF NOT EXISTS idx_schema_docs_tsv ON schema_docs USING GIN (tsv);
"""


# ---------- Cards ----------

def _one_line(value) -> str:
    return " ".join(str(value).split())


def table_card(table: dict) -> dict:
    lines = [f"Table {table['name']}: {_one_line(table.get('description', ''))}"]
    if table.get("grain"):
        lines.append(f"Grain: {_one_line(table['grain'])}")
    for col in table.get("columns", []):
        line = f"- {col['name']}: {_one_line(col.get('description', ''))}"
        if col.get("synonyms"):
            line += f" (also called: {', '.join(map(str, col['synonyms']))})"
        if col.get("allowed_values"):
            line += f" Values: {', '.join(map(str, col['allowed_values']))}."
        lines.append(line)
    return {
        "kind": "table",
        "name": table["name"],
        "tables": [table["name"]],
        "content": "\n".join(lines),
    }


def metric_card(metric: dict) -> dict:
    lines = [f"Metric {metric['name']}: {_one_line(metric.get('description', ''))}"]
    if metric.get("synonyms"):
        lines.append(f"Also called: {', '.join(map(str, metric['synonyms']))}")
    tables = list(metric.get("tables", []))
    if tables:
        lines.append(f"Uses tables: {', '.join(tables)}")
    return {
        "kind": "metric",
        "name": metric["name"],
        "tables": tables,
        "content": "\n".join(lines),
    }


def build_cards(layer: dict) -> list[dict]:
    return [table_card(t) for t in layer["tables"]] + [metric_card(m) for m in layer["metrics"]]


# ---------- Store ----------

def to_pgvector(vec: list[float]) -> str:
    """pgvector accepts the text form '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


INSERT_SQL = text(
    "INSERT INTO schema_docs (kind, name, tables, content, embedding) "
    "VALUES (:kind, :name, :tables, :content, CAST(:embedding AS vector))"
)


def main() -> None:
    print(f"Using {ENV_FILE} -> host {admin_url.host}")
    layer = load_semantic_layer()
    cards = build_cards(layer)
    print(f"Embedding {len(cards)} cards...")
    vectors = embed_texts([c["content"] for c in cards])

    with engine.begin() as conn:  # one transaction: all or nothing
        for statement in CREATE_SQL.split(";"):
            if statement.strip():
                conn.execute(text(statement))
        conn.execute(text("TRUNCATE schema_docs RESTART IDENTITY"))
        for card, vec in zip(cards, vectors):
            conn.execute(INSERT_SQL, {**card, "embedding": to_pgvector(vec)})
        # The agent reads this table as the read-only user
        conn.execute(text(f'GRANT SELECT ON schema_docs TO "{READONLY_USER}"'))

    n_tables = sum(c["kind"] == "table" for c in cards)
    n_metrics = sum(c["kind"] == "metric" for c in cards)
    print(f"Stored {n_tables} table cards and {n_metrics} metric cards in schema_docs.")


if __name__ == "__main__":
    main()