"""Validate LLM-generated SQL before it reaches the database.

Layers of protection:
1. This guard (parse-based checks)
2. The read-only database user (analyst_reader)
3. The statement timeout on that user
"""

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from agent.config import ROW_LIMIT


class UnsafeSQLError(Exception):
    """Raised when SQL fails a safety check."""


# Root types allowed: SELECT and set operations (UNION / INTERSECT / EXCEPT)
_SET_OP = getattr(exp, "SetOperation", exp.Union)
ALLOWED_ROOTS = (exp.Select, _SET_OP)

# Node types that must not appear anywhere in the tree.
# getattr keeps this working across sqlglot versions.
_FORBIDDEN_NAMES = [
    "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "AlterTable",
    "TruncateTable", "Command", "Set", "Grant", "Revoke", "Transaction", "Commit",
    "Rollback", "Copy", "Into", "Lock",
]
FORBIDDEN_NODES = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NAMES if hasattr(exp, name)
)

# Functions that could read files, sleep, change settings or reach other servers
FORBIDDEN_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink", "set_config", "query_to_xml")


# ---------- Step 1: clean ----------

_FENCE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)


def clean_sql(sql: str) -> str:
    sql = _FENCE.sub("", sql.strip()).strip()
    sql = sql.rstrip(";").strip()
    if not sql:
        raise UnsafeSQLError("Empty SQL.")
    return sql


# ---------- Steps 2–4: parse and check ----------

def _parse_single(sql: str) -> exp.Expression:
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except ParseError as e:
        raise UnsafeSQLError(f"SQL could not be parsed: {e}") from e

    if len(statements) != 1:
        raise UnsafeSQLError(f"Expected exactly 1 statement, got {len(statements)}.")
    return statements[0]


def _check_root(tree: exp.Expression) -> None:
    if not isinstance(tree, ALLOWED_ROOTS):
        raise UnsafeSQLError(f"Only SELECT queries are allowed, got {type(tree).__name__}.")


def _check_forbidden_nodes(tree: exp.Expression) -> None:
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"Forbidden operation found: {type(node).__name__}.")


def _check_functions(tree: exp.Expression) -> None:
    for func in tree.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
            raise UnsafeSQLError(f"Forbidden function: {name}.")


def _check_tables(tree: exp.Expression, allowed_tables: set[str]) -> None:
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name or name in cte_names:
            continue
        schema = (table.db or "").lower()
        if schema and schema != "public":
            raise UnsafeSQLError(f"Schema not allowed: {schema}.")
        if name not in allowed_tables:
            raise UnsafeSQLError(f"Unknown table: {name}.")


# ---------- Step 5: limit ----------

def _ensure_limit(tree: exp.Expression, row_limit: int) -> exp.Expression:
    if tree.args.get("limit") is None:
        tree = tree.limit(row_limit)
    return tree


# ---------- Public function ----------

def validate_sql(
    sql: str,
    allowed_tables: set[str],
    row_limit: int = ROW_LIMIT,
) -> str:
    """Return safe, normalised SQL, or raise UnsafeSQLError."""
    cleaned = clean_sql(sql)
    tree = _parse_single(cleaned)

    _check_root(tree)
    _check_forbidden_nodes(tree)
    _check_functions(tree)
    _check_tables(tree, {t.lower() for t in allowed_tables})

    tree = _ensure_limit(tree, row_limit)
    return tree.sql(dialect="postgres", pretty=True)


def allowed_tables_from_layer(layer: dict) -> set[str]:
    """Allowed table names, taken from the semantic layer."""
    return {t["name"] for t in layer["tables"]}


if __name__ == "__main__":
    from agent.semantic import load_semantic_layer

    allowed = allowed_tables_from_layer(load_semantic_layer())

    tests = [
        "SELECT COUNT(*) FROM orders;",
        "```sql\nSELECT * FROM customers\n```",
        "WITH m AS (SELECT DATE_TRUNC('month', order_purchase_timestamp) AS mo FROM orders) SELECT * FROM m",
        "SELECT 1; DROP TABLE orders",
        "DELETE FROM orders",
        "SELECT pg_sleep(30)",
        "SELECT * FROM pg_catalog.pg_user",
        "SELECT * FROM secret_table",
        "SELECT * INTO new_table FROM orders",
    ]
    for sql in tests:
        try:
            print("OK     ", validate_sql(sql, allowed).replace("\n", " "))
        except UnsafeSQLError as e:
            print("BLOCKED", e)