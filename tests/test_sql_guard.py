"""The SQL guard: safe SELECTs pass (with a LIMIT); anything else is blocked."""

import pytest

from agent.sql_guard import UnsafeSQLError, validate_sql

ALLOWED = {"orders", "customers", "order_items", "payments", "reviews"}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM orders",
        "SELECT COUNT(*) FROM orders;",
        "```sql\nSELECT * FROM customers\n```",
        "WITH m AS (SELECT order_id FROM orders) SELECT * FROM m",
        "SELECT order_id FROM orders UNION SELECT order_id FROM payments",
        "SELECT * FROM orders WHERE order_id IN (SELECT order_id FROM reviews)",
    ],
)
def test_safe_queries_pass(sql):
    validate_sql(sql, ALLOWED)


def test_limit_is_added_when_missing():
    assert "LIMIT 100" in validate_sql("SELECT * FROM orders", ALLOWED, row_limit=100)


def test_existing_limit_is_kept():
    out = validate_sql("SELECT * FROM orders LIMIT 5", ALLOWED, row_limit=100)
    assert "LIMIT 5" in out and "LIMIT 100" not in out


def test_cte_names_are_not_treated_as_unknown_tables():
    validate_sql("WITH latest AS (SELECT * FROM reviews) SELECT * FROM latest", ALLOWED)


@pytest.mark.parametrize(
    "sql, reason",
    [
        ("SELECT 1; DROP TABLE orders", "statement"),
        ("DELETE FROM orders", "SELECT"),
        ("UPDATE orders SET order_status = 'x'", "SELECT"),
        ("DROP TABLE orders", "SELECT"),
        ("INSERT INTO orders VALUES (1)", "SELECT"),
        ("SELECT pg_sleep(30)", "function"),
        ("SELECT * FROM pg_catalog.pg_user", "Schema"),
        ("SELECT * FROM secret_table", "Unknown table"),
        ("SELECT * INTO new_table FROM orders", "Forbidden"),
        ("", "Empty"),
        ("SELEC * FRM orders", ""),
    ],
)
def test_unsafe_queries_are_blocked(sql, reason):
    with pytest.raises(UnsafeSQLError) as exc:
        validate_sql(sql, ALLOWED)
    assert reason.lower() in str(exc.value).lower()
