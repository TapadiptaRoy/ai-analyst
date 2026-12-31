"""The eval set itself is valid: catches typos before they waste an eval run."""

from collections import Counter
from pathlib import Path

import sqlglot
import yaml
from sqlglot import exp

from agent.semantic import load_semantic_layer

QUESTIONS = yaml.safe_load((Path(__file__).resolve().parents[1] / "eval" / "questions.yaml").read_text(encoding="utf-8"))["questions"]
REQUIRED = ("id", "split", "question", "expected", "order_matters", "difficulty", "category", "language")


def test_ids_are_unique():
    duplicates = [i for i, n in Counter(q["id"] for q in QUESTIONS).items() if n > 1]
    assert not duplicates


def test_every_question_has_required_fields_and_valid_values():
    for q in QUESTIONS:
        assert all(k in q for k in REQUIRED), q.get("id")
        assert q["split"] in {"dev", "test"}
        assert q["expected"] in {"result", "no_answer"}
        assert q["difficulty"] in {"easy", "medium", "hard"}


def test_expected_matches_gold_sql():
    for q in QUESTIONS:
        if q["expected"] == "result":
            assert q.get("gold_sql"), q["id"]
        else:
            assert not q.get("gold_sql"), q["id"]


def test_gold_sql_parses_and_uses_only_known_tables():
    tables = {t["name"] for t in load_semantic_layer()["tables"]}
    for q in QUESTIONS:
        if not q.get("gold_sql"):
            continue
        tree = sqlglot.parse_one(q["gold_sql"], read="postgres")
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        used = {t.name.lower() for t in tree.find_all(exp.Table) if t.name and t.name.lower() not in ctes}
        assert used <= tables, f"{q['id']} uses unknown tables: {used - tables}"
