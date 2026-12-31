"""The semantic layer loads and the prompt is built correctly."""

from agent.prompts import build_system_prompt, business_context
from agent.semantic import format_for_prompt, format_schema_only, load_semantic_layer


def test_layer_has_required_sections():
    layer = load_semantic_layer()
    for section in ("database", "tables", "relationships", "metrics", "rules"):
        assert section in layer


def test_full_prompt_contains_every_table():
    layer = load_semantic_layer()
    text = format_for_prompt(layer)
    for table in layer["tables"]:
        assert f"### {table['name']}" in text


def test_linked_prompt_contains_only_linked_tables_and_their_metrics():
    layer = load_semantic_layer()
    text = format_for_prompt(layer, tables=["orders", "order_items"])
    assert "### orders" in text and "### order_items" in text
    assert "### reviews" not in text
    assert "- revenue:" in text  # its tables are both included
    assert "average_review_score" not in text  # needs reviews


def test_schema_only_has_no_descriptions():
    text = format_schema_only(load_semantic_layer())
    assert "Metrics" not in text and "Rules" not in text


def test_business_details_come_from_the_yaml():
    db = load_semantic_layer()["database"]
    prompt = build_system_prompt("CONTEXT")
    assert db["company"] in prompt and "CONTEXT" in prompt
    assert business_context()["currency_symbol"] == db["currency_symbol"]


def test_metric_tables_and_relationships_refer_to_real_tables():
    layer = load_semantic_layer()
    tables = {t["name"] for t in layer["tables"]}
    for metric in layer["metrics"]:
        assert set(metric.get("tables", [])) <= tables, metric["name"]
    for rel in layer["relationships"]:
        assert rel["from"].split(".")[0] in tables and rel["to"].split(".")[0] in tables
