"""Load the semantic layer YAML and format it as compact prompt text."""

from pathlib import Path

import yaml

from agent.config import SEMANTIC_LAYER_PATH

REQUIRED_SECTIONS = ("database", "tables", "relationships", "metrics", "rules")


# ---------- Loading ----------

def load_semantic_layer(path: Path | str = SEMANTIC_LAYER_PATH) -> dict:
    """Read the semantic layer YAML into a dict and check its basic structure."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Semantic layer not found at: {path.resolve()}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data:
        raise ValueError(f"Semantic layer is empty: {path}")
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dict at the top level, got {type(data).__name__}")

    missing = [s for s in REQUIRED_SECTIONS if s not in data]
    if missing:
        raise ValueError(f"Semantic layer is missing sections: {missing}")

    return data


# ---------- Helpers ----------

def _one_line(text: str) -> str:
    """Collapse multi-line text (e.g. SQL from YAML '>') into one line."""
    return " ".join(str(text).split())


def _join(values) -> str:
    return ", ".join(str(v) for v in values)


# ---------- Section formatters ----------

def format_overview(db: dict) -> str:
    lines = ["## Database"]
    lines.append(f"Description: {_one_line(db.get('description', ''))}")
    for key, label in (("dialect", "Dialect"), ("currency", "Currency"), ("data_period", "Data period")):
        if db.get(key):
            lines.append(f"{label}: {db[key]}")
    for note in db.get("notes", []):
        lines.append(f"- {note}")
    return "\n".join(lines)


def format_column(col: dict) -> str:
    type_part = col.get("type", "")
    if col.get("unit"):
        type_part += f", {col['unit']}"

    parts = [f"- {col['name']} ({type_part}): {col.get('description', '')}"]
    if col.get("nullable") and col.get("null_meaning"):
        parts.append(f"NULL = {col['null_meaning']}")
    if col.get("allowed_values"):
        parts.append(f"Values: {_join(col['allowed_values'])}")
    if col.get("synonyms"):
        parts.append(f"Synonyms: {_join(col['synonyms'])}")
    return " | ".join(parts)


def format_table(table: dict) -> str:
    lines = [f"### {table['name']}: {table.get('description', '')}"]
    if table.get("grain"):
        lines.append(f"Grain: {table['grain']}")
    if table.get("primary_key"):
        lines.append(f"Primary key: {_join(table['primary_key'])}")
    lines.append("Columns:")
    lines.extend(format_column(c) for c in table.get("columns", []))
    return "\n".join(lines)


def format_relationship(rel: dict) -> str:
    line = f"- {rel['from']} -> {rel['to']} ({rel.get('type', '')}, {rel.get('join', '')} JOIN)"
    if rel.get("note"):
        line += f". Note: {rel['note']}"
    return line


def format_metric(metric: dict) -> str:
    lines = [f"- {metric['name']}: {_one_line(metric.get('description', ''))}"]
    lines.append(f"  SQL: {_one_line(metric['sql'])}")
    if metric.get("filters"):
        lines.append(f"  Filters: {metric['filters']}")
    if metric.get("synonyms"):
        lines.append(f"  Synonyms: {_join(metric['synonyms'])}")
    return "\n".join(lines)


# ---------- Main formatters ----------

def format_for_prompt(layer: dict, tables: list[str] | None = None) -> str:
    """Turn the semantic layer into compact text for the LLM prompt.

    tables=None -> everything. Otherwise only those tables, the relationships
    between them, and the metrics whose tables are all included.
    """
    keep = set(tables) if tables else {t["name"] for t in layer["tables"]}

    selected_tables = [t for t in layer["tables"] if t["name"] in keep]
    selected_rels = [
        r for r in layer["relationships"]
        if r["from"].split(".")[0] in keep and r["to"].split(".")[0] in keep
    ]
    selected_metrics = [m for m in layer["metrics"] if set(m.get("tables", [])) <= keep]

    sections = [
        format_overview(layer["database"]),
        "## Tables\n" + "\n\n".join(format_table(t) for t in selected_tables),
    ]
    if selected_rels:
        sections.append("## Relationships\n" + "\n".join(format_relationship(r) for r in selected_rels))
    if selected_metrics:
        sections.append("## Metrics\n" + "\n".join(format_metric(m) for m in selected_metrics))
    sections.append("## Rules\n" + "\n".join(f"- {r}" for r in layer["rules"]))
    if layer.get("known_issues"):
        sections.append("## Known issues\n" + "\n".join(f"- {i}" for i in layer["known_issues"]))
    return "\n\n".join(sections)


def format_schema_only(layer: dict) -> str:
    """Table and column names with types only: no descriptions, metrics or rules.
    Used for the ablation run (--no-semantic)."""
    lines = ["## Tables"]
    for table in layer["tables"]:
        cols = ", ".join(f"{c['name']} {c.get('type', '')}".strip() for c in table.get("columns", []))
        lines.append(f"- {table['name']}({cols})")
    return "\n".join(lines)


if __name__ == "__main__":
    text = format_for_prompt(load_semantic_layer())
    print(text)
    print(f"\n--- {len(text):,} characters, about {len(text) // 4:,} tokens ---")