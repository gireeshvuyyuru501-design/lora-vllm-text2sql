"""Execution accuracy: run the gold SQL and the model's SQL on the sandbox and compare the result sets."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal
from typing import Iterable, Sequence

import duckdb

from .prompt import extract_sql

MAX_ROWS = 2000
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def check_read_only(sql: str) -> str | None:
    """None if `sql` is exactly one SELECT statement, otherwise the reason it is refused."""
    if not sql.strip():
        return "empty query"
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as exc:
        return f"does not parse: {str(exc)[:120]}"
    if len(statements) != 1:
        return "more than one statement"
    if statements[0].type != duckdb.StatementType.SELECT:
        return f"not a SELECT ({statements[0].type.name})"
    return None


def run_query(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[list[tuple] | None, str | None]:
    reason = check_read_only(sql)
    if reason:
        return None, reason
    try:
        cursor = con.cursor()
        rows = cursor.execute(sql).fetchmany(MAX_ROWS + 1)
    except duckdb.Error as exc:
        return None, f"execution error: {str(exc)[:160]}"
    if len(rows) > MAX_ROWS:
        return None, "result too large"
    return rows, None


def _cell(value):
    if isinstance(value, (Decimal, float)):
        return round(float(value), 4)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _normalise(rows: Iterable[Sequence]) -> list[tuple]:
    return [tuple(_cell(v) for v in row) for row in rows]


def results_match(gold: list[tuple], predicted: list[tuple], ordered: bool) -> bool:
    gold_n, pred_n = _normalise(gold), _normalise(predicted)
    if ordered:
        return gold_n == pred_n
    key = lambda row: tuple((v is None, str(v)) for v in row)  # noqa: E731
    return sorted(gold_n, key=key) == sorted(pred_n, key=key)


def score_prediction(con, gold_sql: str, model_reply: str) -> dict:
    """Column names are ignored on purpose: the question is whether the answer values are right."""
    predicted_sql = extract_sql(model_reply)
    gold_rows, gold_error = run_query(con, gold_sql)
    if gold_error:
        raise ValueError(f"Gold SQL failed, fix the dataset: {gold_error}\n{gold_sql}")
    pred_rows, error = run_query(con, predicted_sql)
    correct = pred_rows is not None and results_match(gold_rows, pred_rows, ordered=bool(_ORDER_BY.search(gold_sql)))
    return {"sql": predicted_sql, "valid": error is None, "correct": correct, "error": error}


def evaluate(con, examples: Sequence[dict], replies: Sequence[str]) -> dict:
    if len(examples) != len(replies):
        raise ValueError("examples and replies must have the same length")
    rows, by_family = [], defaultdict(lambda: {"n": 0, "valid": 0, "correct": 0})
    for example, reply in zip(examples, replies):
        scored = score_prediction(con, example["sql"], reply)
        rows.append({"question": example["question"], "family": example["family"], **scored})
        bucket = by_family[example["family"]]
        bucket["n"] += 1
        bucket["valid"] += scored["valid"]
        bucket["correct"] += scored["correct"]
    total = len(rows)
    return {
        "n": total,
        "valid_rate": sum(r["valid"] for r in rows) / total if total else 0.0,
        "execution_accuracy": sum(r["correct"] for r in rows) / total if total else 0.0,
        "by_family": {f: {**b, "accuracy": b["correct"] / b["n"]} for f, b in sorted(by_family.items())},
        "rows": rows,
    }
