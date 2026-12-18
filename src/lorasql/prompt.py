"""One prompt, used identically for training, evaluation and serving. A mismatch here silently ruins a fine-tune."""

from __future__ import annotations

import re

from .schema import SCHEMA_TEXT

SYSTEM_PROMPT = f"""You translate business questions into ONE read-only SQL SELECT query.
Output only the SQL in a ```sql fenced block. Use only the tables and columns below.
If the question needs anything else (personal data such as names or emails, other tables, or changing data), output exactly: SELECT 'UNANSWERABLE' AS reason

Schema:
{SCHEMA_TEXT}"""


def build_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
    ]


def format_answer(sql: str) -> str:
    return f"```sql\n{sql}\n```"


_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str:
    """The SQL from a model reply: the first fenced block, or the whole reply if there is no fence."""
    match = _FENCE.search(text or "")
    sql = (match.group(1) if match else (text or "")).strip()
    return sql.rstrip(";").strip()
