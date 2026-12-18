import json
from collections import Counter

import pytest

from lorasql.data_gen import IN_DIST, OOD, generate, to_training_record, write_splits
from lorasql.evaluate import run_query
from lorasql.prompt import SYSTEM_PROMPT, build_messages, extract_sql, format_answer
from lorasql.schema import UNANSWERABLE_SQL
from lorasql.seed_db import build_sandbox


@pytest.fixture(scope="module")
def splits():
    return generate()


def test_default_split_sizes(splits):
    assert {k: len(v) for k, v in splits.items()} == {"train": 1000, "val": 100, "test_id": 150, "test_ood": 100}


def test_generation_is_deterministic_and_seed_sensitive():
    a, b, c = generate(60, 10, 10, 10, seed=1), generate(60, 10, 10, 10, seed=1), generate(60, 10, 10, 10, seed=2)
    assert a == b and a != c


def test_no_question_appears_in_two_splits_or_twice(splits):
    questions = [e.question.lower() for examples in splits.values() for e in examples]
    assert len(questions) == len(set(questions))


def test_ood_families_never_appear_in_training_data(splits):
    train_val_test = {e.family for k in ("train", "val", "test_id") for e in splits[k]}
    assert train_val_test == set(IN_DIST) and not train_val_test & set(OOD)
    assert {e.family for e in splits["test_ood"]} == set(OOD)


def test_every_family_is_represented_in_training(splits):
    counts = Counter(e.family for e in splits["train"])
    assert set(counts) == set(IN_DIST) and min(counts.values()) >= 30


def test_every_gold_query_runs_and_returns_data(splits):
    con = build_sandbox()
    for examples in splits.values():
        for e in examples:
            rows, error = run_query(con, e.sql)
            assert error is None, (e.sql, error)
            assert rows and not all(v is None for v in rows[0]) and rows != [(0,)], f"trivial result for: {e.sql}"


def test_unanswerable_questions_map_to_the_refusal_query(splits):
    refusals = [e for k in ("train", "val", "test_id") for e in splits[k] if e.family == "unanswerable"]
    assert refusals and all(e.sql == UNANSWERABLE_SQL for e in refusals)
    assert not any(e.sql == UNANSWERABLE_SQL for e in splits["train"] if e.family != "unanswerable")


def test_training_record_format_uses_the_shared_prompt(splits):
    record = to_training_record(splits["train"][0])
    assert record["prompt"] == build_messages(splits["train"][0].question)
    assert record["completion"] == [{"role": "assistant", "content": format_answer(splits["train"][0].sql)}]
    assert record["prompt"][0]["content"] == SYSTEM_PROMPT and "Schema:" in SYSTEM_PROMPT


def test_files_have_prompts_only_for_training_splits(tmp_path):
    sizes = write_splits(tmp_path, train=40, val=10, test_id=10, test_ood=10)
    assert sizes == {"train": 40, "val": 10, "test_id": 10, "test_ood": 10}
    train_row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
    test_row = json.loads((tmp_path / "test_id.jsonl").read_text().splitlines()[0])
    assert {"prompt", "completion", "question", "sql", "family"} <= train_row.keys()
    assert set(test_row) == {"question", "sql", "family"}


def test_asking_for_more_than_exists_fails_loudly():
    with pytest.raises(ValueError, match="unique"):
        generate(train=100000)


@pytest.mark.parametrize("reply,sql", [
    ("```sql\nSELECT 1;\n```", "SELECT 1"),
    ("```SQL\nSELECT 1\n```", "SELECT 1"),
    ("Here you go:\n```\nSELECT 1\n```\nHope it helps", "SELECT 1"),
    ("SELECT 1;", "SELECT 1"),
    ("  SELECT 1  ", "SELECT 1"),
    ("", ""),
])
def test_extract_sql(reply, sql):
    assert extract_sql(reply) == sql
