import pytest

from lorasql.evaluate import check_read_only, evaluate, results_match, run_query, score_prediction
from lorasql.seed_db import build_sandbox


@pytest.fixture(scope="module")
def con():
    return build_sandbox()


def test_sandbox_is_deterministic_and_populated(con):
    other = build_sandbox()
    q = "SELECT COUNT(*), SUM(amount_usd) FROM V_ORDERS"
    assert con.execute(q).fetchall() == other.execute(q).fetchall() == [(3000, con.execute("SELECT SUM(amount_usd) FROM V_ORDERS").fetchone()[0])]


@pytest.mark.parametrize("sql", [
    "DROP TABLE V_ORDERS", "DELETE FROM V_ORDERS", "INSERT INTO V_ORDERS VALUES (1,1,'2024-01-01','X',1,'NA')",
    "SELECT 1; DROP TABLE V_ORDERS", "CREATE TABLE x AS SELECT 1", "COPY V_ORDERS TO '/tmp/leak.csv'", "ATTACH '/tmp/x.db'", "",
    "SELEC nonsense",
])
def test_non_select_and_broken_statements_are_refused(con, sql):
    assert check_read_only(sql) is not None
    assert run_query(con, sql)[0] is None
    assert con.execute("SELECT COUNT(*) FROM V_ORDERS").fetchone()[0] == 3000  # nothing was changed


def test_selects_and_ctes_are_allowed(con):
    assert check_read_only("SELECT 1") is None
    assert check_read_only("WITH a AS (SELECT 1 AS x) SELECT * FROM a") is None


def test_file_and_config_access_are_blocked_inside_a_select(con):
    for sql in ("SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM read_text('/etc/hostname')",
                "SELECT * FROM glob('/*')"):
        rows, error = run_query(con, sql)
        assert rows is None and error and "execution error" in error
    with pytest.raises(Exception):
        con.execute("SET enable_external_access=true")


def test_runtime_errors_become_invalid_not_exceptions(con):
    rows, error = run_query(con, "SELECT nonexistent_column FROM V_ORDERS")
    assert rows is None and "execution error" in error


@pytest.mark.parametrize("gold,pred,ordered,expected", [
    ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], False, True),
    ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], True, False),
    ([(1.00001,)], [(1.00002,)], False, True),       # rounded to 4 decimals
    ([(1.5,)], [(1.6,)], False, False),
    ([(None,)], [(None,)], False, True),
    ([(1,)], [(1,), (1,)], False, False),            # duplicates matter
    ([], [], False, True),
])
def test_results_match(gold, pred, ordered, expected):
    assert results_match(gold, pred, ordered) is expected


def test_decimal_and_float_and_date_values_compare_equal(con):
    gold = "SELECT SUM(amount_usd) AS total FROM V_ORDERS WHERE region = 'NA'"
    pred = "SELECT CAST(SUM(amount_usd) AS DOUBLE) FROM V_ORDERS WHERE region = 'NA'"
    assert score_prediction(con, gold, pred)["correct"]
    dates = "SELECT DATE_TRUNC('month', order_date) AS m, COUNT(*) FROM V_ORDERS GROUP BY 1 ORDER BY 1"
    assert score_prediction(con, dates, dates)["correct"]


def test_column_aliases_do_not_matter_but_values_do(con):
    gold = "SELECT COUNT(*) AS order_count FROM V_ORDERS WHERE region = 'NA'"
    assert score_prediction(con, gold, "```sql\nSELECT COUNT(*) AS n FROM V_ORDERS WHERE region = 'NA'\n```")["correct"]
    wrong = score_prediction(con, gold, "SELECT COUNT(*) FROM V_ORDERS WHERE region = 'EMEA'")
    assert wrong["valid"] and not wrong["correct"]


def test_order_only_matters_when_gold_has_order_by(con):
    gold = "SELECT segment, COUNT(*) FROM V_CUSTOMERS GROUP BY segment ORDER BY segment"
    reverse = "SELECT segment, COUNT(*) FROM V_CUSTOMERS GROUP BY segment ORDER BY segment DESC"
    assert not score_prediction(con, gold, reverse)["correct"]
    unordered = "SELECT segment, COUNT(*) FROM V_CUSTOMERS GROUP BY segment"
    assert score_prediction(con, unordered, reverse)["correct"]


def test_a_broken_gold_query_raises_so_dataset_bugs_are_not_hidden(con):
    with pytest.raises(ValueError, match="Gold SQL failed"):
        score_prediction(con, "SELECT nope FROM V_ORDERS", "SELECT 1")


def test_evaluate_aggregates_by_family(con):
    examples = [
        {"question": "q1", "sql": "SELECT COUNT(*) FROM V_ORDERS", "family": "a"},
        {"question": "q2", "sql": "SELECT COUNT(*) FROM V_ORDERS", "family": "a"},
        {"question": "q3", "sql": "SELECT 'UNANSWERABLE' AS reason", "family": "b"},
    ]
    replies = ["SELECT COUNT(*) FROM V_ORDERS", "DROP TABLE V_ORDERS", "```sql\nSELECT 'UNANSWERABLE' AS reason\n```"]
    report = evaluate(con, examples, replies)
    assert report["n"] == 3 and report["valid_rate"] == pytest.approx(2 / 3) and report["execution_accuracy"] == pytest.approx(2 / 3)
    assert report["by_family"]["a"]["correct"] == 1 and report["by_family"]["b"]["accuracy"] == 1.0
    with pytest.raises(ValueError):
        evaluate(con, examples, replies[:2])
