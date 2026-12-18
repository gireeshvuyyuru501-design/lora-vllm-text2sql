import asyncio
import json

import pytest

from fake_openai import running_fake
from lorasql.benchmark import bench_model, percentile
from lorasql.data_gen import write_splits
from lorasql.eval_model import collect_replies, load_split, main as eval_main, run


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    write_splits(root, train=60, val=10, test_id=30, test_ood=12)
    gold = {}
    for name in ("test_id", "test_ood", "train"):
        gold.update({e["question"]: e["sql"] for e in load_split(root / f"{name}.jsonl")})
    return root, gold


def test_perfect_model_scores_100_and_base_model_scores_low(data):
    root, gold = data
    with running_fake(gold) as (url, _):
        lora = run(url, "sql-lora", str(root / "test_id.jsonl"), None)
        base = run(url, "Qwen/base", str(root / "test_id.jsonl"), None)
    assert lora["execution_accuracy"] == 1.0 and lora["valid_rate"] == 1.0 and lora["request_failures"] == 0
    assert base["valid_rate"] == 1.0 and base["execution_accuracy"] < 0.2
    assert set(lora["by_family"]) and lora["model"] == "sql-lora" and lora["split"] == "test_id"


def test_partial_model_gets_a_partial_score(data):
    root, gold = data
    with running_fake(gold) as (url, _):
        report = run(url, "half-right", str(root / "test_ood.jsonl"), None)
    assert 0.0 < report["execution_accuracy"] < 1.0


def test_requests_use_the_shared_prompt_and_greedy_decoding(data):
    root, gold = data
    with running_fake(gold) as (url, seen):
        run(url, "sql-lora", str(root / "test_id.jsonl"), None, limit=3)
    body = seen[0]
    assert body["temperature"] == 0.0 and body["messages"][0]["role"] == "system" and "Schema:" in body["messages"][0]["content"]
    assert body["messages"][1]["content"].startswith("Question: ")


def test_api_key_is_sent_and_a_wrong_key_scores_zero_without_crashing(data):
    root, gold = data
    with running_fake(gold, api_key="secret-key") as (url, _):
        good = run(url, "sql-lora", str(root / "test_id.jsonl"), "secret-key", limit=5)
        bad = run(url, "sql-lora", str(root / "test_id.jsonl"), "wrong", limit=5)
    assert good["execution_accuracy"] == 1.0
    assert bad["request_failures"] == 5 and bad["execution_accuracy"] == 0.0


def test_server_errors_count_as_failures(data):
    root, gold = data
    with running_fake(gold, fail_models={"sql-lora"}) as (url, _):
        replies, failures = asyncio.run(collect_replies(load_split(root / "test_id.jsonl")[:4], url, "sql-lora", None))
    assert failures == 4 and replies == [""] * 4


def test_cli_writes_a_json_report_and_never_prints_the_key(data, tmp_path, capsys, monkeypatch):
    root, gold = data
    monkeypatch.setenv("VLLM_API_KEY", "super-secret-value")
    out = tmp_path / "r" / "report.json"
    with running_fake(gold, api_key="super-secret-value") as (url, _):
        eval_main(["--base-url", url, "--model", "sql-lora", "--split", str(root / "test_id.jsonl"), "--out", str(out)])
    captured = capsys.readouterr().out
    assert "execution accuracy" in captured and "super-secret-value" not in captured
    report = json.loads(out.read_text())
    assert report["execution_accuracy"] == 1.0 and len(report["rows"]) == 30


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5 and percentile([1, 2, 3, 4, 5], 100) == 5 and percentile([1, 2, 3, 4, 5], 0) == 1
    assert percentile([], 50) != percentile([], 50)  # NaN


def test_benchmark_measures_latency_throughput_and_errors(data):
    root, gold = data
    questions = [e["question"] for e in load_split(root / "test_id.jsonl")]
    with running_fake(gold, delays={"slow": 0.08, "fast": 0.0}, fail_models={"broken"}) as (url, _):
        slow = asyncio.run(bench_model(url, "slow", questions, requests=12, concurrency=4, api_key=None, warmup=1))
        fast = asyncio.run(bench_model(url, "fast", questions, requests=12, concurrency=4, api_key=None, warmup=1))
        broken = asyncio.run(bench_model(url, "broken", questions, requests=6, concurrency=2, api_key=None, warmup=1))
    assert slow["ok"] == 12 and slow["errors"] == 0 and slow["latency_p50_s"] >= 0.08
    assert fast["latency_p50_s"] < slow["latency_p50_s"] and fast["requests_per_second"] > slow["requests_per_second"]
    assert slow["output_tokens_per_second"] > 0
    assert broken["errors"] == 6 and broken["ok"] == 0


def test_higher_concurrency_raises_throughput_when_the_server_is_latency_bound(data):
    root, gold = data
    questions = [e["question"] for e in load_split(root / "test_id.jsonl")]
    with running_fake(gold, delays={"sql-lora": 0.05}) as (url, _):
        one = asyncio.run(bench_model(url, "sql-lora", questions, 16, 1, None, warmup=1))
        many = asyncio.run(bench_model(url, "sql-lora", questions, 16, 8, None, warmup=1))
    assert many["requests_per_second"] > 2 * one["requests_per_second"]
