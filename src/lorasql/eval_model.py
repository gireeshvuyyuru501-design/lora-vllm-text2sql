"""Score a served model on a split by execution accuracy.

    python -m lorasql.eval_model --base-url http://127.0.0.1:8000 --model sql-lora --split data/test_id.jsonl

Use the adapter name for the fine-tuned model (sql-lora) and the base model id for the base model, against the same server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import httpx

from .evaluate import evaluate
from .llm_client import LLMError, chat_async, make_headers
from .prompt import build_messages
from .seed_db import build_sandbox


def load_split(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


async def collect_replies(examples: list[dict], base_url: str, model: str, api_key: str | None,
                          concurrency: int = 8, max_tokens: int = 256) -> tuple[list[str], int]:
    """Returns (replies, number of failed requests). A failed request becomes an empty reply, which scores as wrong."""
    semaphore = asyncio.Semaphore(concurrency)
    failures = 0

    async with httpx.AsyncClient(headers=make_headers(api_key), timeout=120) as client:
        async def one(example: dict) -> str:
            nonlocal failures
            async with semaphore:
                try:
                    return (await chat_async(client, base_url, model, build_messages(example["question"]), max_tokens)).text
                except LLMError:
                    failures += 1
                    return ""

        replies = await asyncio.gather(*(one(e) for e in examples))
    return list(replies), failures


def run(base_url: str, model: str, split: str, api_key: str | None, concurrency: int = 8, limit: int | None = None) -> dict:
    examples = load_split(split)[:limit]
    replies, failures = asyncio.run(collect_replies(examples, base_url, model, api_key, concurrency))
    report = evaluate(build_sandbox(), examples, replies)
    report.update({"model": model, "split": Path(split).stem, "request_failures": failures})
    return report


def print_report(report: dict) -> None:
    print(f"\nmodel={report['model']}  split={report['split']}  n={report['n']}  request_failures={report['request_failures']}")
    print(f"  valid SQL rate      {report['valid_rate']:.1%}\n  execution accuracy  {report['execution_accuracy']:.1%}")
    for family, b in report["by_family"].items():
        print(f"    {family:<22} {b['correct']:>3}/{b['n']:<3} {b['accuracy']:.0%}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--api-key-env", default="VLLM_API_KEY", help="name of the environment variable holding the server API key")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", help="write the full report (including every row) to this JSON file")
    args = p.parse_args(argv)
    report = run(args.base_url, args.model, args.split, os.environ.get(args.api_key_env), args.concurrency, args.limit)
    print_report(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
