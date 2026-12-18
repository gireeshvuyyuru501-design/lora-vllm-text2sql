"""Latency and throughput of a served model under concurrent load.

    python -m lorasql.benchmark --base-url http://127.0.0.1:8000 --models Qwen/Qwen2.5-0.5B-Instruct sql-lora

Run the models one after another against the SAME server and the same questions. Client-side timings include
HTTP overhead. Results depend heavily on the GPU, so always report the hardware next to the numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx

from .eval_model import load_split
from .llm_client import LLMError, chat_async, make_headers
from .prompt import build_messages


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


async def bench_model(base_url: str, model: str, questions: list[str], requests: int, concurrency: int,
                      api_key: str | None, warmup: int = 3, max_tokens: int = 128) -> dict:
    prompts = [build_messages(questions[i % len(questions)]) for i in range(requests)]
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    completion_tokens = 0
    errors = 0

    async with httpx.AsyncClient(headers=make_headers(api_key), timeout=300) as client:
        for messages in [build_messages(questions[0])] * warmup:  # exclude load and compile time from the measurement
            try:
                await chat_async(client, base_url, model, messages, max_tokens)
            except LLMError:
                pass

        async def one(messages: list[dict]) -> None:
            nonlocal completion_tokens, errors
            async with semaphore:
                try:
                    result = await chat_async(client, base_url, model, messages, max_tokens)
                except LLMError:
                    errors += 1
                    return
                latencies.append(result.latency_s)
                completion_tokens += result.completion_tokens

        started = time.perf_counter()
        await asyncio.gather(*(one(m) for m in prompts))
        wall = time.perf_counter() - started

    ok = len(latencies)
    return {
        "model": model, "requests": requests, "concurrency": concurrency, "ok": ok, "errors": errors,
        "wall_seconds": round(wall, 3),
        "requests_per_second": round(ok / wall, 2) if wall else 0.0,
        "output_tokens_per_second": round(completion_tokens / wall, 1) if wall else 0.0,
        "latency_p50_s": round(percentile(latencies, 50), 4), "latency_p95_s": round(percentile(latencies, 95), 4),
        "latency_mean_s": round(sum(latencies) / ok, 4) if ok else float("nan"),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--models", nargs="+", required=True, help="model names to compare, e.g. the base model id and sql-lora")
    p.add_argument("--split", default="data/test_id.jsonl")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    p.add_argument("--api-key-env", default="VLLM_API_KEY")
    p.add_argument("--hardware", default="", help="free text recorded in the output, e.g. 'Colab T4'")
    p.add_argument("--out", default="results/benchmark.json")
    args = p.parse_args(argv)

    questions = [e["question"] for e in load_split(args.split)]
    api_key = os.environ.get(args.api_key_env)
    rows = []
    for concurrency in args.concurrency:
        for model in args.models:
            rows.append(asyncio.run(bench_model(args.base_url, model, questions, args.requests, concurrency, api_key)))
    print(f"{'model':<34}{'conc':>5}{'req/s':>8}{'tok/s':>9}{'p50 s':>8}{'p95 s':>8}{'errors':>7}")
    for r in rows:
        print(f"{r['model'][:33]:<34}{r['concurrency']:>5}{r['requests_per_second']:>8}{r['output_tokens_per_second']:>9}"
              f"{r['latency_p50_s']:>8}{r['latency_p95_s']:>8}{r['errors']:>7}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"hardware": args.hardware, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
