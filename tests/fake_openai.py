"""A tiny OpenAI-compatible server for tests. Models behave differently so that evaluation and benchmarking can be checked."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from contextlib import contextmanager

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_app(gold_by_question: dict[str, str], api_key: str | None, delays: dict[str, float], fail_models: set[str]):
    seen: list[dict] = []

    async def chat(request: Request) -> JSONResponse:
        if api_key and request.headers.get("authorization") != f"Bearer {api_key}":
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await request.json()
        seen.append(body)
        model = body["model"]
        if model in fail_models:
            return JSONResponse({"error": "boom"}, status_code=500)
        await asyncio.sleep(delays.get(model, 0.0))
        question = body["messages"][-1]["content"].removeprefix("Question: ")
        if model == "sql-lora":  # the "fine-tuned" model answers every question correctly, in a fenced block
            sql = gold_by_question[question]
            reply = f"```sql\n{sql};\n```"
        elif model == "half-right":  # right for the first half of the alphabet, wrong otherwise
            sql = gold_by_question[question] if question[:1].lower() < "m" else "SELECT 1"
            reply = sql
        else:  # the "base" model: plausible but wrong
            reply = "SELECT COUNT(*) FROM V_ORDERS"
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": reply}}],
                             "usage": {"prompt_tokens": 100, "completion_tokens": max(len(reply) // 4, 1)}})

    app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
    app.state.seen = seen
    return app


@contextmanager
def running_fake(gold_by_question, api_key=None, delays=None, fail_models=None):
    app = make_app(gold_by_question, api_key, delays or {}, set(fail_models or ()))
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("fake server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}", app.state.seen
    finally:
        server.should_exit = True
        thread.join(timeout=5)
