import asyncio
import os
import random
import re

from fastapi import FastAPI, Response
from pydantic import BaseModel

app = FastAPI(title="Mock LLM Service")

_state = {"mode": os.environ.get("MOCK_LLM_MODE", "normal")}
_flaky_counter = {"n": 0}

_token_re = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Actual token count: split on whitespace and punctuation, count the
    resulting non-empty pieces."""
    return len(_token_re.findall(text))


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 200


class ModeRequest(BaseModel):
    mode: str


@app.get("/admin/mode")
async def get_mode():
    return {"mode": _state["mode"]}


@app.post("/admin/mode")
async def set_mode(req: ModeRequest):
    """Test/ops helper: flip the deterministic mode at runtime, e.g. to
    simulate an outage and then recovery within a single test run."""
    _state["mode"] = req.mode
    _flaky_counter["n"] = 0
    return {"mode": _state["mode"]}


@app.post("/v1/completions")
async def completions(req: CompletionRequest, response: Response):
    mode = _state["mode"]

    if mode == "down":
        response.status_code = 503
        return {"error": "service unavailable"}

    if mode == "always_429":
        response.status_code = 429
        return {"error": "rate limited"}

    if mode == "always_500":
        response.status_code = 500
        return {"error": "internal error"}

    if mode == "flaky":
        # Deterministic alternation (fails every other call) rather than
        # random, so tests are repeatable.
        _flaky_counter["n"] += 1
        if _flaky_counter["n"] % 2 == 0:
            response.status_code = 500
            return {"error": "flaky failure"}

    if mode == "slow":
        await asyncio.sleep(2.0)
    elif mode == "random":
        await asyncio.sleep(random.uniform(0.2, 0.8))
        if random.random() < 0.1:
            response.status_code = 500
            return {"error": "random failure"}
    else:  # "normal"
        await asyncio.sleep(0.05)

    prompt_tokens = count_tokens(req.prompt)
    completion_text = (
        f"This is a mock completion responding to a prompt of "
        f"{prompt_tokens} tokens."
    )
    completion_tokens = count_tokens(completion_text)
    return {
        "text": completion_text,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
