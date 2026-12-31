"""Talks to the model API (vLLM's OpenAI-compatible endpoint on Modal) and streams the answer."""
import asyncio
import json
import time

import httpx

from . import config

SYSTEM = {
    "lawyer": ("You are a legal research assistant for Indian lawyers, fine-tuned on Indian High Court "
               "judgments. Answer precisely, cite the provisions and judgments you rely on, and say clearly "
               "when you are not sure. When the user pastes a judgment, answer only from that text."),
    "individual": ("You are a legal information assistant for people in India, fine-tuned on Indian court "
                   "judgments. Explain in simple language, say clearly when you are not sure, and suggest "
                   "consulting a lawyer for decisions. When the user pastes a judgment, answer only from that "
                   "text. You give general information, not legal advice."),
}


def build_messages(user_type, client_name, history, question, context_chars=config.CONTEXT_CHARS):
    """System prompt + the most recent history that fits + the new question."""
    system = SYSTEM.get(user_type, SYSTEM["individual"]) + f"\nThis conversation is about the matter of: {client_name}."
    budget = context_chars - len(question) - len(system)
    kept = []
    for m in reversed(history):
        if len(m["content"]) > budget:
            break
        kept.append(m)
        budget -= len(m["content"])
    return [{"role": "system", "content": system}, *reversed(kept), {"role": "user", "content": question}]


def estimate_tokens(text):
    return max(1, len(text) // 4)


RETRY_SECONDS = 3


async def _ready(client, max_wait):
    """Poll the model API's /health until it answers 200 or max_wait seconds pass. Returns True if ready.

    A cold start (GPU container starting, model loading) takes about 3 minutes, but Modal ends every web
    request after 150 seconds (Cloudflare after 100), the website's own requests too. So no single request waits out a cold start:
    the browser calls /api/model/wake (which waits here at most WAKE_SECONDS) until the model is ready.
    """
    deadline = time.monotonic() + max_wait
    while True:
        left = deadline - time.monotonic()
        try:
            r = await client.get(f"{config.LLM_BASE_URL}/health",
                                 timeout=httpx.Timeout(max(5, min(60, left)), connect=30))
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        if time.monotonic() + RETRY_SECONDS > deadline:
            return False
        await asyncio.sleep(RETRY_SECONDS)


WAKE_SECONDS = 60   # under Cloudflare's 100 s limit when the site runs behind a custom domain


async def model_ready(max_wait=WAKE_SECONDS, transport=None):
    """Wake the model API if it is asleep and wait up to max_wait seconds for it. True once it can answer."""
    if config.LLM_BASE_URL == "mock":
        return True
    async with httpx.AsyncClient(transport=transport) as client:
        return await _ready(client, max_wait)


async def stream_answer(messages, max_tokens, transport=None):
    """Yields ("delta", text) pieces, then ("usage", total_tokens)."""
    if config.LLM_BASE_URL == "mock":
        answer = ("(Test mode: no model is connected. Set LLM_BASE_URL to your Modal model API.)\n\n"
                  f"You asked: {messages[-1]['content'][:200]}")
        for word in answer.split(" "):
            yield "delta", word + " "
        yield "usage", sum(estimate_tokens(m["content"]) for m in messages) + estimate_tokens(answer)
        return
    body = {"model": config.LLM_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3,
            "top_p": 0.9, "stream": True, "stream_options": {"include_usage": True}}
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"}
    usage, text = None, []
    # a cold start (GPU container starting, model loading) can take 1-3 minutes
    timeout = httpx.Timeout(connect=30, read=300, write=60, pool=30)
    async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
        if not await _ready(client, WAKE_SECONDS):
            raise RuntimeError("model API did not become ready")
        async with client.stream("POST", f"{config.LLM_BASE_URL}/v1/chat/completions",
                                 json=body, headers=headers) as r:
            if r.status_code != 200:
                detail = (await r.aread())[:300].decode(errors="replace")
                raise RuntimeError(f"model API error {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"].get("total_tokens")
                for ch in chunk.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        text.append(piece)
                        yield "delta", piece
    if usage is None:   # API gave no usage: estimate it
        usage = sum(estimate_tokens(m["content"]) for m in messages) + estimate_tokens("".join(text))
    yield "usage", usage
