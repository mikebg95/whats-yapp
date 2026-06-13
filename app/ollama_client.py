"""Async client for local Ollama API."""
import httpx
import json
from typing import AsyncIterator

from config import OLLAMA_BASE_URL, OLLAMA_MODEL


async def chat(messages: list[dict], model: str = OLLAMA_MODEL, **options) -> str:
    """Send a chat request to Ollama and return the response text."""
    payload: dict = {"model": model, "messages": messages, "stream": False}
    if options:
        payload["options"] = options
    async with httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=120.0) as c:
        r = await c.post("/api/chat", json=payload)
        r.raise_for_status()
        return r.json()["message"]["content"]


async def chat_json(messages: list[dict], model: str = OLLAMA_MODEL, **options) -> dict:
    """Send a chat request expecting a JSON response. Retries once on parse error."""
    messages_with_format = messages + [
        {"role": "system", "content": "Respond with valid JSON only. No markdown, no explanation."}
    ]
    payload: dict = {
        "model": model,
        "messages": messages_with_format,
        "stream": False,
        "format": "json",
    }
    if options:
        payload["options"] = options
    async with httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=180.0) as c:
        r = await c.post("/api/chat", json=payload)
        r.raise_for_status()
        raw = r.json()["message"]["content"]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Strip markdown code fences if model wrapped output anyway
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(cleaned)


async def is_available() -> bool:
    try:
        async with httpx.AsyncClient(base_url=OLLAMA_BASE_URL, timeout=3.0) as c:
            r = await c.get("/api/tags")
            return r.status_code == 200
    except Exception:
        return False
