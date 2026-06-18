"""Async LLM client backed by Azure AI Foundry (Microsoft Agent Framework).

Inference runs on a model deployed in a Foundry project (default: gpt-4.1) via
`FoundryChatClient` direct inference — the app owns the per-contact/group system
prompt and conversation loop, Foundry just runs the model.

Auth: DefaultAzureCredential — `az login` locally, the injected agent identity
when this same code runs inside a Foundry hosted-agent container. No secrets on disk.

Exposes the same `chat()` / `chat_json()` interface the old Ollama client did, so
`reply_engine` and `persona` are unchanged apart from their import.
"""
import json

from agent_framework import ChatOptions, Message
from agent_framework.foundry import FoundryChatClient
from azure.identity.aio import DefaultAzureCredential

from config import FOUNDRY_MODEL, FOUNDRY_PROJECT_ENDPOINT

# Single reused client — acquiring a credential / opening the transport is not free,
# so we build it lazily once and keep it for the process lifetime.
_client: FoundryChatClient | None = None


def _get_client() -> FoundryChatClient:
    global _client
    if _client is None:
        _client = FoundryChatClient(
            project_endpoint=FOUNDRY_PROJECT_ENDPOINT or None,
            model=FOUNDRY_MODEL,
            credential=DefaultAzureCredential(),
        )
    return _client


def _to_messages(messages: list[dict]) -> list[Message]:
    # NOTE: Message `contents` must be a list — a bare string is treated as a
    # sequence of characters (one TextContent per char).
    return [Message(role=m["role"], contents=[m["content"]]) for m in messages]


def _options(**options) -> ChatOptions:
    """Map our generic kwargs to ChatOptions. Ollama-only options (e.g. num_ctx)
    are intentionally dropped — Foundry/GPT-4.1 handles context sizing."""
    opts = ChatOptions()
    if options.get("temperature") is not None:
        opts["temperature"] = options["temperature"]
    if options.get("max_tokens") is not None:
        opts["max_tokens"] = options["max_tokens"]
    return opts


async def chat(messages: list[dict], **options) -> str:
    """Send a chat request and return the response text."""
    resp = await _get_client().get_response(
        _to_messages(messages),
        options=_options(**options),
    )
    return resp.text


async def chat_with_tools(messages: list[dict], tools: list, **options) -> str:
    """Like `chat`, but hands the model a list of tools and returns the final text.

    `FoundryChatClient.get_response` runs the full function-tool loop itself (its
    client stack includes the function-invocation layer): the model decides when to
    call a tool, the framework executes it locally and feeds the result back, and
    the loop repeats until the model writes its final answer."""
    opts = _options(**options)
    opts["tools"] = tools
    resp = await _get_client().get_response(_to_messages(messages), options=opts)
    return resp.text


async def chat_structured(messages: list[dict], schema, **options):
    """Send a chat request expecting structured output matching a Pydantic model.

    Returns the parsed model instance (`resp.value`). May raise on off-schema
    output — callers should handle that (e.g. the group gate fails closed to lurk)."""
    opts = _options(**options)
    opts["response_format"] = schema
    resp = await _get_client().get_response(_to_messages(messages), options=opts)
    return resp.value


async def chat_json(messages: list[dict], **options) -> dict:
    """Send a chat request expecting a JSON object response.

    Mirrors the old client: nudge with a JSON-only system message and parse,
    stripping markdown fences if the model wraps the output anyway.
    """
    messages_with_format = messages + [
        {"role": "system", "content": "Respond with valid JSON only. No markdown, no explanation."}
    ]
    resp = await _get_client().get_response(
        _to_messages(messages_with_format),
        options=_options(**options),
    )
    raw = resp.text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(cleaned)
