# Foundry deep dive: Tool calling & Sessions

A focused explainer on the two Foundry concepts this project leans on most — **tool calling**
and **sessions** — with the exact lessons we learned wiring them into whats-yapp. (For the
broader picture — hosted vs prompt agents, protocols, deploy — see `LEARNING-foundry.md`.)

---

# Part 1 — Tool calling

## The mental model: a loop, not a function call
You don't call tools. You give the model a **goal** + a set of **tools**, and the runtime runs a
loop:

```
model reads the request
  → decides "I need tool X"  → runtime executes X  → result fed back to model
  → decides "now tool Y"     → runtime executes Y  → result fed back
  → model writes the final answer
```

You author the *intent* and the *tool list*; the model orchestrates. That autonomy is what makes
it "agentic" — and also why you must constrain it (clear instructions, the right tools, and
guardrails) or it wanders.

## Two kinds of tools — this is the key distinction

| | **Hosted tools** | **Function tools** |
|---|---|---|
| What | Pre-built tools run **server-side on Foundry** | **Your own Python callables** |
| How you make one | Factory method → an object: `FoundryChatClient.get_web_search_tool()` | Decorate a function: `@tool def get_weather(city): ...` |
| Where it runs | Foundry's infra | **Locally, in your process** |
| Examples | web search, image generation, code interpreter, file search, MCP | anything you write (DB lookup, an API call, math) |
| Decorator? | **No** — it's already a tool object | **Yes** — `@tool` / `@ai_function` turns the function into a tool |

```python
from agent_framework import Agent, tool
from agent_framework.foundry import FoundryChatClient

@tool
def crowd_size(event: str) -> int:        # function tool — runs in YOUR process
    return 42

agent = Agent(
    client=FoundryChatClient(model="gpt-4.1", credential=...),
    instructions="...",
    tools=[
        FoundryChatClient.get_web_search_tool(),   # hosted tool — runs on Foundry
        crowd_size,                                # function tool — runs locally
    ],
)
```

That's the answer to "why aren't the tools decorated with `@tool`?" — `get_web_search_tool()`
returns a ready-made tool object; there's nothing to decorate. `@tool` is only for *your* functions.

## What we actually shipped (and the lessons)
whats-yapp's news feature first used the **web search** + **image generation** hosted tools.
What we learned:

1. **Web search worked well** (`get_web_search_tool()`, GA, Azure-OpenAI models only). A clean
   tool-loop demo: one goal → the model searched and wrote the post.
2. **You can't combine web search + image generation in one request** → HTTP 400. One tool per
   `agent.run()` (or split into two runs).
3. **The image-generation *tool* is flaky in preview** (400 / "Can't parse tool"). Calling the
   model's **Images API directly** was more reliable than the tool wrapper — but a fresh
   `gpt-image-1` GlobalStandard deployment intermittently 404s while it propagates, and the agent
   identity needs **Cognitive Services OpenAI User** (chat works under Foundry User, images need
   the extra OpenAI data action).
4. **So we removed tools from the feature entirely.** The final design: the **local app** fetches
   the **NOS RSS feed** (`main._fetch_nos_headlines`) and passes headlines to the agent; the agent
   only writes Mike's roast. Deterministic, no preview surface.

**Takeaway:** tools are powerful but preview-flaky. For production reliability, prefer pulling from
a known source (RSS/API) in your own code and letting the model do *only the language*. Reach for
hosted tools when the model genuinely needs open-ended discovery (web search) — not for things you
can fetch deterministically.

## The local ↔ hosted boundary (a tool-calling corollary)
The hosted agent can't reach your local services (e.g. WAHA) — it's behind Foundry's auth gateway.
So the agent *produces* content (text, and via tools: search results/images) and the **local app**
performs the *side effects* (sending WhatsApp). `main._post_news` is the whole pattern in one
function: call the agent for the roast, then `whatsapp.send_text` locally.

---

# Part 2 — Sessions

## Two different "memories" — don't conflate them
This trips everyone up on the **Invocations** protocol:

| Concept | What it is | Who manages it |
|---|---|---|
| **Session** (`agent_session_id`) | A persistent **sandbox**: `$HOME` + `/files`, plus a trace group | The platform (you just reference the id) |
| **Conversation memory** | The actual message history | **You** (Invocations stores *no* history) |

> Foundry docs, verbatim: *"Session continuity isn't the same as conversation continuity. For
> Invocations, the platform doesn't store history — your container tracks any per-session state."*

So pinning a session does **not** make the agent remember the chat. In whats-yapp we keep
conversation memory in **local SQLite** and pass the relevant history in every payload. The session
id only (a) groups a chat's calls into one sandbox and (b) makes traces readable per conversation.

## How pinning works
The Invocations endpoint reads the session from the **`agent_session_id` query parameter**:
- First call **without** it → the platform mints a new session (returns the id).
- Pass that id on later calls → they share the same sandbox.

whats-yapp pins **one session per WhatsApp chat**: `hosted_agents.get_or_create_session` creates a
session, caches its id in the `settings` table keyed by chat, and `invoke_reply` appends
`&agent_session_id=<id>`. Without this you'd get one throwaway session *per message* (we saw 11
scattered sessions before pinning).

## Isolation keys (the access-scoping dimension)
An **isolation key** scopes which sessions a caller can see/act on. Two modes, set on the agent
endpoint:
- **`Entra` (default):** key derived from the caller's token automatically. You must **not** send
  an `x-ms-user-isolation-key` header (it's rejected). whats-yapp's agent uses this.
- **`Header`:** the platform reads `x-ms-user-isolation-key`; send a stable per-owner string.

It's a *partitioning* value, **not** auth — the Entra token still authenticates/authorizes the call.

## Lifecycle & limits
- **Idle:** no request for **15 min** → compute deprovisions, `$HOME`/`/files` persisted.
- **Resumed:** referencing the same id → new compute, state restored (expect a cold start).
- **Deleted:** after **30 days** of inactivity.

## The gotchas we hit
1. **`create_session` requires a concrete `version_indicator`** (resolve the latest via
   `list_versions(order="desc")`; aliases like `@latest` aren't accepted there).
2. **Sessions are version-locked.** A session binds to the agent version it was created on. After
   you deploy a **new** version (e.g. a persona change), already-pinned chats keep hitting the
   **old** version until their session is recreated. Our fix: clear cached sessions after a
   redeploy — `DELETE FROM settings WHERE key LIKE 'session:%'` — so chats re-pin to latest.
3. **TLS/transport:** the async `azure-ai-projects` transport (aiohttp) failed TLS on our Python
   build, so session/discovery calls use the **sync** client in a thread; inference goes through
   the OpenAI/httpx path and is fine.

## When *would* you use server-side session state?
If you wanted the agent itself to remember a chat (instead of you passing history), you'd write
that state into the session's `$HOME` keyed by `agent_session_id`. We deliberately don't — local
SQLite is simpler, debuggable, and powers the dashboard's editable reply queue. Pin sessions for
**trace hygiene**, not as a substitute for your own state.

---

## TL;DR
- **Tools:** hosted tools = factory objects, run on Foundry, no decorator; function tools = your
  `@tool` callables, run locally. The model loops over them toward a goal. Prefer deterministic
  fetch-in-code over flaky preview tools for production paths.
- **Sessions:** `agent_session_id` = a persistent sandbox + trace group, *not* conversation memory
  (you own that). Pin one per chat via the query param; mind Entra isolation and the
  version-locked-session gotcha.
