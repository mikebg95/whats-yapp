# Implementing in Foundry + where to host WAHA

A practical tutorial for whats-yapp: what you can build with Microsoft Foundry, **where each
piece runs**, and how the agent does **tool calling that hits WAHA**. Complements the
concept notes in [`LEARNING-foundry.md`](./LEARNING-foundry.md),
[`foundry-tools-and-sessions.md`](./foundry-tools-and-sessions.md) and
[`foundry-tool-calling-options.md`](./foundry-tool-calling-options.md) — read those for the deep
dives; this one is the "how do I actually deploy and wire it" map.

---

## 1. Two ways to run the model

| | **Direct inference** (`FoundryChatClient`) | **Hosted agent** (container) |
|---|---|---|
| What | *Your process* calls a deployed model | *Your code* runs as a Microsoft-managed container |
| Where the tool loop runs | **In your process** → tools can touch your machine (WAHA, SQLite) | In Foundry's sandbox → tools can't reach your machine |
| In this repo | `app/llm_client.py` (the default brain) | `agent/server.py` → the `whatsyapp-brain` agent |
| Picked at runtime by | — | `app/brain.py` (hosted if one is selected, else local) |

**For this project the brain runs as direct inference by default**, because that's what lets the
agent call WAHA via tools (§4). The hosted agent is optional and is for *reply generation only*.

## 2. Why a Foundry hosted agent can't host WAHA

This is the question that motivated the doc. **Hosted agents are not general-purpose always-on
servers** — they're per-session invocation sandboxes. Verified against Microsoft Learn
([What are hosted agents?](https://learn.microsoft.com/azure/foundry/agents/concepts/hosted-agents)):

- **Scale per session, idle to zero.** Each session is a VM-isolated sandbox with a **15-minute
  idle timeout** that *deprovisions compute* (session lifetime max 30 days). There's no
  always-on replica.
- **`$HOME` + `/files` is per-session scratch state**, persisted across idle and restored on
  resume — *with cold starts*. It's for the agent's own working files (e.g. code-interpreter
  output), **not a volume for a long-lived daemon**. (~20 GiB at 1 vCPU, ~20% reserved.)
- **It's an invocation endpoint** (Responses / Invocations protocols): the platform routes a
  request → your container → a response. It's not a place to point a WhatsApp webhook or scan a QR.

**WAHA needs the opposite:** it's always-on (it holds a live WhatsApp socket via the GOWS engine),
it receives inbound webhooks, and its session DB (`/app/.sessions`) must survive 24/7. A 15-minute
idle deprovision would drop the WhatsApp login. So:

> **Hosted agents host the *brain*, never WAHA.**

## 3. Hosting topology

```
WhatsApp  ⇄  WAHA (ALWAYS-ON container: Azure Container Apps, min-replicas=1,
                   Azure Files volume for /app/.sessions, HTTP ingress)
                │  ▲
        webhook │  │ REST (sendText, reaction, sendPoll, …)
                ▼  │
        whats-yapp app (ALWAYS-ON: webhook + scheduler + dashboard + SQLite)
                │
                └─ BRAIN ──┬─ default: LOCAL FoundryChatClient + @tool functions ──► call WAHA directly
                           └─ optional: Foundry hosted agent (whatsyapp-brain) — reply text only
                                         (compute-only tools; can't reach your WAHA)
                                ▲
                                │ gpt-4.1 model deployment (Foundry)
```

**Where to run WAHA** (note: "Container Apps" and "App Service" are *different* Azure services —
pick one):

| Option | Why | Watch out for |
|---|---|---|
| **Azure Container Apps** (recommended) | General-purpose container host; `min-replicas=1` = always-on; HTTP ingress with TLS + WebSocket; clean internal networking to co-host the app | Local FS is **ephemeral** — mount **Azure Files** for `/app/.sessions` or you lose the WhatsApp login on every restart |
| **Azure App Service (Web Apps for Containers)** | Fully managed, "Always On" toggle, persistent `/home`, deploy slots | Optimized for single web apps; multi-container is clunkier |
| Container Instances / small VM | Simplest mental model | You manage restarts, TLS, storage yourself |

The **whats-yapp app** also has to be always-on (it receives WAHA's webhook and runs the reply
scheduler). Put it on the **same Container Apps environment** as WAHA so it can reach WAHA over
internal ingress and you expose only the dashboard/webhook externally.

## 4. Function tools that call WAHA (the learning goal)

A function tool is just a Python callable decorated with `@tool`. On the **local** path,
`FoundryChatClient.get_response(options=ChatOptions(tools=[...]))` runs the whole loop for you —
the model decides when to call a tool, the framework executes it **in your process** and feeds the
result back, and the loop repeats until the model writes its reply. Because it runs in your
process, the tool can call WAHA directly.

In this repo that's [`app/tools.py`](../app/tools.py):

```python
from agent_framework import tool   # NOTE: it's `tool`, not `ai_function`

def local_tools(contact_id, chat_id, target_message_id):
    @tool
    async def react(emoji: str) -> str:
        "React to the message you're replying to with a single emoji."
        from app import whatsapp                      # lazy import (see boundary below)
        await whatsapp.send_reaction(target_message_id, emoji)
        return f"Reacted {emoji}."
    # … send_poll, number_exists, remember, recall, split_bill …
    return [react, send_poll, number_exists, remember, recall, split_bill]
```

Key design points (all in the code):

- **Closure factory, not arguments.** `local_tools(contact_id, chat_id, target_message_id)` binds
  the chat context in a closure, so the model calls `react("👍")` without having to know (and
  guess) message ids. The trigger id is captured on inbound (`messages.wa_message_id`) and threaded
  through `main._split_trailing_incoming` → `brain` → `reply_engine`.
- **The local↔hosted boundary is enforced in code.** `reply_engine.generate_reply` picks
  `tools.local_tools(...)` when `config.WHATSYAPP_RUNTIME == "local"`, else `tools.portable_tools()`
  (compute-only, e.g. `split_bill`). The agent container sets `WHATSYAPP_RUNTIME=hosted` in its
  Dockerfile, so a hosted brain never tries to reach a WAHA it can't see. `whatsapp` is imported
  **lazily inside** the WAHA tool bodies so its `httpx` dependency never enters the hosted image's
  import graph.
- **Tools never crash the reply.** Every tool body is wrapped in try/except and returns a string
  the model can read — a failing tool degrades to a note, it doesn't abort generation.
- **Structured output** (same client surface) powers the group gate: `chat_structured(msgs, GroupGate)`
  sets `ChatOptions["response_format"]` to a Pydantic model and reads the parsed `resp.value`. See
  `reply_engine._group_gate`.

WAHA endpoints the tools call (added to `app/whatsapp.py`): `PUT /api/reaction`,
`POST /api/sendPoll`, `GET /api/contacts/check-exists`.

## 5. Hosted tools you could add next

Hosted tools run **server-side on Foundry** (zero infra) and are created by factory methods, then
passed into `tools=[...]` alongside your `@tool` functions. The catalog and trade-offs are in
[`foundry-tool-calling-options.md`](./foundry-tool-calling-options.md); the short list:

- **Web search** (`get_web_search_tool()`) — "did X win last night?" lookups.
- **Code interpreter** — sandboxed Python (tally a poll, crunch a tikkie split server-side).
- **File search / Azure AI Search** — answer from an uploaded PDF or your indexed history.
- **Hosted MCP** (`get_mcp_tool()`) — call a remote MCP server, e.g. your **Todoist** ("add milk
  to my list"). This is the natural home for SaaS side-effects on the *hosted* path.

> **Lesson we already learned (see `LEARNING-foundry.md` §5):** hosted tools are powerful but
> preview-flaky. For anything you can fetch deterministically (the NOS news feed), do it in code and
> let the model write only the language. Reach for a tool when the model needs *open-ended* action.

## 6. Deploy

- **Models**: a `gpt-4.1` deployment in the Foundry project (`FOUNDRY_PROJECT_ENDPOINT`,
  `FOUNDRY_MODEL`). Both the local brain and the hosted agent call it. gpt-4.1 supports function
  calling (GA).
- **The hosted brain** (`whatsyapp-brain`): `agent/Dockerfile` + `agent/agent.manifest.yaml`, built
  for `linux/amd64`, pushed to the platform-wired ACR, deployed via the VS Code **Microsoft
  Foundry: Deploy Hosted Agent** command or `azd` (see `agent/README.md` and the deploy gotchas in
  `LEARNING-foundry.md`). After a redeploy, clear cached sessions
  (`DELETE FROM settings WHERE key LIKE 'session:%'`) so chats re-pin to the new version.
- **WAHA + the app**: containerize and deploy to **Azure Container Apps** (or App Service) per §3.
  `azure.yaml` already wires `azd` for the Foundry agents in this repo; add the WAHA + app services
  there, or deploy them as a separate Container Apps environment.
- **Local dev** stays `./start.sh` (WAHA in Docker + the FastAPI app); the local brain reaches WAHA
  at `localhost:3000` with no hosting needed — the fastest way to see the agent call WAHA.
