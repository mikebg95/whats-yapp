# Learning notes: Azure AI Foundry, tool calling & LLM app design

Notes captured while building whats-yapp's Foundry integration. Concepts first, then how
each one shows up in this codebase.

---

## 1. Two ways to run a model on Foundry

| | **Direct inference** (`FoundryChatClient`) | **Hosted agent** (container) |
|---|---|---|
| What | Your process calls a deployed model | Your *code* runs as a Microsoft-managed container |
| State | You own everything | Platform gives sessions, identity, scaling |
| In this repo | `app/llm_client.py` (local fallback) | `agent/` → `whatsyapp-brain` |

Both run the **same brain source** (`app/reply_engine.py`). The hosted agent is just that code
packaged behind a protocol. `app/brain.py` picks hosted-vs-local at runtime.

## 2. Prompt agents vs Hosted agents
- **Prompt agent**: defined by instructions + tools *in the portal/SDK*. Instructions are fixed.
- **Hosted agent**: your container, your framework, your code. We use this because our system
  prompt is **dynamic per contact** (persona) — a fixed prompt-agent couldn't do that.

## 3. Protocols: Responses vs Invocations
- **Responses** (`/responses`): OpenAI-compatible, platform manages conversation history. Best
  for chatbots.
- **Invocations** (`/invocations`): arbitrary JSON in/out, *you* manage state. Best for webhook
  receivers / custom workflows. **We use Invocations** — our payload is
  `{op, profile, history, incoming, ...}` and the response is `{reply}` or `{summary, image_b64}`.

## 4. Sessions ≠ conversation memory  ← the big gotcha
- A **session** (`agent_session_id`) is a persistent *sandbox* (`$HOME`, `/files`) + a trace
  group. It survives idle (scale-to-zero) and restores on the next call.
- For **Invocations, the platform does NOT store history** — *your* code must. So pinning a
  session does **not** make the agent remember the chat.
- We pin one session **per chat** (`app/hosted_agents.get_or_create_session`, passed as the
  `?agent_session_id=` query param) purely for clean per-conversation traces. Conversation
  memory still comes from **local SQLite history** we send in every payload.
- **Isolation key**: a scoping value so a caller only sees its own sessions. Default `Entra`
  mode derives it from your token; `Header` mode reads `x-ms-user-isolation-key`.

## 5. Tool calling (the "agentic" part)
`Agent(client=FoundryChatClient(...), tools=[...])` gives the model a **tool loop**: you declare
tools + a goal; the model decides *when* to call them, the platform runs them server-side and
feeds results back, and the loop repeats until the model produces a final answer. You don't
sequence the calls.

Hosted tools are created by factory methods (e.g. `FoundryChatClient.get_web_search_tool()`,
`get_image_generation_tool()`) and passed to `tools=[...]` — they run server-side on Foundry.
Function tools are *your own* Python callables decorated with `@tool`/`@ai_function`; they run
locally in your process. You mix both in one `tools=[...]` list.

**What we shipped, and why we backed off tools for the news feature:** we first built the news
digest with the **web search** + **image generation** hosted tools. Lessons learned the hard way:
- You **can't combine web-search + image-generation in one request** (400) — one tool per run.
- The **image-generation tool is flaky in preview** (400 / "Can't parse tool"), and the direct
  Images API intermittently 404s on a fresh GlobalStandard `gpt-image-1` deployment.
- So the final design **dropped image gen** and made the news feature **deterministic**: the
  *local app* fetches the **NOS RSS feed** (`main._fetch_nos_headlines`) and passes the headlines
  to the agent, which just writes Mike's voice + roast and echoes the chosen article URL. No tools,
  no flaky preview surface. (Web search did work and is a fine tool-loop demo — it just wasn't the
  reliable choice here.)

**Takeaway:** hosted tools are powerful but preview-flaky; for production reliability, prefer
fetching from a known source (RSS/API) in code and letting the model do *only* the language.

## 6. The local ↔ hosted boundary
The hosted agent has **no route to your local WAHA** (it's behind Foundry's auth gateway). So:
- **Content generation** (search, summarize, image) → hosted agent.
- **Side effects** (sending the WhatsApp message) → local app (`whatsapp.send_image`).
The agent returns data; the local app acts. See `main.py:_post_news` — the whole architecture in
one function.

## 7. Auth: one credential, two homes
`DefaultAzureCredential` resolves to your `az login` **locally** and to the injected **agent
identity** inside the hosted container — so the *same* `llm_client.py` works in both places.
Invoking a hosted agent needs an Entra token for `https://ai.azure.com/.default` + the
`Foundry-Features: HostedAgents=V1Preview` header.

## 8. Observability
Hosted agents auto-wire OpenTelemetry. Connect an App Insights resource to the project and traces
(invocations, tool spans, token usage) appear in the portal's **Traces** tab — only for
invocations *after* connecting, and the container picks up the connection string on a cold start.

---

## Deploy gotchas (hard-won — see also the project memory)
- Deploy to the **hosted-agents-enabled project** (`MAF-res`), not an arbitrary project. Push to
  the platform-wired ACR (`crl6w2aerkpnxfo`).
- Build a **plain image**: `docker build --platform linux/amd64 --provenance=false --sbom=false`.
  buildx's default OCI index + attestation manifest → `ImageError` on pull.
- Grant the project + agent identities **Container Registry Repository Reader** on the ACR
  (AcrPull alone wasn't honored by the puller).
- `azure-ai-agentserver-*` pulls a newer Starlette that conflicts with the local FastAPI app —
  keep the container deps in a separate `agent/requirements.txt`.
- The async `azure-ai-projects` transport (aiohttp) hit a local TLS issue; discovery uses the
  **sync** client in a thread (`hosted_agents._list_agents_sync`), inference uses the OpenAI/httpx
  path and is fine.
