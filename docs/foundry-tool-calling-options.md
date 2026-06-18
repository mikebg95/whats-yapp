# What tool calling can we do? (Foundry tool catalog)

A map of the tool types available through the Microsoft Agent Framework `FoundryChatClient`,
their status, and concrete ways each could extend whats-yapp. (How the tool *loop* works and the
hosted-vs-function distinction are in `foundry-tools-and-sessions.md`.)

## The two families

1. **Function tools** — *your own Python code*, decorated with `@tool` / `@ai_function`, run
   **locally in your process**. The model calls them; the framework executes your function and
   feeds the result back. This is the most powerful lever for whats-yapp because it can touch our
   own data and the local WAHA.
2. **Hosted tools** — pre-built, run **server-side on Foundry**, created via
   `FoundryChatClient.get_*_tool()` factory methods. Zero infra, but bounded by what Foundry offers
   and subject to preview flakiness.

## Hosted tool catalog (from the FoundryChatClient surface)

| Tool | Factory | Status | What it could do for whats-yapp |
|---|---|---|---|
| **Web Search** | `get_web_search_tool()` | GA (Azure-OpenAI models only) | Open-ended "what's happening" lookups. We used it for news, then switched to NOS RSS for reliability. Good for "did X win last night?" style replies. |
| **Image Generation** | `get_image_generation_tool()` | GA (preview-flaky for us) | Generate a meme/picture for a group. We removed it — too flaky on a fresh `gpt-image-1`. |
| **Code Interpreter** | `get_code_interpreter_tool()` | GA | Run sandboxed Python — e.g. compute a tikkie split, tally a poll, crunch numbers someone drops in the group. |
| **File Search** | `get_file_search_tool()` | GA | Search uploaded files via Foundry vector stores — e.g. answer from a PDF/agenda someone shared. |
| **Hosted MCP** | `get_mcp_tool()` | GA | Call any remote MCP server — e.g. Todoist (you already use one), Notion, GitHub. "add milk to my list" → MCP. |
| **Bing Grounding** | `get_bing_grounding_tool()` | Experimental | Bring-your-own Bing resource with `freshness`/`market` controls — finer-grained than the GA web search. |
| **Azure AI Search** | `get_azure_ai_search_tool()` | Experimental | RAG over your own indexed corpus (e.g. all your chat history, docs). |
| **SharePoint / Fabric** | `get_sharepoint_tool()` / `get_fabric_tool()` | Preview | Ground answers in SharePoint docs or a Fabric data agent — work-context lookups. |
| **Memory Search** | `get_memory_search_tool()` | Preview | Foundry-managed memory store scoped per user — server-side long-term memory (alternative to our SQLite). |
| **Computer Use / Browser Automation** | `get_computer_use_tool()` / `get_browser_automation_tool()` | Preview | Drive a browser/desktop — e.g. book something, fill a form. Heavy; rarely needed for a texting twin. |
| **Agent-to-Agent (A2A)** | `get_a2a_tool()` | Preview | Call another agent as a tool — e.g. a dedicated "planner" agent that owns Max's calendar. |

## Function tools — the high-value ones for *this* app

These are the ones that would actually make the twin smarter, because they touch our own state.
Each is a plain Python function decorated with `@tool`. **Wired today in `app/tools.py`** (local
path only — see [`foundry-implementation-and-hosting.md`](./foundry-implementation-and-hosting.md) §4):
`react`, `send_poll`, `number_exists`, `remember`, `recall`, `split_bill`.

- ✅ **`remember(fact)` / `recall(topic)`** — write/read durable facts about a contact to SQLite
  (the `memories` table); a lightweight memory the twin controls.
- ✅ **`split_bill(total, people)`** — pure-compute utility the model invokes mid-conversation
  (also in `portable_tools()`, so it works in the hosted container too).
- ✅ **WhatsApp action tools** — `react(emoji)`, `send_poll(question, options)`, `number_exists(phone)`.
  These are **side effects** that must run **locally** (the hosted agent can't reach WAHA), so they're
  registered only on the local inference path and gated off by `WHATSYAPP_RUNTIME` in the container.
  `react`/`send_poll` target the message being replied to / the current chat via a closure, so the
  model doesn't supply ids.
- **`check_calendar(date)` / `when_free(this_week)`** *(not yet)* — would check Max's real
  availability before the "never commit to plans" rule deflects; needs a calendar source (MS Graph /
  Google).
- **`get_chat_context(contact)`** *(not yet)* — pull deeper history / persona / momentum from SQLite
  on demand instead of stuffing it all into the prompt.

## How to choose
- Need open-ended world knowledge → **web search** (or NOS-style deterministic fetch if the source
  is known — prefer that for reliability).
- Need to touch *our* data or WAHA → **function tool** (local), or have the agent return an intent
  the local app acts on.
- Need an external SaaS → **MCP** (Todoist/Notion/GitHub) or **A2A**.
- Need server-side long-term memory → **Memory Search** (or keep it local in SQLite — simpler).

**Rule of thumb (learned the hard way):** use a tool only when the model genuinely needs
*open-ended* action. Anything you can fetch deterministically, do in code and let the model write
the language. See `foundry-tools-and-sessions.md` for why.
