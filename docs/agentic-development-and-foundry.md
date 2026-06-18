# Agentic development & Foundry — explained through *our* implementation

This is the capstone explainer for whats-yapp: it takes the vocabulary from Anthropic's
[**Building effective agents**](https://www.anthropic.com/engineering/building-effective-agents)
(Erik Schluntz & Barry Zhang, Dec 2024) and maps every concept onto the code we actually run, then
shows how the **Microsoft Foundry** pieces realize those patterns. It complements — doesn't repeat —
the deep dives in [`LEARNING-foundry.md`](./LEARNING-foundry.md),
[`foundry-tools-and-sessions.md`](./foundry-tools-and-sessions.md),
[`foundry-tool-calling-options.md`](./foundry-tool-calling-options.md), and
[`foundry-implementation-and-hosting.md`](./foundry-implementation-and-hosting.md).

---

## The one big idea: a deterministic *workflow* with a small *agentic core*

Anthropic draws the key line:

> **Workflows** are systems where LLMs and tools are orchestrated through **predefined code paths**.
> **Agents** are systems where LLMs **dynamically direct their own processes and tool usage**.

…and the headline advice:

> Find the simplest solution possible, and only increase complexity when needed. Agentic systems
> trade latency and cost for better task performance.

**whats-yapp is deliberately a hybrid that follows this advice.** Almost everything is a
deterministic workflow written in plain Python — receiving webhooks, deduping, debouncing, the
human-like send timing, persistence. The LLM is only handed the wheel at **one** point: writing the
reply, where it can *agentically* call tools (react, poll, remember…). We keep the WhatsApp I/O,
timing, and control flow as code precisely because they don't need a model's judgement — and a model
in that loop would only add latency, cost, and failure modes.

```
                          ── DETERMINISTIC WORKFLOW (plain Python) ───────────────────────
 WhatsApp ─webhook▶  main.webhook ──▶ dedupe ──▶ route by JID ──▶ enrolled? ──▶ persist
   ▲                                  (gate)      (routing)        (gate)       (+wa_message_id)
   │                                                                               │
   │                                                                         debounce 8s
   │                                                                               │
   │                                                            ┌──────────────────▼─────────────────┐
   │                                                            │  is_group?  →  _group_gate()        │  ◀── ROUTING / GUARDRAIL
   │                                                            │  confidence < 0.8 → LURK (stop)     │      (a cheap reply-blind classifier)
   │                                                            └──────────────────┬─────────────────┘
   │                                                                               │ pass
   │                       ┌────────────── AGENTIC CORE (the model drives) ────────▼──────────────┐
   │                       │  reply_engine.generate_reply → llm_client.chat_with_tools(...)        │
   │                       │  model ⇄ tools loop:  react() · send_poll() · remember() · split_bill │  ──▶ tools call WAHA / SQLite
   │                       └───────────────────────────────────────┬──────────────────────────────┘
   │                                                                │ final text
   │                          ── DETERMINISTIC WORKFLOW ────────────▼──────────
   └──────── send ◀── scheduler (human-timing, per-line) ◀── reply_queue ◀── _clean()
```

Every label in that diagram is an Anthropic pattern. The rest of this doc walks them one by one.

---

## Building block: the augmented LLM

Anthropic's foundational unit is *"an LLM enhanced with augmentations such as retrieval, tools, and
memory."* whats-yapp's augmented LLM is assembled from:

| Augmentation | In our code |
|---|---|
| **Model call** | `app/llm_client.py` — `FoundryChatClient` direct inference (`chat`, `chat_with_tools`, `chat_structured`) |
| **Tools** | `app/tools.py` — `react`, `send_poll`, `number_exists`, `remember`, `recall`, `split_bill` (`@tool`) |
| **Memory** | the `memories` table (`models.add_memory`/`get_memories`) that `remember`/`recall` read & write |
| **Retrieval** | conversation history + persona profile from SQLite, assembled into chat turns by `reply_engine._build_turns` / `_build_messages` |

Anthropic recommends MCP for the tool ecosystem; Foundry's equivalent split is **function tools**
(our `@tool`, run locally) vs **hosted tools** (server-side: web search, code interpreter, MCP) —
see [`foundry-tool-calling-options.md`](./foundry-tool-calling-options.md).

---

## The workflow patterns, mapped to our code

### Routing — `main.webhook`, `brain.generate_reply`, the gate
> *Classify an input and direct it to a specialized follow-up.*

We route at three levels:
- **By channel shape** — `main.webhook` reads the JID (`@c.us` contact / `@g.us` group / `@lid`) and
  resolves the right chat key + sender.
- **By relationship** — `reply_engine._build_system_prompt` builds a *different system prompt* for
  1:1 vs group. Anthropic: routing lets you "build more specialized prompts" without one input type
  hurting another.
- **By brain** — `brain.generate_reply` routes to a Foundry **hosted agent** if one is selected,
  else **local inference** (with the hosted call falling back to local on error). Anthropic's
  "route easy/common to a cheaper path" generalizes to "route to the brain that fits."

### Gate (programmatic checks) — dedupe, enrollment, and the confidence gate
> *Add programmatic checks ("gate") on intermediate steps to ensure the process is on track.*

- `main.webhook` gates on `fromMe`, empty body, **message-id dedupe** (`_seen_msg_ids`), and
  **enrollment+active** before any model work — cheap code rejecting work the model shouldn't see.
- The **group confidence gate** (`reply_engine._group_gate`) is the marquee example, and it's also
  Anthropic's **guardrail / sectioning** pattern: *"one model instance processes the query while
  another screens it… this performs better than one call doing both."* Our judge is **reply-blind**
  (it scores before any reply is written, at `temperature=0`, with structured `GroupGate` output),
  so its 0–1 confidence is honest rather than a self-rationalization of text already drafted. Below
  `GROUP_REPLY_THRESHOLD` (0.8) the twin lurks. This is *why* it stopped replying to everything.

### Prompt chaining — the group reply is a two-step chain
> *Decompose a task into steps where each call processes the previous output, with a gate between.*

For a group message the path is: **classify** (`_group_gate`) → *gate at 0.8* → **generate**
(`chat_with_tools`). Splitting "should I talk?" from "what do I say?" makes each call an easier task
(Anthropic's stated goal for chaining) and lets us drop the old in-prompt `[[SKIP]]` instruction once
the gate has decided (`_build_system_prompt(gate_passed=True)`) so the writer doesn't second-guess.

### Parallelization (sectioning) — separating screening from responding
> *Sectioning: break a task into independent subtasks; guardrails are a classic case.*

The gate is a *section* run independently of generation. We use it for separation-of-concerns, not
speed. We deliberately **do not** do *voting* (running the gate N times and thresholding) — for a
texting twin the single judge is enough, and Anthropic's rule is to add that complexity only if it
"demonstrably improves outcomes." (If group spam ever slipped through, voting is the obvious next
lever.)

### Agents (the tool loop) — `reply_engine.generate_reply` → `chat_with_tools`
> *Agents are typically just LLMs using tools based on environmental feedback in a loop.*

This is our one genuinely agentic step. We hand the model the conversation + a toolset and let it
decide: `FoundryChatClient.get_response(options=ChatOptions(tools=[...]))` runs the full loop —
model picks a tool → the framework executes it **in our process** → the result (a string) is fed
back → repeat → the model writes the final reply. The model might `react("👍")` to the trigger
message, `send_poll(...)`, `remember(...)` a fact, or call nothing at all. The **stopping condition**
is simply the model emitting final text (no max-iteration cap needed at this scale); tools **fail
soft** (every body returns a readable error string instead of raising) so a tool hiccup can't derail
the reply. This matches Anthropic's autonomous-agent diagram, scoped to a single conversational turn.

### Where we *don't* go — and why
- **Orchestrator-workers** (a planner LLM spawning worker LLMs): overkill for one reply. Not used.
- **Evaluator-optimizer** (generate → critique → refine in a loop): we get the same "polish" from
  *deterministic* post-processing (`reply_engine._clean` strips emoji/periods and splits lines per
  the measured persona style) — no second model call. The persona analysis at enrollment
  (`app/persona.py`) is the one place we let the model judge, once, offline.
- **The news digest is the anti-agent on purpose**: `main._fetch_nos_headlines` pulls the NOS RSS
  feed *in code*, and the model only writes the roast. Anthropic (and our own
  [`LEARNING-foundry.md`](./LEARNING-foundry.md) §5): prefer the deterministic source over a
  preview-flaky tool; let the model do "only the language."

---

## Anthropic's three principles → our implementation

Anthropic closes with three principles for implementing agents. Here's how each shows up:

1. **Maintain simplicity.** One agentic step, everything else is code. We call the Foundry SDK
   directly (`FoundryChatClient`) rather than stacking a heavyweight framework — Anthropic: *"start
   by using LLM APIs directly; many patterns are a few lines of code."* (The Agent Framework gives
   us the tool loop and structured output without obscuring the prompts.)
2. **Prioritize transparency.** The gate **logs** `confidence`/`reason` per group message and writes
   them to `group_decisions`, surfaced on the dashboard's "confidence meter" card. The reply queue is
   server-rendered and **editable/cancellable** before send. You can always see what the agent
   decided and why, and intervene.
3. **Carefully craft the agent-computer interface (ACI).** This is where most of the tool work went
   — detailed below.

---

## ACI deep-dive: prompt-engineering *our* tools (Anthropic Appendix 2)

Anthropic: *"think about how much effort goes into human-computer interfaces, and invest just as
much in the agent-computer interface… we spent more time optimizing our tools than the overall
prompt."* Our `app/tools.py` applies those lessons directly:

- **Poka-yoke the arguments (make mistakes impossible).** Anthropic's example: they forced *absolute*
  filepaths so the model couldn't get relative paths wrong. Ours: `react`/`send_poll` are bound to
  the chat and the message-being-replied-to via a **closure** (`local_tools(contact_id, chat_id,
  target_message_id)`), so those ids are **not tool arguments** — the model literally cannot target
  the wrong message or pass a malformed id. It just calls `react("👍")`.
- **Keep the format natural & low-overhead.** Tools take plain typed args (`emoji: str`,
  `options: list[str]`, `total: float`) and return short human-readable strings ("Reacted 👍.",
  "Posted poll: … (3 options)."). No JSON-escaping, no diffs, no counting lines.
- **Write the docstring for a junior dev.** Each tool's docstring states *when* to use it and the
  guardrail ("use sparingly — only when a reaction adds more than words would"). The model sees these
  as the tool descriptions.
- **Clear boundaries between similar tools.** `remember` (write a fact) vs `recall` (read facts) vs
  `number_exists` (a WhatsApp lookup) are described so they don't blur.
- **Test and iterate** (Appendix 2's final step): see the end-to-end checks in
  [`foundry-implementation-and-hosting.md`](./foundry-implementation-and-hosting.md) §"run it".

A short, local-only nudge (`reply_engine._TOOLS_NOTE`) reminds the model the tools exist and that
*"most replies use NO tool"* — keeping the agentic capability from turning into noise.

---

## The Foundry layer — which primitive realizes which pattern

Foundry isn't a separate paradigm; it's *where the augmented LLM and the tool loop physically run*.
The mapping:

| Agentic concept | Foundry primitive | In whats-yapp |
|---|---|---|
| Augmented LLM (the model call) | **Direct inference** via `FoundryChatClient`, **or** a **hosted agent** container | `app/llm_client.py` (default) / `agent/server.py` (optional) |
| The tool loop | `get_response(options=ChatOptions(tools=…))` runs it automatically (the client stack includes the function-invocation layer) | `llm_client.chat_with_tools` |
| Function tools (run on *our* machine) | `@tool` callables | `app/tools.py` — can reach WAHA + SQLite |
| Hosted tools (run *server-side*) | `get_web_search_tool()`, code interpreter, file search, **MCP** (e.g. Todoist) | candidates, not yet wired — see the tool-calling doc |
| Structured output (the gate) | `ChatOptions.response_format` = a Pydantic model → `resp.value` | `GroupGate` + `chat_structured` |
| State / sandbox | **Sessions** (`$HOME`, `/files`, idle-to-zero, isolation keys) | `app/hosted_agents.py` (one session per chat, for traces) |
| Identity & auth | `DefaultAzureCredential` (your `az login` locally, the injected agent identity in-container) | one `llm_client` works in both homes |

**The decisive constraint** (the reason our agentic core runs *locally* by default): a Foundry hosted
agent **can't reach your WAHA** — it's a per-session, idle-to-zero sandbox behind Foundry's gateway
(full reasoning in [`foundry-implementation-and-hosting.md`](./foundry-implementation-and-hosting.md)
§2). So the WAHA-touching tools only register on the **local** inference path; the container gets
`portable_tools()` (compute-only), gated by `config.WHATSYAPP_RUNTIME`. The agentic loop lives where
it can actually *act*.

---

## When (not) to add more agency — our explicit choices

Anthropic: *"agentic systems trade latency and cost for better task performance; consider when that
tradeoff makes sense."* Our ledger:

- **Worth it:** the group gate costs one extra cheap (`temperature=0`, tiny) LLM call per group
  message — bought back many times over by *not* spamming the group. The reply tool loop costs
  occasional extra tool round-trips — bought back by the twin being able to actually *do* things.
- **Not worth it (kept as code):** send timing (`app/timing.py`), per-line splitting + typing
  (`app/scheduler.py`), dedupe, debounce, JID routing, news fetching. None need model judgement.
- **Deferred** (would add agency without clear payoff yet): voting in the gate; an
  evaluator-optimizer self-critique on replies; letting the model target arbitrary historical
  messages for reactions; a real `check_calendar` tool. Each is a known next lever, added only if it
  *demonstrably* improves outcomes.

> **Bottom line.** whats-yapp is "the right system for its needs," not the most sophisticated one: a
> transparent, debuggable workflow with exactly one agentic step, a guardrail in front of it, and a
> carefully poka-yoke'd tool interface — which is precisely the shape Anthropic argues for.

---

### Further reading
- Anthropic, *Building effective agents* — the source lens for this doc.
- [`foundry-implementation-and-hosting.md`](./foundry-implementation-and-hosting.md) — where each piece runs; why hosted agents ≠ WAHA host.
- [`foundry-tool-calling-options.md`](./foundry-tool-calling-options.md) — the full hosted/function tool catalog.
- [`foundry-tools-and-sessions.md`](./foundry-tools-and-sessions.md) · [`LEARNING-foundry.md`](./LEARNING-foundry.md) — tool-loop & session deep dives.
- [`whatsapp-functionality.md`](./whatsapp-functionality.md) — the WAHA I/O surface the tools drive.
