# The gate & tool-calling — what actually goes to the LLM

Answers three questions about the live build, grounded in the code:
1. How is the 80% bar set — an LLM judge, or plain logic?
2. What payload is sent to the LLM?
3. What do we do to make a tool callable, and how does the LLM decide *when* to call one?

## Korte antwoorden (NL)

- **De bar is allebei.** De *score* (0–1) komt van een **aparte LLM-judge** (`reply_engine._group_gate`,
  een eigen gestructureerde LLM-call, **reply-blind**, `temperature=0`). De *drempel* zelf
  (`GROUP_REPLY_THRESHOLD = 0.8`) is **gewone code** in `config.py`, vergeleken in `generate_reply`.
  Het is **geen** logica in een tool en **niet** dezelfde call die de reply schrijft.
- **Er gaan twee verschillende payloads naar de LLM:** (A) de gate-call (system + laatste ~10 turns +
  `response_format=GroupGate`), en (B) de reply-call (de grote persona-systemprompt + de gespreks-turns
  + een `tools`-lijst).
- **Voor een tool call:** schrijf een Python-functie, zet er `@tool` op (naam = functienaam, beschrijving
  = docstring, parameters = type-hints) en geef hem mee in `ChatOptions["tools"]`. **Het model beslist
  zelf** wanneer het een tool aanroept, op basis van die beschrijvingen + de korte tools-note in de prompt.
  Het framework voert de functie **lokaal** uit en geeft het resultaat terug aan het model (de loop).

---

## 1. The bar: an LLM judge for the *score*, code for the *threshold*

Two separate things, deliberately:

**(a) The score — an LLM judge.** `reply_engine._group_gate()` makes its **own** structured LLM call
(not the reply call) and returns a Pydantic object:

```python
class GroupGate(BaseModel):
    worth_replying: bool
    confidence: float      # 0.0–1.0
    reason: str = ""

# inside _group_gate(...):
result = await llm_client.chat_structured(
    [{"role": "system", "content": <judge instructions>},
     {"role": "user",   "content": <recent turns + the latest message>}],
    GroupGate,
    temperature=0.0,        # deterministic
)
```

It is **reply-blind** (it scores *before* any reply text exists, so the score isn't a
rationalisation of text the model already wrote) and **fails closed** — any exception/`None`/parse
error returns `GroupGate(worth_replying=False, confidence=0.0, reason="gate_error")`, i.e. lurk.

**(b) The threshold — plain logic.** The bar itself is a constant in `config.py`, compared in code:

```python
# config.py
GROUP_REPLY_THRESHOLD = float(os.getenv("GROUP_REPLY_THRESHOLD", "0.8"))

# reply_engine.generate_reply(...)
decision = await _group_gate(profile, recent_messages, incoming, group_name)
worth = decision.worth_replying and decision.confidence >= GROUP_REPLY_THRESHOLD
if not worth:
    return None     # lurk — no reply call, no tools
```

So: **judge = LLM, bar = code.** It is *not* logic inside a tool, and it only runs for groups
(`if is_group:`); 1:1 chats skip it and always reply. The decision is logged
(`group gate: confidence=… worth=… reason=…`) and written to `group_decisions` for the dashboard.

> Tune the bar with `GROUP_REPLY_THRESHOLD` in `.env` (e.g. `0.5` to chime in more, `0.95` for more
> lurking). No code change needed.

---

## 2. What payload goes to the LLM

There are **two distinct calls per group message**, with different payloads. Both go through
`llm_client`, which converts our `{"role","content"}` dicts into Agent Framework messages:

```python
# llm_client._to_messages
[Message(role=m["role"], contents=[m["content"]]) for m in messages]   # contents is a LIST
```

### A) The gate call (`chat_structured`, no tools)

```jsonc
messages = [
  { "role": "system", "content":
      "You decide whether Max should REPLY in the WhatsApp group '<name>' right now. He is USUALLY
       a lurker… Score `confidence` 0.0–1.0 = how worthwhile/funny/value-adding a reply would be…
       Be strict — when unsure, score low. Set `worth_replying` true only if you'd bet it adds…" },
  { "role": "user", "content":
      "Recent messages:\n<last ~10 turns as 'role: content'>\n\nMost recent (decide about replying to THIS):\n<incoming>" }
]
options = { "temperature": 0.0, "response_format": GroupGate }   // ← forces structured JSON
```
Returned as a parsed `GroupGate` via `resp.value`.

### B) The reply call (`chat_with_tools`, with tools)

Built by `reply_engine._build_messages` → a **native multi-turn array**:

```jsonc
messages = [
  { "role": "system", "content": "<the big persona prompt — _build_system_prompt>" },
  // real history mapped by _build_turns (last 14 msgs): incoming→user, outgoing→assistant,
  // consecutive same-sender messages merged into one turn
  { "role": "user",      "content": "Alice: waar spreken we af?" },
  { "role": "assistant", "content": "ja man leuk idee\nik laat je weten" },
  …,
  { "role": "user",      "content": "<the incoming message being replied to>" }   // final turn
]
options = { "temperature": 0.6, "tools": [react, send_poll, number_exists, remember, recall, split_bill] }
```

The **system prompt** (`_build_system_prompt`) contains the style fingerprint, slang glossary,
length/format/language rules, the Mike-roast, the 1:1-vs-group intro, and — on the local runtime —
`_TOOLS_NOTE` (a short "you can act via tools, but most replies use NO tool" nudge). When the gate
already approved (`gate_passed=True`) the in-prompt `[[SKIP]]` block is dropped.

The `tools` list isn't prose — the framework serialises each `@tool` into the model request as an
OpenAI-style function schema (see §3). The reply is `resp.text`, then post-processed by `_clean`.

---

## 3. Tool calling — what we do, and how the model decides

### What *we* do: define the tool (3 things, all from one function)

```python
from agent_framework import tool

@tool
async def react(emoji: str) -> str:
    """React to the message you're replying to with a single emoji (e.g. "👍", "😂").
    Use sparingly — only when a reaction adds more than words would."""
    from app import whatsapp
    await whatsapp.send_reaction(target_message_id, emoji)   # target_message_id captured by closure
    return f"Reacted {emoji}."
```

`@tool` turns that into a `FunctionTool` and derives the three things the model sees:

| From the function | Becomes | Example |
|---|---|---|
| function **name** | tool name | `react` |
| **docstring** | tool description (this is the *prompt* for the tool) | "React… use sparingly…" |
| **type-annotated args** | JSON-schema parameters | `{ "emoji": { "type": "string" } }` (required) |

So the model receives, in the request's tool list, roughly:

```jsonc
{ "type": "function", "name": "react",
  "description": "React to the message you're replying to with a single emoji… Use sparingly…",
  "parameters": { "type": "object", "properties": { "emoji": { "type": "string" } }, "required": ["emoji"] } }
```

**Key trick:** `target_message_id` / `chat_id` / `contact_id` are **not** parameters — they're bound
via the closure `tools.local_tools(contact_id, chat_id, target_message_id)`. The model can't pass a
wrong id; it just calls `react("👍")`. (This is the "poka-yoke" ACI lesson — see
[`agentic-development-and-foundry.md`](./agentic-development-and-foundry.md) §ACI.) We register the
full set on the **local** path and `portable_tools()` (compute-only) on the hosted path.

### How the model decides *when* to call

It's the **model's own decision** — that's the agentic part. Given the conversation + the tool
schemas, the model decides whether to emit a `tool_call` (a function name + JSON arguments) instead
of (or before) a normal text answer. What steers that decision:

- the **tool descriptions** (docstrings) — "post a poll when the group is deciding something" makes
  the model reach for `send_poll` on "wie komt darten?";
- the **conversation** — a question vs a celebratory message vs a bill;
- the **`_TOOLS_NOTE`** in the system prompt — explicitly tempers it: *"use ONLY when it genuinely
  helps… most replies use NO tool."*

We do **not** sequence or trigger calls in code. We only (1) define good tools and (2) describe them
well; the model chooses.

### The loop: who executes, and when it stops

`FoundryChatClient.get_response(options=ChatOptions(tools=…))` runs the **function-invocation loop**
for us (its client stack includes that layer — no `Agent` wrapper needed):

```
model reads system + turns + tool schemas
  → decides "call react(emoji='👍')"      → framework runs OUR react() locally  → WAHA reaction fires
                                           → tool returns "Reacted 👍."          → fed back to the model
  → decides "now write the reply"          → emits final text
get_response returns resp.text  → _clean() → reply_queue → scheduler sends
```

- **Side-effect tools (react/send_poll) act during the loop** — the WhatsApp reaction/poll appears
  immediately, mid-generation. The text reply still goes through the human-timing queue.
- **Tools return a string** the model can read; they **fail soft** (try/except → readable error), so a
  tool hiccup never aborts the reply.
- **Stopping condition:** the loop ends when the model returns text with no further tool calls (no
  max-iteration cap at this scale).

---

## Where it lives (quick map)

| Concern | File · symbol |
|---|---|
| The bar (threshold) | `config.py` · `GROUP_REPLY_THRESHOLD` |
| The judge (score) | `app/reply_engine.py` · `GroupGate`, `_group_gate` |
| Threshold check + lurk | `app/reply_engine.py` · `generate_reply` (`worth = … >= GROUP_REPLY_THRESHOLD`) |
| Gate payload / structured output | `app/llm_client.py` · `chat_structured` (`response_format`) |
| Reply payload (system + turns) | `app/reply_engine.py` · `_build_messages`, `_build_system_prompt`, `_build_turns` |
| Reply call with tools | `app/llm_client.py` · `chat_with_tools` (`ChatOptions["tools"]`) |
| Tool definitions / closure binding | `app/tools.py` · `local_tools`, `portable_tools`, `@tool` fns |
| The actual WAHA side-effects | `app/whatsapp.py` · `send_reaction`, `send_poll`, `check_number_exists` |

See also [`agentic-development-and-foundry.md`](./agentic-development-and-foundry.md) (the patterns
lens) and [`foundry-tool-calling-options.md`](./foundry-tool-calling-options.md) (the full tool catalog).
