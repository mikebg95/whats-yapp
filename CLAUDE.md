# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A WhatsApp "digital twin" agent. It learns the owner's writing style from real chat history,
then auto-replies to enrolled contacts **and group chats** on their behalf, mimicking their voice
and human-like reply timing. The owner/persona is **Max** (platform engineer, Amstelveen, road
cycling; bio + values in `config.USER_BIO`). The writing voice was originally cloned from "Mike",
who is now a **running roast target** (`reply_engine._MIKE_ROAST`) — always on the grind, unsure
of himself, panics. The news digest always works in a Mike roast.

## Running it

```bash
./start.sh                      # starts WAHA (Docker) + the FastAPI backend with --reload
```

`start.sh` runs `docker compose up -d` (WAHA on :3000) then
`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`. It activates `.venv` if present.

- Dashboard / management UI: http://localhost:8000/
- WhatsApp login (QR scan): http://localhost:8000/setup
- WAHA API: http://localhost:3000

Install deps: `pip install -r requirements.txt`. There is **no test suite, linter, or build step**.

### Required services & env
- **WAHA** (WhatsApp HTTP API, `devlikeapro/waha:gows-arm`, GOWS engine) — runs in Docker, posts
  inbound messages to `http://host.docker.internal:8000/webhook`. Configured in `docker-compose.yml`.
- **Azure AI Foundry** — model inference runs on a Foundry-hosted deployment (default `gpt-4.1`)
  via the Microsoft Agent Framework `FoundryChatClient` (direct inference), wired in
  `app/llm_client.py`. Used for persona analysis and reply generation. Auth is `az login`
  locally (`AzureCliCredential`); set `FOUNDRY_PROJECT_ENDPOINT` to your project endpoint.
- Config lives in `config.py`, all overridable via env / `.env` (read by both compose and the app):
  `WAHA_BASE_URL`, `WAHA_SESSION`, `WAHA_API_KEY`, `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MODEL`, `DB_PATH`,
  `SLEEP_START_HOUR`/`SLEEP_END_HOUR` (agent won't send during these hours), and `USER_BIO`
  (facts about the owner injected into every system prompt).

## Architecture

Three external dependencies (WhatsApp via WAHA, the LLM via Azure AI Foundry, SQLite for state) wired
together by a FastAPI app plus a background scheduler. Everything is `async`.

**Inbound flow (`app/main.py` `webhook`)**: WAHA POSTs message events → resolve the sender to a
chat key → ignore if the contact/group isn't enrolled+active → persist the incoming message →
**debounce**. The debounce (`_pending_handlers`, `DEBOUNCE_SECONDS`) cancels any in-flight reply
task for that chat when a new message arrives, so a rapid burst of messages produces **one**
batched reply instead of one-per-message. After the quiet window, `reply_engine.generate_reply`
builds a reply and `enqueue_reply` schedules it.

**Outbound flow (`app/scheduler.py` `run_scheduler`)**: a forever loop polls `reply_queue` every
few seconds, and for each due, still-active reply sends each **line as a separate WhatsApp message**
(real-texting style) with a per-line typing indicator, then persists the outgoing message.

**Persona (`app/persona.py`)**: one-time analysis at enrollment. Deterministic code measures
countable style facts (periods, emoji, length, capitalization) from the owner's *outgoing*
messages; the LLM only picks representative example messages and judges tone/relationship. Result
is a `ContactProfile` (per contact) stored in `contact_profiles`.

**Reply generation (`app/reply_engine.py`)**: builds a native multi-turn chat array — a heavily
engineered system prompt (persona style fingerprint, slang glossary, length/format/language rules,
a "never commit to concrete plans" rule) followed by real conversation history mapped to
user/assistant turns (incoming→user, outgoing→assistant). `_clean()` post-processes model output:
splits into one-message-per-line, strips emoji/periods per the measured style, and drops leaked
model commentary.

**Timing (`app/timing.py`)**: `calculate_send_time` adds human-like, relationship-scaled, jittered
delays and defers replies that land in sleeping hours. `conversation_momentum`/`should_initiate`
gauge whether a conversation is alive and whether to proactively reach out.

### Individual contacts vs. group chats
A managed chat is a row in `contacts`, distinguished by the `is_group` flag.
- `phone_number` stores a bare phone number for individuals and the **bare group id** for groups
  (it's the UNIQUE key either way). `display_name` holds the group's name for groups.
- `whatsapp.contact_chat_id(phone_number, is_group)` is the single helper that builds the correct
  WAHA JID (`@c.us` vs `@g.us`). Use it anywhere you send/fetch — do **not** call
  `phone_to_chat_id` directly for managed chats.
- For group inbound messages, `from` is the group JID and the real sender is in
  `payload.participant` / `_data.Info`; incoming group text is stored **prefixed with the sender's
  name** (`"Alice: ..."`) so replies stay coherent. Outgoing text is never prefixed, and persona
  measurement only looks at outgoing, so the prefix doesn't pollute style analysis.
- `reply_engine` switches to a group-aware system prompt when `is_group` is passed through.

## Data model (`app/models.py`)

SQLite (`aiosqlite`, WAL mode), schema created idempotently in `init_db()`. Tables: `contacts`,
`contact_profiles`, `messages`, `reply_queue`. Because the schema uses `CREATE TABLE IF NOT EXISTS`,
**new columns won't appear on existing DBs** — add a guarded `ALTER TABLE` migration in `init_db()`
(see the `is_group` migration for the pattern). Every helper takes an explicit `db` connection;
open one with the `get_db()` async context manager.

## Conventions & gotchas

- **`timing.TEST_MODE = True`** (`app/timing.py`) short-circuits all delay logic and sends replies
  immediately. Set it to `False` to restore realistic human timing. With it on, the edit/cancel
  window for queued replies is only a few seconds.
- The persona/prompt engine is **specifically tuned to the owner's voice** (Max — Dutch, casual,
  specific slang in `reply_engine._SLANG_GLOSSARY`). The 1:1 prompt addresses the counterpart
  generically ("your friend"); Mike is the named roast target, not the owner. Treat these as
  Max's profile, not generic infrastructure.
- Phone numbers are normalized by stripping `+`/whitespace (`models._normalize_phone`) so lookups
  match regardless of format.
- Enrollment (`main.py` `_enroll_background`) and re-analysis run as fire-and-forget
  `asyncio.create_task` background jobs; the HTTP request returns immediately.
- The dashboard is server-rendered Jinja2 (`app/templates/`) with inline `<script>`; there is no
  frontend build. Management actions are plain HTML forms POSTing to `/api/...` routes that redirect
  back to `/`.
