# WhatsApp functionality (WAHA) — what we can do

How whats-yapp talks to WhatsApp, what's wired today, and what WAHA additionally exposes.

## The setup
WhatsApp has no official API for personal accounts, so we use **WAHA** (`devlikeapro/waha`,
**GOWS** engine) — a self-hosted HTTP gateway running in Docker on `:3000`. It holds the
logged-in WhatsApp session (QR-scanned once) and turns WhatsApp into REST + webhooks. Our client
is `app/whatsapp.py`; auth is the `X-Api-Key` header (`WAHA_API_KEY`).

```
WhatsApp  ⇄  WAHA (:3000)  ──webhook──▶  FastAPI /webhook  (inbound)
                            ◀──REST────   app/whatsapp.py  (outbound)
```

## Inbound — receiving messages
WAHA POSTs events to `http://host.docker.internal:8000/webhook` (configured via
`WHATSAPP_HOOK_URL` + on the session). We subscribe to the **`message`** event. `main.webhook`:
- ignores `fromMe` and empty bodies;
- resolves the sender to a chat key — handling three JID shapes:
  - `@c.us` = normal contact (phone), `@g.us` = group (the bare group id is the key),
    `@lid` = GOWS "linked id" (real phone is in `_data.Info.SenderAlt`);
- for **groups**, prefixes incoming text with the sender's name (`"Alice: ..."`) so replies stay
  coherent about who said what;
- persists the message, then **debounces** (8s) so a burst becomes one reply.

> Gotcha we fixed: older group ids look like `<phone>-<timestamp>` (a **hyphen**). The JID builder
> `whatsapp.contact_chat_id` must keep the id verbatim — stripping non-digits breaks sends to those
> groups (newer all-digit ids are unaffected).

## Outbound — what's wired in `app/whatsapp.py`
Confirmed working on this instance:

| Function | WAHA endpoint | Used for |
|---|---|---|
| `send_text(chat_id, text)` | `POST /api/sendText` | every reply line, and the news drop |
| `send_typing(chat_id, ms)` | `POST /api/{session}/chats/{id}/typing` | the "typing…" indicator before each line |
| `get_chat_messages(chat_id, limit)` | `GET /api/{session}/chats/{id}/messages` | history import at enrollment |
| `list_chats()` | `GET /api/{session}/chats` | the enrollment dropdowns (`/api/chats`, `/api/groups`) |
| `start/restart/get_session_status` | `/api/sessions/{session}[...]` | login lifecycle, `/setup` page |
| `get_qr_code()` | `/api/{session}/auth/qr` | QR for first login |
| `send_reaction(message_id, emoji)` | `PUT /api/reaction` | the `react` **tool** — react to the message being replied to |
| `send_poll(chat_id, question, options)` | `POST /api/sendPoll` | the `send_poll` **tool** — group polls |
| `check_number_exists(phone)` | `GET /api/contacts/check-exists` | the `number_exists` **tool** |

### Two send styles (by design)
- **Conversational replies** are split on newlines and sent as **separate short messages**, each
  with its own typing indicator and a small pause (`app/scheduler.py`) — mimics how a person fires
  off several quick texts.
- **The news digest** is sent as **one message** (roast + link together) — a news drop as several
  pings reads like spam. (This was the "multiple messages" fix.)

## What WAHA additionally supports (not yet wired)
WAHA's API is much broader. These are available on the GOWS engine — **verify exact paths on your
instance's Swagger at http://localhost:3000/** before using:
- **Media:** `sendImage`, `sendFile`, `sendVoice`, `sendVideo` (we had `sendImage` briefly for the
  image news, now removed).
- **Rich:** `sendLocation`, `sendContactVcard`, ~~`sendPoll`~~ (**now wired** as the `send_poll`
  tool — e.g. a darts poll in "Darten = Life"), link previews (automatic from a URL in the text).
- **Reactions & receipts:** ~~`reaction`~~ (**now wired** as the `react` tool), `sendSeen` (read
  receipts), `startTyping`/`stopTyping` (we use typing).
- **Replies / quoting:** reply-to a specific message (`reply_to` / `quotedMessageId`).
- **Presence:** set online/typing presence.
- **Groups:** list/create groups, participants, subject, invite links.
- **Contacts:** profile info, ~~check-number-exists~~ (**now wired** as the `number_exists` tool),
  block/unblock.

## How this maps to the agent
Crucial boundary: **the hosted Foundry agent cannot call WAHA** (WAHA is local, the agent is behind
Foundry's auth gateway). There are two ways to bridge that, and we use the first:

1. **Local brain → the agent calls WAHA directly via function tools** (the default path). When the
   reply brain is local inference (`FoundryChatClient` in-process), `@tool` functions in
   `app/tools.py` (`react`, `send_poll`, `number_exists`) run in our process and hit WAHA
   themselves, mid-reply. The model decides when; the framework executes the call. See
   [`foundry-implementation-and-hosting.md`](./foundry-implementation-and-hosting.md) §4.
2. **Hosted brain → the agent returns an intent, the local app acts.** A hosted agent can't reach
   WAHA, so it would instead emit an intent in its JSON (e.g.
   `{"action":"poll", "question":..., "options":[...]}`) and the local app maps that to the WAHA
   call — the same split we use for the news digest. (Not needed while the brain is local.)

Either way all WhatsApp I/O stays local and auditable. Reactions/polls fire as immediate tool
side-effects; the reply *text* still flows through the human-timing queue + scheduler.

## Operational notes
- The session must be **WORKING** and have the **webhook** configured, or inbound silently does
  nothing. Re-check at `/setup`; the webhook is set on the session (survives WAHA restarts via its
  data volume, but a recreated session loses it).
- `timing.TEST_MODE = True` sends replies immediately (dev). Set `False` for human-like delays.
- Group replies are intentionally **sparse** — a separate **confidence gate** (`reply_engine._group_gate`)
  scores each group message 0–1 and the twin only chimes in at/above `GROUP_REPLY_THRESHOLD` (0.8),
  so it adds something rather than replying to everything. Decisions show on the dashboard.
