# Test & follow the live build in a group chat

A hands-on runbook for the **version that's live now**: the local in-process brain with the
**group confidence gate** (only replies at ≥80%) and the **WAHA tools** (react / poll / remember /
recall / split_bill). It shows how to drive a group chat and **watch every decision the agent makes**.

For the Foundry-auth / inference-swap checks (Levels 0–3) see [`../TESTING.md`](../TESTING.md); for
how the pieces fit, [`agentic-development-and-foundry.md`](./agentic-development-and-foundry.md).

---

## 0. Pre-flight checklist

| ✓ | Check | How |
|---|---|---|
| | Signed in to Azure | `az login` (the local brain calls gpt-4.1 — see `../TESTING.md` Level 1) |
| | `.env` set | `FOUNDRY_PROJECT_ENDPOINT` + `FOUNDRY_MODEL=gpt-4.1`; **`BRAIN_LOCAL_URL` unset/blank** |
| | Brain is **local** | Dashboard → *Inference* panel shows **"Local inference (FoundryChatClient)"** (NOT a hosted agent). This is required for the WAHA tools to fire — only the in-process path can reach WAHA. |
| | Fast feedback | `app/timing.py` → `TEST_MODE = True` (the default) → replies send within seconds, no human delay |
| | Group enrolled **and active** | Dashboard → *Enroll a Group* → pick it → wait for `Enrolled <name> — agent is now active` in the logs. No profile = no reply (not even a gate decision). |

> **The #1 gotcha:** the twin is **your own** WhatsApp account, and the webhook **ignores your own
> messages** (`fromMe`). So a message *you* send in the group will **not** trigger anything — someone
> **else** in the group has to send. To test solo, add a second phone/WhatsApp account to the group
> and message from that.

---

## 1. Start it, with logs you can follow

`./start.sh` runs WAHA (Docker, `:3000`) + the app (uvicorn, `:8000`) **in the foreground**, so all
logs stream to that terminal. To also save them for filtering:

```bash
./start.sh 2>&1 | tee data/server.log
```

First time only: open **http://localhost:8000/setup** and scan the WhatsApp QR.

---

## 2. Set up your three windows

Watch all three at once — they show the same event from three angles:

1. **Logs** (the terminal, or a second one):
   ```bash
   tail -f data/server.log | grep --line-buffered -E "WEBHOOK|group gate|Queued reply|Sent reply|tool (failed|error)"
   ```
2. **Dashboard** — http://localhost:8000/ → the **"Group Gate — recent decisions"** card (the
   confidence meter). *Server-rendered: refresh to see new rows.*
3. **WhatsApp** — the enrolled group on your phone, to see reactions / polls / replies land.

---

## 3. What each signal looks like

When a group message arrives you'll see this chain in the logs:

```
… INFO WEBHOOK: {'event': 'message', 'payload': {'from': '...@g.us', 'body': 'Alice: ...'}}
… INFO group gate: confidence=0.42 action=lurk emoji=- reason=two others mid-convo   ← the decision
… INFO group gate: confidence=0.30 action=react emoji=🔥 reason=hype, fits a reaction  ← react-only
… INFO Queued reply for contact_id=7 at 2026-… : ja man leuk idee…           ← only if action=reply
… INFO Sent reply (2 msg) to Darten = Life: ja man leuk idee…                ← scheduler sent it
```

- **`group gate: confidence=… action=… emoji=… reason=…`** is the line to watch — printed for
  *every* group message (`reply_engine._group_gate`). `action` is **reply** (full text, gate ≥0.8) /
  **react** (just the emoji, a lighter presence) / **lurk** (nothing).
- An **@mention of you** is auto-rewritten from your raw number/LID to `@Max` before the judge sees
  it (`main._rewrite_self_mentions`), so being mentioned reliably scores as a reply.
- The same decision is written to the **dashboard card** (Group · Confidence % · Replied/Lurked ·
  Reason · time).
- **Tool calls (react / poll / …) succeed silently** — you see them by their *effect*: a reaction or
  poll appears in WhatsApp, and any text reply shows under **Recent AI-sent Messages**. Only tool
  *failures* log (`… tool failed: …`). (Want a log line on every tool call too? See §6.)

---

## 4. Group-chat test scenarios

Run these from another account in the group. "Threshold" is `GROUP_REPLY_THRESHOLD` (default 0.8).

| Send in the group (from someone else) | Expected gate | What you should see |
|---|---|---|
| Two people chit-chatting about something not involving you ("Bob: zin in t weekend?" / "Alice: zekerr") | **low** (`worth=False`) | Twin **lurks**. Dashboard row: sub-80% + reason like *"two others mid-convo"*. No WhatsApp reply. |
| A direct question/@mention to you ("Alice: @you ben jij er vrijdag bij?") | **high** (`worth=True`) | A reply lands in the group; logs show `Queued reply…` → `Sent reply…`; dashboard shows ≥80% **Replied**. |
| Plans/logistics ("Wie komt er darten vrijdag?") | **high** | A helpful, non-committal reply (the persona "never commits to concrete plans" rule). |
| Something react-worthy, no reply needed ("we hebben gewonnen!!!") | **react lane** | The judge sets a `react_emoji`; the app reacts (🔥/🎉) **on that message**. Logs show `action=react emoji=🔥`; dashboard shows **Reacted**. No text reply. |
| Ask for a poll ("iemand zin om te stemmen: wie komt darten? ja/nee/misschien") | high | The **`send_poll`** tool posts a real WhatsApp poll with those options. |
| Tell it a fact then later ask ("onthoud dat ik geen koriander lust" … later … "wat lust ik niet?") | high | `remember` saves it (`memories` table); `recall` brings it back in a later reply. |
| A bill ("splits €60 over 4 man incl 10% fooi") | high | `split_bill` is called; the reply states the per-person amount. |

Tip: while iterating, **lower the bar** so you see more replies — set `GROUP_REPLY_THRESHOLD=0.5`
in `.env` and restart (it auto-reloads on code edits, but `.env` changes need a restart). Raise to
`0.95` to watch it lurk more. 1:1 chats ignore the gate and always reply.

---

## 5. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Nothing happens at all | You messaged from **your own** account (`fromMe` is ignored) — send from another member. Confirm a `WEBHOOK:` line appears; if not, the WAHA session isn't `WORKING` or the webhook isn't set — recheck `/setup`. |
| `WEBHOOK` logs but no `group gate` line | Group not enrolled+active, or persona analysis hasn't finished (no profile) → wait for `Enrolled … now active`. Also confirm the message is from an **enrolled** group. |
| It lurks on everything | Threshold too high for your test traffic; lower `GROUP_REPLY_THRESHOLD`. Check the `reason=` on the dashboard — the judge is being strict on purpose. |
| It replies too much | Raise the threshold; the `reason=` tells you why it thought each was worthwhile. |
| Reply text appears but **no reaction/poll** | Tools only run on the **local** brain — confirm *Inference = Local* and `BRAIN_LOCAL_URL` is blank. Check for a `… tool failed:` warning (e.g. a WAHA path/payload mismatch in `app/whatsapp.py`). |
| `group gate: … reason=gate_error` | The gate fell back to lurk after an error (it fails closed). Check the lines just above — usually an auth/endpoint problem (see `../TESTING.md`). |
| 401/403/404 in logs | Foundry auth/endpoint/deployment — `az login`, `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MODEL`. |

---

## 6. Optional: log every tool call (louder tracing)

Successful tools are silent by default. If you want each call in the logs while testing, add one line
at the top of each tool body in `app/tools.py`, e.g. in `react`:

```python
logger.info("tool: react(emoji=%r) on %s", emoji, target_message_id)
```

(There's already a module `logger`.) Say the word and I'll wire concise `tool: …` logging into all of
them so the chain in §3 also shows the agent's tool decisions, not just their effects.
