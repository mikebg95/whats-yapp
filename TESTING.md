# Testing the Azure AI Foundry inference swap

How to verify whats-yapp now runs inference on Azure AI Foundry (GPT-4.1) via the
Microsoft Agent Framework `FoundryChatClient`, instead of local Ollama.

Work top to bottom — each level is more thorough (and more expensive) than the last.

## Prerequisites (one-time)

```bash
pip install -r requirements.txt
az login                       # + az account set --subscription <id> if you have several
```

In `.env`, set the project endpoint:

```
FOUNDRY_PROJECT_ENDPOINT=https://ai-icunaasten-nonp-gwc-001.services.ai.azure.com/api/projects/naasten-llm-2
FOUNDRY_MODEL=gpt-4.1
```

Also confirm:
- A **`gpt-4.1`** deployment exists in that Foundry project (portal → Models + Endpoints).
- Your `az login` identity has the **Foundry User** (a.k.a. Azure AI User) /
  **Cognitive Services OpenAI User** role on the resource — otherwise calls return 401/403.

---

## Level 0 — wiring only (no Azure needed)

Confirms imports resolve, message conversion is correct, and prompts build.

```bash
python - <<'PY'
from app import llm_client, reply_engine, persona, main   # imports must succeed
msgs = llm_client._to_messages([{"role":"system","content":"hi"},
                                {"role":"user","content":"yo"}])
print("converted:", [(m.role, m.text) for m in msgs])      # roles + text preserved, not char-split
print("options:", dict(llm_client._options(temperature=0.6, num_ctx=4096)))  # num_ctx dropped
PY
```

Expected: `imports OK`, `[('system','hi'),('user','yo')]`, `{'temperature': 0.6}`.

Also confirm no Ollama remnants:

```bash
grep -rni ollama app/ config.py .env   # only explanatory comments in app/llm_client.py
```

---

## Level 1 — one-line live call (cheapest real test)

Confirms auth + endpoint + deployment all work end-to-end.

```bash
python -c "import asyncio; from app import llm_client; print(asyncio.run(llm_client.chat([{'role':'user','content':'say hi in dutch'}], temperature=0.6)))"
```

Expected: a short Dutch reply. An auth/404 error here means the endpoint, deployment
name, or RBAC role is wrong — not the code.

---

## Level 2 — real prompt path, no WhatsApp (recommended)

`test_foundry.py` runs the actual `reply_engine` + persona prompt against GPT-4.1 with a
fake "Mike" profile, so you can judge reply quality and the group lurk gate without WAHA.

```bash
python test_foundry.py
```

It exercises:
1. A raw client call.
2. A **1:1 reply** — should answer in short, lowercase, slangy Dutch.
3. A **group reply to a direct question** ("Mike jij ook?") — should answer.
4. The **group SKIP gate** (two others chatting, not about Mike) — should print `None`
   (Mike correctly stays silent).

`test_foundry.py` is a throwaway — delete it once you're satisfied.

---

## Level 3 — full end-to-end via the app

1. Start everything and scan the QR:
   ```bash
   ./start.sh
   ```
   Open http://localhost:8000/setup and scan the WhatsApp QR.
2. On the dashboard (http://localhost:8000/), **enroll** one 1:1 contact and one group.
   This pulls chat history from WAHA and runs persona analysis through `chat_json` —
   watch the logs for `Analyzing persona...` and any JSON parse errors.
3. From your phone, message the enrolled 1:1 chat. With `timing.TEST_MODE = True`
   (the default in `app/timing.py`) the reply queues and sends within seconds. Watch for
   `Queued reply for contact_id=...` in the logs and the queued-reply panel on the dashboard.
4. In the enrolled group, send one message aimed at Mike (should reply) and one message
   between two other people (Mike should stay silent — no message sent).

To restore realistic human timing afterwards, set `timing.TEST_MODE = False`.

---

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `ModuleNotFoundError: agent_framework` | `pip install -r requirements.txt` not run in the active venv |
| 401 / 403 on first real call | Missing **Foundry User** / **Cognitive Services OpenAI User** role, or wrong subscription (`az account set`) |
| 404 / "deployment not found" | `FOUNDRY_MODEL` doesn't match the deployment name in the Foundry project |
| Auth prompt loops / no token | `az login` expired — run it again |
| Replies look wrong but no error | Inference works; tune the prompt in `app/reply_engine.py` (model swap is fine) |
