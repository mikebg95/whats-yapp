"""Foundry Hosted Agent — the whats-yapp reply brain.

Runs as a containerized Invocations service. The local whats-yapp app POSTs a
conversation + persona profile here; this returns a finished reply (or null when
the group lurk gate decides Mike should stay silent).

It reuses the SAME brain source as the local app — `app.reply_engine` /
`app.persona` / `app.llm_client` — so behavior is identical whether inference runs
locally or here. Inside the container, `llm_client` authenticates with the
platform-injected agent identity (DefaultAzureCredential) and the injected
FOUNDRY_PROJECT_ENDPOINT, and calls the gpt-4.1 deployment.

Payload contract (POST /invocations):
    {
      "op": "generate_reply",
      "profile": {"relationship_type": str, "writing_style": {...}},
      "history": [{"direction": "incoming"|"outgoing", "content": str, "timestamp": str}],
      "incoming": str,
      "is_group": bool,
      "group_name": str
    }
Response: {"reply": "<text with \\n between message-lines>" | null}
"""
import logging

from azure.ai.agentserver.invocations import InvocationAgentServerHost
from starlette.responses import JSONResponse, Response

from app import reply_engine
from app.models import ContactProfile, Message

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("whatsyapp.brain")

app = InvocationAgentServerHost()


def _profile_from(data: dict) -> ContactProfile:
    """Reconstruct a ContactProfile. Only relationship_type + writing_style drive
    the prompt; the rest get harmless defaults."""
    p = data.get("profile") or {}
    return ContactProfile(
        contact_id=p.get("contact_id", 0),
        relationship_type=p.get("relationship_type", "friendship"),
        writing_style=p.get("writing_style", {}) or {},
        topics=p.get("topics", []) or [],
        user_avg_response_delay_min=p.get("user_avg_response_delay_min", 30.0),
        notes=p.get("notes", ""),
        analyzed_at=p.get("analyzed_at", ""),
    )


def _history_from(data: dict) -> list[Message]:
    out: list[Message] = []
    for i, m in enumerate(data.get("history") or []):
        out.append(Message(
            id=m.get("id", i),
            contact_id=m.get("contact_id", 0),
            direction=m.get("direction", "incoming"),
            content=m.get("content", "") or "",
            timestamp=m.get("timestamp", "") or "",
            is_ai_generated=m.get("is_ai_generated", False),
        ))
    return out


async def _news_digest(profile: ContactProfile, group_name: str, headlines: str) -> dict:
    """Write a Mike-voice roast (2-4 lines) about ONE of today's NOS headlines, and
    echo that story's URL. The local app fetches NOS and passes `headlines` (numbered,
    each with its URL) — fetching is the app's job, language is the agent's.

    Returns {"summary": "<2-4 roast lines>", "url": "<chosen story url>"}.
    """
    from app import llm_client

    fingerprint = reply_engine._build_style_fingerprint(profile)
    where = f" '{group_name}'" if group_name else ""
    system = (
        f"You are Max dropping a news story in the WhatsApp group{where}. Below are today's NOS "
        "headlines (Dutch news), each with a URL. Pick the ONE most epic / interesting / spicy "
        "story and post 2-4 very short lines about it in your EXACT texting voice: Dutch, casual "
        "slang, no periods, no emoji.\n"
        "ALWAYS work in a roast of Mike: tie the story to a cheeky jab at your mate Mike — he's "
        "always on the grind, a bit unsure of himself, panics sometimes. Land one dry, sarcastic "
        "Mike jab (punch up, keep it light; for genuinely grim/tragic news, drop the roast and "
        "react like a normal mate).\n"
        "On the FINAL line output exactly 'URL: <the exact url of the story you picked>' and nothing else there."
        "\n\n" + fingerprint + "\n\n" + reply_engine._MIKE_ROAST
    )
    user = f"Today's NOS headlines:\n{headlines}\n\nPost about the most epic one, with a roast."
    reply = await llm_client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.7,
    )

    # Split the URL line off the end; the rest is Mike's roast.
    url, kept = "", []
    for line in (reply or "").splitlines():
        s = line.strip()
        if s.upper().startswith("URL:"):
            url = s.split(":", 1)[1].strip()
        else:
            kept.append(line)
    summary = reply_engine._clean("\n".join(kept), uses_periods=False, strip_emoji=True)
    return {"summary": summary, "url": url}


@app.invoke_handler
async def handle_invoke(request) -> Response:
    try:
        data = await request.json()
    except Exception:
        return Response(content="invalid JSON", status_code=400)

    op = data.get("op", "generate_reply")
    profile = _profile_from(data)

    if op == "news_digest":
        try:
            result = await _news_digest(
                profile, data.get("group_name", "") or "", data.get("headlines", "") or "")
        except Exception as exc:
            logger.exception("news_digest failed")
            return JSONResponse({"error": str(exc)}, status_code=500)
        logger.info("news_digest -> summary=%s url=%s",
                    bool(result.get("summary")), bool(result.get("url")))
        return JSONResponse(result)

    if op != "generate_reply":
        return Response(content=f"unsupported op: {op}", status_code=400)

    incoming = (data.get("incoming") or "").strip()
    if not incoming:
        return Response(content="missing 'incoming'", status_code=400)

    history = _history_from(data)
    is_group = bool(data.get("is_group", False))
    group_name = data.get("group_name", "") or ""

    try:
        reply = await reply_engine.generate_reply(
            profile, history, incoming,
            is_group=is_group, group_name=group_name,
        )
    except Exception as exc:
        logger.exception("generate_reply failed")
        return JSONResponse({"error": str(exc)}, status_code=500)

    logger.info("generate_reply group=%s -> %s", is_group,
                (reply[:60] + "…") if reply else "<silent>")
    return JSONResponse({"reply": reply})


if __name__ == "__main__":
    app.run()
