"""Reply-generation dispatcher: hosted Foundry agent, with local fallback.

`generate_reply` mirrors `reply_engine.generate_reply` so callers (main.py) are
unaffected. If a hosted agent is selected (or BRAIN_LOCAL_URL points at a local
container), the conversation + persona are sent there; otherwise — or on any error —
it falls back to local `FoundryChatClient` inference via `reply_engine`.
"""
import logging
from dataclasses import asdict
from typing import Optional

from app import hosted_agents, reply_engine
from app.models import ContactProfile, Message
from config import BRAIN_LOCAL_URL

logger = logging.getLogger(__name__)


def _payload(profile: ContactProfile, history: list[Message], incoming: str,
             is_group: bool, group_name: str) -> dict:
    return {
        "op": "generate_reply",
        "profile": asdict(profile),
        "history": [asdict(m) for m in history],
        "incoming": incoming,
        "is_group": is_group,
        "group_name": group_name,
    }


async def generate_reply(
    active: str,
    profile: ContactProfile,
    history: list[Message],
    incoming: str,
    is_group: bool = False,
    group_name: str = "",
    session_id: str = "",
    contact_id: Optional[int] = None,
    chat_id: str = "",
    target_message_id: str = "",
) -> Optional[str]:
    """`active` is the selected hosted-agent name ("" = local). Resolve it via
    `hosted_agents.get_active(db)` before calling, so we don't hold a DB connection
    open across the (slow) inference call. `session_id` pins this chat's session.

    `contact_id`/`chat_id`/`target_message_id` are used only by the LOCAL inference
    path, where the model's tools can reach WAHA + SQLite (the hosted agent can't,
    so they're not sent in its payload)."""
    use_hosted = bool(BRAIN_LOCAL_URL) or bool(active)

    if use_hosted:
        try:
            result = await hosted_agents.invoke_reply(
                active, _payload(profile, history, incoming, is_group, group_name),
                session_id=session_id,
            )
            logger.info("reply via hosted agent %s (session=%s)", active or "(local container)",
                        session_id or "per-call")
            return result.get("reply")
        except Exception as exc:
            logger.warning("hosted agent failed (%s) — falling back to local inference", exc)

    return await reply_engine.generate_reply(
        profile, history, incoming, is_group=is_group, group_name=group_name,
        contact_id=contact_id, chat_id=chat_id, target_message_id=target_message_id,
    )


async def news_digest(active: str, profile: ContactProfile, group_name: str = "",
                      headlines: str = "") -> dict:
    """Ask the hosted agent to write a Mike-voice roast (2-4 lines) about one of the
    given NOS `headlines` and echo that story's URL. The local app fetches NOS and
    passes the headlines in; the agent only does the language.

    Returns {"summary": str, "url": str} or {"error": str}.
    """
    if not active and not BRAIN_LOCAL_URL:
        return {"error": "No hosted agent selected — pick the hosted agent in the dashboard first."}
    payload = {"op": "news_digest", "profile": asdict(profile),
               "group_name": group_name, "headlines": headlines}
    try:
        result = await hosted_agents.invoke_reply(active, payload, timeout=120.0)
        logger.info("news_digest via hosted agent %s (url=%s)",
                    active or "(local container)", bool(result.get("url")))
        return result
    except Exception as exc:
        logger.error("news_digest failed: %s", exc)
        return {"error": str(exc)}
