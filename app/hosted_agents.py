"""Discover and call Foundry Hosted Agents from the local app.

Three jobs:
  - `list_agents()`  — "find your host agents": enumerate hosted agents + latest
    version status in the Foundry project (the dashboard's Inference panel).
  - `get_active` / `set_active` — which hosted agent (if any) generates replies.
    Empty string = use local inference.
  - `invoke_reply(agent_name, payload)` — call a hosted agent's Invocations endpoint
    through the Foundry gateway (Entra token), or a locally-running container when
    BRAIN_LOCAL_URL is set (inner-loop testing).

Auth is DefaultAzureCredential (`az login` locally). Hosted agents are preview, so the
project client uses allow_preview=True and invoke calls send the V1Preview feature header.
"""
import asyncio
import logging

import aiosqlite
import httpx
from azure.identity.aio import DefaultAzureCredential

from app.models import get_setting, set_setting
from config import BRAIN_LOCAL_URL, FOUNDRY_PROJECT_ENDPOINT

logger = logging.getLogger(__name__)

_ACTIVE_KEY = "active_agent_name"
_AI_SCOPE = "https://ai.azure.com/.default"
_PREVIEW_HEADER = {"Foundry-Features": "HostedAgents=V1Preview"}


def _field(obj, name, default=None):
    """AgentDetails / AgentVersionDetails support both attribute and item access."""
    try:
        return getattr(obj, name)
    except AttributeError:
        try:
            return obj[name]
        except Exception:
            return default


# ── Selection state ───────────────────────────────────────────────────────────

async def get_active(db: aiosqlite.Connection) -> str:
    return await get_setting(db, _ACTIVE_KEY, "")


async def set_active(db: aiosqlite.Connection, name: str):
    await set_setting(db, _ACTIVE_KEY, name or "")


# ── Per-chat sessions ──────────────────────────────────────────────────────────
# A Foundry session pins one persistent sandbox (and trace group) per chat. NOTE:
# for the Invocations protocol the session does NOT store conversation history —
# we keep passing history in the payload. Pinning just means one session per chat
# instead of one per call (cleaner traces). See docs/LEARNING-foundry.md.

def _create_session_sync(agent_name: str, isolation_key: str) -> str:
    from azure.ai.projects import AIProjectClient
    from azure.ai.projects.models import VersionRefIndicator
    from azure.identity import DefaultAzureCredential as SyncCredential
    with SyncCredential() as cred, AIProjectClient(
        endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=cred, allow_preview=True
    ) as client:
        # A session must bind to a concrete agent version (aliases like @latest aren't
        # accepted here), so resolve the newest version first.
        ver = ""
        for v in client.agents.list_versions(agent_name, order="desc"):
            ver = str(_field(v, "version", "") or "")
            break
        # NOTE: this agent endpoint uses Entra isolation (scope derived from our token),
        # so we must NOT send a user_isolation_key header. The agent_session_id alone
        # pins the chat. (isolation_key is kept in the signature for a future Header-mode
        # endpoint.)
        s = client.beta.agents.create_session(
            agent_name, body={},
            version_indicator=VersionRefIndicator(agent_version=ver),
        )
        return _field(s, "agent_session_id", "") or ""


async def get_or_create_session(db: aiosqlite.Connection, contact_id: int,
                                chat_key: str, agent_name: str) -> str:
    """Return a stable Foundry session id for this chat (cached in settings).
    Best-effort: returns "" on any failure → the invoke falls back to an unpinned
    (per-call) session, so replies never break over this."""
    if not agent_name or not FOUNDRY_PROJECT_ENDPOINT:
        return ""
    key = f"session:{contact_id}"
    cached = await get_setting(db, key, "")
    if cached:
        return cached
    try:
        sid = await asyncio.to_thread(_create_session_sync, agent_name, chat_key)
        if sid:
            await set_setting(db, key, sid)
        return sid
    except Exception as exc:
        logger.warning("get_or_create_session failed for contact %s: %s", contact_id, exc)
        return ""


# ── Discovery ───────────────────────────────────────────────────────────────--

def _list_agents_sync() -> list[dict]:
    """Blocking discovery via the SYNC project client.

    We use the sync client (requests/certifi) rather than the async one on purpose:
    the azure-ai-projects aio transport (aiohttp) fails TLS verification on some
    local Python builds, while inference goes through the OpenAI/httpx path and is
    unaffected. Run this off the event loop with asyncio.to_thread()."""
    from azure.ai.projects import AIProjectClient
    from azure.identity import DefaultAzureCredential as SyncCredential

    out: list[dict] = []
    with SyncCredential() as cred, AIProjectClient(
        endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=cred, allow_preview=True
    ) as client:
        try:
            pager = client.agents.list(kind="hosted")
        except Exception:
            pager = client.agents.list()  # fall back if kind filter unsupported
        for a in pager:
            name = _field(a, "name")
            if not name:
                continue
            version, status = _field(a, "version"), _field(a, "status")
            if status is None:
                try:
                    for v in client.agents.list_versions(name, order="desc"):
                        version, status = _field(v, "version"), _field(v, "status")
                        break
                except Exception:
                    pass
            out.append({"name": name, "version": version, "status": status})
    return out


async def list_agents() -> list[dict]:
    """Return [{name, version, status}] for hosted agents in the project.
    Best-effort: returns [] if discovery fails (not authed, no endpoint, etc.)."""
    if not FOUNDRY_PROJECT_ENDPOINT:
        return []
    try:
        return await asyncio.to_thread(_list_agents_sync)
    except Exception as exc:
        logger.warning("list_agents failed: %s", exc)
        return []


# ── Invoke transport ────────────────────────────────────────────────────────--

async def _invoke_url(agent_name: str, session_id: str = "") -> tuple[str, dict]:
    """Resolve the POST target + headers. BRAIN_LOCAL_URL bypasses the gateway/auth.
    The Invocations endpoint reads the session from the `agent_session_id` QUERY param."""
    if BRAIN_LOCAL_URL:
        return BRAIN_LOCAL_URL, {"Content-Type": "application/json"}
    url = (
        f"{FOUNDRY_PROJECT_ENDPOINT.rstrip('/')}"
        f"/agents/{agent_name}/endpoint/protocols/invocations?api-version=v1"
    )
    if session_id:
        url += f"&agent_session_id={session_id}"
    async with DefaultAzureCredential() as cred:
        token = (await cred.get_token(_AI_SCOPE)).token
    return url, {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        **_PREVIEW_HEADER,
    }


async def invoke_reply(agent_name: str, payload: dict, session_id: str = "",
                       timeout: float = 120.0) -> dict:
    """POST a payload to the hosted agent's Invocations endpoint; return its JSON.
    Pass session_id to pin the call to a specific (per-chat) session."""
    url, headers = await _invoke_url(agent_name, session_id)
    async with httpx.AsyncClient(timeout=timeout) as c:
        r = await c.post(url, json=payload, headers=headers)
        r.raise_for_status()
        return r.json()
