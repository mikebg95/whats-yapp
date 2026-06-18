"""FastAPI application — webhook receiver, API routes, dashboard."""
import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from app import models, whatsapp, reply_engine, persona, brain, hosted_agents
from app.models import (
    get_db, init_db,
    get_contact_by_phone, get_contact, upsert_contact, set_contact_active,
    get_all_contacts, get_recent_messages, get_profile,
    save_message, enqueue_reply, get_recent_activity,
    get_weekly_message_counts, cancel_pending_replies,
    update_reply_content, cancel_reply,
)
from app.timing import calculate_send_time, conversation_momentum, should_initiate
from app.scheduler import run_scheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

templates = Jinja2Templates(directory="app/templates")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    asyncio.create_task(run_scheduler())
    logger.info("WhatsApp agent started")
    yield


app = FastAPI(title="WhatsApp Agent", lifespan=lifespan)


# ── Webhook ──────────────────────────────────────────────────────────────────

@app.post("/webhook")
async def webhook(request: Request):
    try:
        event = await request.json()
    except Exception:
        return JSONResponse({"ok": False}, status_code=400)

    logger.info("WEBHOOK: %s", event)

    if event.get("event") != "message":
        return {"ok": True}

    payload = event.get("payload", {})
    from_id: str = payload.get("from", "")
    body: str = payload.get("body", "").strip()
    from_me: bool = payload.get("fromMe", False)

    if from_me or not body or not from_id:
        return {"ok": True}

    # Dedupe: WAHA can deliver the same message event more than once. Ignore a
    # message id we've already handled so it never triggers a second reply.
    msg_id = payload.get("id", "")
    if msg_id:
        if msg_id in _seen_msg_ids:
            return {"ok": True}
        _seen_msg_ids.append(msg_id)
        if len(_seen_msg_ids) > 1000:
            del _seen_msg_ids[:500]

    # Group messages: `from` is the group JID (@g.us). The chat key is the bare
    # group id; the actual sender lives in `participant` / _data.Info.
    is_group_msg = from_id.endswith("@g.us")
    if is_group_msg:
        chat_key = whatsapp.chat_id_to_phone(from_id)
    # gows engine uses LID (@lid) instead of phone number (@c.us).
    # Real phone is in _data.Info.SenderAlt as "31612345678@s.whatsapp.net"
    elif from_id.endswith("@lid"):
        sender_alt = payload.get("_data", {}).get("Info", {}).get("SenderAlt", "")
        chat_key = sender_alt.split("@")[0] if sender_alt else whatsapp.chat_id_to_phone(from_id)
    else:
        chat_key = whatsapp.chat_id_to_phone(from_id)

    async with get_db() as db:
        contact = await get_contact_by_phone(db, chat_key)
        if not contact or not contact.is_active:
            return {"ok": True}

        # For group messages, prefix the incoming text with the sender's name so
        # replies stay coherent about who said what. Outgoing text stays clean,
        # and persona style measurement only looks at outgoing, so this is safe.
        # Rewrite an @mention of the owner (which arrives as his bare phone/LID number) to
        # "@<name>" so the gate/reply LLM recognises a self-mention, not a stranger's id.
        body = _rewrite_self_mentions(body, event.get("me", {}))
        content = body
        if is_group_msg:
            sender = _group_sender_name(payload)
            if sender:
                content = f"{sender}: {body}"

        # Persist incoming message (keep WAHA's own message id so the agent can
        # react to / quote this exact message later)
        await save_message(db, contact.id, "incoming", content, wa_message_id=msg_id or None)
        await models.touch_contact(db, contact.id)

        profile = await get_profile(db, contact.id)

    if not profile:
        logger.warning("No profile for contact %s — skipping reply", phone)
        return {"ok": True}

    # Debounce: a new message supersedes any in-flight reply for this contact.
    # This batches rapid bursts ("Yo man" + "hoe gaat het") into ONE reply
    # instead of firing a separate reply per message.
    prev = _pending_handlers.get(contact.id)
    if prev and not prev.done():
        prev.cancel()
    async with get_db() as db:
        await cancel_pending_replies(db, contact.id)

    task = asyncio.create_task(_handle_reply_debounced(contact.id))
    _pending_handlers[contact.id] = task
    return {"ok": True}


# Per-contact in-flight reply tasks, used to debounce rapid message bursts
_pending_handlers: dict[int, "asyncio.Task"] = {}

# Recently handled WhatsApp message ids, to drop duplicate webhook deliveries
_seen_msg_ids: list[str] = []

# Seconds to wait after the last incoming message before replying — lets the
# contact finish typing their burst so we answer all of it at once
DEBOUNCE_SECONDS = 8


def _group_sender_name(payload: dict) -> str:
    """Best-effort display name for the sender of a group message."""
    info = payload.get("_data", {}).get("Info", {})
    name = info.get("PushName") or payload.get("notifyName") or ""
    if name:
        return name.strip()
    participant = payload.get("participant") or info.get("Sender") or info.get("SenderAlt") or ""
    return participant.split("@")[0] if participant else ""


def _rewrite_self_mentions(text: str, me: dict) -> str:
    """A WhatsApp @mention arrives as the mentioned user's bare id (phone or LID), e.g.
    "@85534525411542". The owner's own ids are in the webhook `me` object
    (`{id, lid, jid, pushName}`). Rewrite a mention of the OWNER to "@<name>" so the gate /
    reply LLM sees a clear self-mention instead of a stranger's number. Mentions of other
    people are left untouched (they correctly read as "not for Max")."""
    if not text or not isinstance(me, dict):
        return text
    name = (me.get("pushName") or "Max").strip() or "Max"
    seen = set()
    for key in ("id", "lid", "jid"):
        raw = me.get(key) or ""
        digits = "".join(ch for ch in raw.split("@")[0].split(":")[0] if ch.isdigit())
        if digits and digits not in seen:
            seen.add(digits)
            text = text.replace(f"@{digits}", f"@{name}")
    return text


def _split_trailing_incoming(recent: list) -> tuple[list, str, str]:
    """Split history from the trailing run of incoming messages.

    Returns (history_without_trailing_incoming, joined_incoming_text,
    trigger_wa_message_id). The trigger id is the LAST incoming message's WAHA
    id — the message the twin is replying to, which the react/quote tools target.
    A burst of incoming messages is joined into one `incoming` text, so we keep
    the last one's id as the reaction target (it survives the flattening)."""
    i = len(recent)
    while i > 0 and recent[i - 1].direction == "incoming":
        i -= 1
    history = recent[:i]
    incoming_msgs = recent[i:]
    incoming = "\n".join(m.content for m in incoming_msgs if m.content).strip()
    if not incoming and recent:
        incoming = recent[-1].content
    trigger = (incoming_msgs[-1].wa_message_id if incoming_msgs
               else (recent[-1].wa_message_id if recent else None))
    return history, incoming, (trigger or "")


async def _handle_reply_debounced(contact_id: int):
    try:
        # Wait for the burst to finish. If another message arrives, this task
        # is cancelled and a fresh one takes over.
        await asyncio.sleep(DEBOUNCE_SECONDS)

        async with get_db() as db:
            contact = await get_contact(db, contact_id)
            profile = await get_profile(db, contact_id)
            recent = await get_recent_messages(db, contact_id, limit=40)
            active_agent = await hosted_agents.get_active(db)
            # One pinned Foundry session per chat (best-effort; "" => unpinned).
            session_id = await hosted_agents.get_or_create_session(
                db, contact_id, contact.phone_number, active_agent
            ) if contact else ""
        if not contact or not profile or not recent:
            return

        history, incoming, target_message_id = _split_trailing_incoming(recent)
        if not incoming:
            return

        chat_id = whatsapp.contact_chat_id(contact.phone_number, contact.is_group)

        # Route through the brain dispatcher: a selected hosted agent if any,
        # else local FoundryChatClient inference (also the fallback on error).
        # contact_id/chat_id/target_message_id let the local tool loop reach WAHA
        # and target the message being replied to (react/quote).
        reply = await brain.generate_reply(
            active_agent, profile, history, incoming,
            is_group=contact.is_group,
            group_name=contact.display_name if contact.is_group else "",
            session_id=session_id,
            contact_id=contact_id,
            chat_id=chat_id,
            target_message_id=target_message_id,
        )
        if not reply:
            return

        send_at = calculate_send_time(profile)
        async with get_db() as db:
            await enqueue_reply(db, contact_id, reply, send_at)
        logger.info("Queued reply for contact_id=%s at %s: %s", contact_id, send_at, reply[:60])
    except asyncio.CancelledError:
        # Superseded by a newer message — let the new task handle it
        logger.info("Reply for contact_id=%s superseded by new message", contact_id)
    except Exception as exc:
        logger.error("Reply generation failed for contact_id=%s: %s", contact_id, exc)
    finally:
        if _pending_handlers.get(contact_id) is asyncio.current_task():
            _pending_handlers.pop(contact_id, None)


# ── Dashboard pages ──────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    async with get_db() as db:
        contacts = await get_all_contacts(db)
        activity = await get_recent_activity(db, limit=30)
        pending = await _get_pending_with_names(db)
        active_agent = await hosted_agents.get_active(db)
        gate_decisions = await models.get_recent_group_decisions(db, limit=15)
    return templates.TemplateResponse(
        "dashboard.html",
        {"request": request, "contacts": contacts, "activity": activity,
         "pending": pending, "active_agent": active_agent,
         "gate_decisions": gate_decisions},
    )


async def _get_pending_with_names(db) -> list[dict]:
    async with db.execute(
        """SELECT q.id, q.content, q.send_after, c.display_name
           FROM reply_queue q JOIN contacts c ON c.id = q.contact_id
           WHERE q.status = 'pending' ORDER BY q.send_after"""
    ) as cur:
        rows = await cur.fetchall()
    return [dict(r) for r in rows]


@app.get("/api/qr-image")
async def qr_image():
    """Proxy the live QR code image from WAHA — always returns the current rotation."""
    import httpx
    from config import WAHA_BASE_URL, WAHA_SESSION, WAHA_API_KEY
    headers = {"X-Api-Key": WAHA_API_KEY} if WAHA_API_KEY else {}
    try:
        async with httpx.AsyncClient(base_url=WAHA_BASE_URL, timeout=5.0, headers=headers) as c:
            r = await c.get(f"/api/{WAHA_SESSION}/auth/qr", params={"format": "image"})
            if r.status_code == 200:
                return Response(content=r.content, media_type="image/png",
                                headers={"Cache-Control": "no-store"})
    except Exception:
        pass
    return Response(status_code=503)


@app.get("/api/session-status")
async def session_status_api():
    status = await whatsapp.get_session_status()
    return {"status": status.get("status", "UNKNOWN")}


@app.get("/setup", response_class=HTMLResponse)
async def setup_page(request: Request):
    status = await whatsapp.get_session_status()
    session_status = status.get("status", "UNKNOWN")

    # Start session only if it doesn't exist yet — never auto-restart
    if session_status == "NOT_FOUND":
        try:
            await whatsapp.start_session()
            await asyncio.sleep(2)
            status = await whatsapp.get_session_status()
            session_status = status.get("status", "UNKNOWN")
        except Exception:
            pass

    return templates.TemplateResponse(
        "setup.html",
        {"request": request, "status": status},
    )


@app.post("/api/session/restart")
async def restart_session_api():
    try:
        await whatsapp.restart_session()
    except Exception:
        await whatsapp.start_session()
    return {"ok": True}


# ── Contact API ──────────────────────────────────────────────────────────────

@app.get("/api/chats")
async def api_list_chats():
    """Fetch live chat list from WAHA for the enrollment UI."""
    try:
        chats = await whatsapp.list_chats()
        # Only individual chats (not groups)
        individual = [c for c in chats if not c.get("id", "").endswith("@g.us")]
        return individual
    except Exception as exc:
        raise HTTPException(502, detail=str(exc))


@app.get("/api/groups")
async def api_list_groups():
    """Fetch live group chats from WAHA for the group-enrollment UI."""
    try:
        chats = await whatsapp.list_chats()
        groups = []
        for c in chats:
            chat_id = c.get("id", "")
            if not chat_id.endswith("@g.us"):
                continue
            groups.append({
                "id": whatsapp.chat_id_to_phone(chat_id),  # bare group id (stored as phone_number)
                "name": c.get("name") or c.get("subject") or chat_id,
            })
        return groups
    except Exception as exc:
        raise HTTPException(502, detail=str(exc))


@app.post("/api/contacts/enroll")
async def enroll_contact(
    phone: str = Form(...), name: str = Form(...), is_group: bool = Form(False)
):
    """Enroll a contact or group: import history, run persona analysis, activate agent."""
    async with get_db() as db:
        contact_id = await upsert_contact(db, phone, name, is_group=is_group)

    # Run history import + analysis in background (can take a while)
    asyncio.create_task(_enroll_background(contact_id, phone, name, is_group))
    return RedirectResponse(url="/", status_code=303)


async def _enroll_background(contact_id: int, phone: str, name: str, is_group: bool = False):
    try:
        chat_id = whatsapp.contact_chat_id(phone, is_group)

        # Fetch up to 500 historical messages from WAHA
        raw_msgs = await whatsapp.get_chat_messages(chat_id, limit=500)

        async with get_db() as db:
            for m in raw_msgs:
                direction = "outgoing" if m.get("fromMe") else "incoming"
                content = m.get("body", "").strip()
                if not content:
                    continue
                ts = datetime.utcfromtimestamp(m["timestamp"]).isoformat() if m.get("timestamp") else None
                await save_message(db, contact_id, direction, content, timestamp=ts,
                                   wa_message_id=m.get("id"))

            messages = await get_recent_messages(db, contact_id, limit=500)

        logger.info("Analyzing persona for %s (%d messages)...", name, len(messages))
        async with get_db() as db:
            await persona.analyze_and_save_profile(db, contact_id, messages)

        async with get_db() as db:
            await set_contact_active(db, contact_id, True)

        logger.info("Enrolled %s (id=%s) — agent is now active", name, contact_id)
    except Exception as exc:
        logger.error("Enrollment failed for contact_id=%s: %s", contact_id, exc)


@app.post("/api/contacts/{contact_id}/deactivate")
async def deactivate_contact(contact_id: int):
    async with get_db() as db:
        await set_contact_active(db, contact_id, False)
        await cancel_pending_replies(db, contact_id)
    return RedirectResponse(url="/", status_code=303)


@app.post("/api/contacts/{contact_id}/activate")
async def activate_contact(contact_id: int):
    async with get_db() as db:
        await set_contact_active(db, contact_id, True)
    return RedirectResponse(url="/", status_code=303)


@app.post("/api/contacts/{contact_id}/reanalyze")
async def reanalyze_contact(contact_id: int):
    """Re-run persona analysis for a contact."""
    async with get_db() as db:
        messages = await get_recent_messages(db, contact_id, limit=500)
    asyncio.create_task(_reanalyze(contact_id, messages))
    return {"ok": True, "message": "Re-analysis started"}


async def _reanalyze(contact_id: int, messages):
    async with get_db() as db:
        await persona.analyze_and_save_profile(db, contact_id, messages)
    logger.info("Re-analysis complete for contact_id=%s", contact_id)


@app.get("/api/contacts/{contact_id}/profile")
async def get_contact_profile(contact_id: int):
    async with get_db() as db:
        p = await get_profile(db, contact_id)
    if not p:
        raise HTTPException(404, "No profile found")
    return {
        "relationship_type": p.relationship_type,
        "writing_style": p.writing_style,
        "topics": p.topics,
        "user_avg_response_delay_min": p.user_avg_response_delay_min,
        "notes": p.notes,
        "analyzed_at": p.analyzed_at,
    }


@app.get("/api/contacts/{contact_id}/momentum")
async def get_momentum(contact_id: int):
    async with get_db() as db:
        counts = await get_weekly_message_counts(db, contact_id, weeks=4)
    score = conversation_momentum(counts)
    return {"momentum": round(score, 2), "weekly_counts": counts}


# ── Hosted agents API ──────────────────────────────────────────────────────────

@app.get("/api/agents")
async def api_list_agents():
    """Discover hosted agents in the Foundry project + the active selection."""
    async with get_db() as db:
        active = await hosted_agents.get_active(db)
    return {"active": active, "agents": await hosted_agents.list_agents()}


@app.post("/api/agents/select")
async def api_select_agent(agent_name: str = Form("")):
    """Set the active reply brain. Empty = local inference."""
    async with get_db() as db:
        await hosted_agents.set_active(db, agent_name.strip())
    return RedirectResponse(url="/", status_code=303)


# ── Epic-news digest (tool-calling) ─────────────────────────────────────────────

@app.post("/api/news/post")
async def api_news_post(phone: str = Form(...)):
    """Trigger the hosted agent to research hot news + generate an image, then post
    it to the chosen group. Runs in the background (web search + image gen is slow)."""
    asyncio.create_task(_post_news(phone))
    return RedirectResponse(url="/", status_code=303)


async def _fetch_nos_headlines(limit: int = 8) -> str:
    """Pull today's top NOS headlines (title + article URL) as a numbered list.
    Done locally — the app has internet egress; the hosted container's is restricted."""
    import xml.etree.ElementTree as ET
    import httpx
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as c:
        r = await c.get("https://feeds.nos.nl/nosnieuwsalgemeen")
        r.raise_for_status()
        xml = r.text
    items = ET.fromstring(xml).findall(".//item")
    lines = []
    for i, it in enumerate(items[:limit], 1):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        if title and link:
            lines.append(f"{i}) {title} — {link}")
    return "\n".join(lines)


async def _post_news(phone: str):
    async with get_db() as db:
        contact = await get_contact_by_phone(db, phone)
        active = await hosted_agents.get_active(db)
        profile = await get_profile(db, contact.id) if contact else None
    if not contact:
        logger.warning("news: no enrolled contact for %s", phone)
        return

    try:
        headlines = await _fetch_nos_headlines()
    except Exception as exc:
        logger.error("news: NOS fetch failed: %s", exc)
        return
    if not headlines:
        logger.error("news: no NOS headlines")
        return

    # The hosted agent uses the persona only for VOICE; an empty style is fine.
    prof = profile or models.ContactProfile(
        contact_id=contact.id, relationship_type="friendship", writing_style={},
        topics=[], user_avg_response_delay_min=30.0, notes="", analyzed_at="",
    )
    result = await brain.news_digest(active, prof, group_name=contact.display_name, headlines=headlines)
    summary = (result.get("summary") or "").strip()
    if result.get("error") or not summary:
        logger.error("news digest failed: %s", result.get("error") or "empty summary")
        return

    # Post the whole digest as ONE message (roast + URL together) — a news drop as
    # several separate pings reads like spam. (Conversational replies still split per line.)
    chat_id = whatsapp.contact_chat_id(contact.phone_number, contact.is_group)
    url = (result.get("url") or "").strip()
    body = summary + (("\n" + url) if url else "")
    await whatsapp.send_text(chat_id, body)
    async with get_db() as db:
        await save_message(db, contact.id, "outgoing",
                           "[news] " + summary + (("\n" + url) if url else ""), is_ai_generated=True)
    logger.info("Posted NOS news to %s (url=%s)", contact.display_name, bool(url))


# ── Queued reply API ───────────────────────────────────────────────────────────

@app.post("/api/replies/{reply_id}/edit")
async def edit_reply(reply_id: int, content: str = Form(...)):
    """Edit the text of a queued reply (only works while it is still pending)."""
    async with get_db() as db:
        await update_reply_content(db, reply_id, content.strip())
    return RedirectResponse(url="/", status_code=303)


@app.post("/api/replies/{reply_id}/cancel")
async def cancel_reply_route(reply_id: int):
    """Cancel a queued reply before it sends (only works while it is still pending)."""
    async with get_db() as db:
        await cancel_reply(db, reply_id)
    return RedirectResponse(url="/", status_code=303)
