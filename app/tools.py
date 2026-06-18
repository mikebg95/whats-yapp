"""Function tools the reply model can call during generation.

These are real Microsoft Agent Framework tools (`@tool`). On the **local** inference
path they run in-process, so they can reach WAHA and our SQLite directly — this is
how the agent actually *does* something on your machine: react to a message, post a
poll, remember a fact. The model decides *when* to call them; the framework runs the
function and feeds the result back into the reply (the tool loop).

Boundary: WAHA/DB-touching tools only work where the process can reach those services
(the local app). The Foundry **hosted-agent container can't**, so it gets
`portable_tools()` (compute-only). `reply_engine` picks the set per
`config.WHATSYAPP_RUNTIME`.

`local_tools(contact_id, chat_id, target_message_id)` binds the chat context via
closures, so the WAHA tools target the right chat / the message being replied to
WITHOUT the model having to supply (and guess) ids. `whatsapp` is imported lazily
inside the tool bodies so its httpx dependency never enters the hosted import graph.
"""
import logging
from typing import Optional

from agent_framework import tool

logger = logging.getLogger(__name__)


@tool
def split_bill(total: float, people: int, tip_percent: float = 0.0) -> str:
    """Split a bill evenly between people. Use when someone asks who owes what.

    Args:
        total: the total amount in euros.
        people: how many people split it (must be >= 1).
        tip_percent: optional tip percentage added before splitting (e.g. 10 for 10%).
    """
    try:
        if people < 1:
            return "Need at least 1 person to split the bill."
        grand = total * (1 + tip_percent / 100.0)
        each = grand / people
        tip_note = f" (incl. {tip_percent:.0f}% tip = €{grand:.2f})" if tip_percent else ""
        return f"€{total:.2f}{tip_note} split {people} ways = €{each:.2f} each."
    except Exception as exc:  # a tool must never crash the reply loop
        return f"Could not split the bill: {exc}"


def portable_tools() -> list:
    """Compute-only tools that work anywhere, including the hosted container."""
    return [split_bill]


def local_tools(contact_id: Optional[int], chat_id: str, target_message_id: str) -> list:
    """Full toolset, bound to the current chat. LOCAL path only — these reach WAHA +
    SQLite, which the hosted container cannot. The chat context is captured in
    closures, so it isn't exposed as tool arguments the model would have to guess."""

    @tool
    async def react(emoji: str) -> str:
        """React to the message you're replying to with a single emoji (e.g. "👍", "😂", "🔥").
        Use sparingly — only when a reaction adds more than words would."""
        if not target_message_id:
            return "No message available to react to right now."
        try:
            from app import whatsapp  # lazy: keep WAHA/httpx out of the hosted import graph
            await whatsapp.send_reaction(target_message_id, emoji)
            return f"Reacted {emoji}."
        except Exception as exc:
            logger.warning("react tool failed: %s", exc)
            return f"Could not react: {exc}"

    @tool
    async def send_poll(question: str, options: list[str]) -> str:
        """Post a WhatsApp poll to this chat. Good for group decisions ("who's coming?").

        Args:
            question: the poll question.
            options: 2–12 short answer options.
        """
        if not chat_id:
            return "No chat available to post a poll to."
        if not options or len(options) < 2:
            return "A poll needs at least 2 options."
        try:
            from app import whatsapp
            await whatsapp.send_poll(chat_id, question, options)
            return f"Posted poll: {question} ({len(options)} options)."
        except Exception as exc:
            logger.warning("send_poll tool failed: %s", exc)
            return f"Could not post the poll: {exc}"

    @tool
    async def number_exists(phone: str) -> str:
        """Check whether a phone number is registered on WhatsApp.
        `phone` is digits including the country code."""
        try:
            from app import whatsapp
            res = await whatsapp.check_number_exists(phone)
            return ("Yes, that number is on WhatsApp." if res.get("numberExists")
                    else "No, that number is not on WhatsApp.")
        except Exception as exc:
            logger.warning("number_exists tool failed: %s", exc)
            return f"Could not check the number: {exc}"

    @tool
    async def remember(fact: str) -> str:
        """Save a durable fact about this person/chat for later (preferences, plans, etc.).
        Use when they tell you something worth remembering."""
        if contact_id is None:
            return "No contact to remember this for."
        try:
            from app.models import get_db, add_memory
            async with get_db() as db:
                await add_memory(db, contact_id, fact)
            return "Noted."
        except Exception as exc:
            logger.warning("remember tool failed: %s", exc)
            return f"Could not save that: {exc}"

    @tool
    async def recall(topic: str = "") -> str:
        """Recall facts you previously saved about this person/chat.
        Optionally filter by a topic word."""
        if contact_id is None:
            return "No contact to recall for."
        try:
            from app.models import get_db, get_memories
            async with get_db() as db:
                facts = await get_memories(db, contact_id, like=topic or None)
            return ("I remember: " + "; ".join(facts)) if facts else "Nothing saved yet."
        except Exception as exc:
            logger.warning("recall tool failed: %s", exc)
            return f"Could not recall: {exc}"

    return [react, send_poll, number_exists, remember, recall, split_bill]
