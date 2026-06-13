"""Background loop: drain the reply_queue and send pending messages."""
import asyncio
import logging
import random

from app import models, whatsapp
from app.timing import typing_duration_ms

logger = logging.getLogger(__name__)


async def run_scheduler():
    """Runs forever, polling the reply_queue every 30 seconds."""
    while True:
        try:
            async with models.get_db() as db:
                pending = await models.get_pending_replies(db)

            for item in pending:
                try:
                    async with models.get_db() as db:
                        contact = await _get_contact(db, item.contact_id)
                        if not contact or not contact.is_active:
                            await models.mark_reply_sent(db, item.id)
                            continue

                    chat_id = whatsapp.phone_to_chat_id(contact.phone_number)

                    # A reply may contain multiple lines — each line is sent as a
                    # SEPARATE WhatsApp message, with its own typing indicator, like
                    # a real person firing off short messages in a row.
                    parts = [p.strip() for p in item.content.splitlines() if p.strip()]
                    if not parts:
                        parts = [item.content]

                    for idx, part in enumerate(parts):
                        typing_ms = typing_duration_ms(part)
                        try:
                            await whatsapp.send_typing(chat_id, typing_ms)
                            await asyncio.sleep(typing_ms / 1000)
                        except Exception:
                            pass  # typing indicator is best-effort

                        await whatsapp.send_text(chat_id, part)

                        async with models.get_db() as db:
                            await models.save_message(
                                db,
                                contact_id=item.contact_id,
                                direction="outgoing",
                                content=part,
                                is_ai_generated=True,
                            )

                        # Small natural pause between consecutive messages
                        if idx < len(parts) - 1:
                            await asyncio.sleep(random.uniform(0.8, 2.0))

                    async with models.get_db() as db:
                        await models.mark_reply_sent(db, item.id)
                        await models.touch_contact(db, item.contact_id)

                    logger.info("Sent reply (%d msg) to %s: %s",
                                len(parts), contact.display_name, item.content[:60])

                except Exception as exc:
                    logger.error("Failed to send reply id=%s: %s", item.id, exc)

        except Exception as exc:
            logger.error("Scheduler error: %s", exc)

        await asyncio.sleep(3)


async def _get_contact(db, contact_id):
    async with db.execute("SELECT * FROM contacts WHERE id=?", (contact_id,)) as cur:
        row = await cur.fetchone()
    if not row:
        return None
    return models.Contact(**dict(row))
