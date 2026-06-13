"""WAHA REST API client."""
import httpx
from typing import Optional

from config import WAHA_BASE_URL, WAHA_SESSION, WAHA_API_KEY


def _client() -> httpx.AsyncClient:
    headers = {"X-Api-Key": WAHA_API_KEY} if WAHA_API_KEY else {}
    return httpx.AsyncClient(base_url=WAHA_BASE_URL, timeout=30.0, headers=headers)


async def start_session() -> dict:
    async with _client() as c:
        r = await c.post(f"/api/sessions/{WAHA_SESSION}/start")
        r.raise_for_status()
        return r.json()


async def restart_session() -> dict:
    async with _client() as c:
        r = await c.post(f"/api/sessions/{WAHA_SESSION}/restart")
        r.raise_for_status()
        return r.json()


async def get_session_status() -> dict:
    async with _client() as c:
        r = await c.get(f"/api/sessions/{WAHA_SESSION}")
        if r.status_code == 404:
            return {"status": "NOT_FOUND"}
        r.raise_for_status()
        return r.json()


async def get_qr_code() -> Optional[str]:
    """Returns the QR code as a base64 data URI, or None if not in scan state."""
    import base64
    async with _client() as c:
        r = await c.get(f"/api/{WAHA_SESSION}/auth/qr", params={"format": "image"})
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
            return "data:image/png;base64," + base64.b64encode(r.content).decode()
        return None


async def send_text(chat_id: str, text: str) -> dict:
    """Send a plain text message. chat_id format: '31612345678@c.us'"""
    async with _client() as c:
        r = await c.post(
            f"/api/sendText",
            json={"chatId": chat_id, "text": text, "session": WAHA_SESSION},
        )
        r.raise_for_status()
        return r.json()


async def send_typing(chat_id: str, duration_ms: int = 3000):
    """Send typing indicator for `duration_ms` milliseconds."""
    async with _client() as c:
        await c.post(
            f"/api/{WAHA_SESSION}/chats/{chat_id}/typing",
            json={"duration": duration_ms},
        )


async def get_chat_messages(chat_id: str, limit: int = 100) -> list[dict]:
    """Fetch recent message history for a chat from WAHA."""
    async with _client() as c:
        r = await c.get(
            f"/api/{WAHA_SESSION}/chats/{chat_id}/messages",
            params={"limit": limit, "downloadMedia": False},
        )
        r.raise_for_status()
        return r.json()


async def list_chats() -> list[dict]:
    """Return a list of all chats (contacts/groups)."""
    async with _client() as c:
        r = await c.get(f"/api/{WAHA_SESSION}/chats")
        r.raise_for_status()
        return r.json()


def phone_to_chat_id(phone: str) -> str:
    """Convert a bare phone number to WhatsApp chat ID format."""
    digits = "".join(c for c in phone if c.isdigit())
    return f"{digits}@c.us"


def contact_chat_id(phone_number: str, is_group: bool) -> str:
    """Build the WAHA chat ID for a managed chat.

    Groups use the `@g.us` suffix (phone_number holds the bare group id);
    individuals use the normal `@c.us` phone format.
    """
    if is_group:
        digits = "".join(c for c in phone_number if c.isdigit())
        return f"{digits}@g.us"
    return phone_to_chat_id(phone_number)


def chat_id_to_phone(chat_id: str) -> str:
    return chat_id.split("@")[0]
