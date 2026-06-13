import aiosqlite
import json
from contextlib import asynccontextmanager
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from config import DB_PATH


@dataclass
class Contact:
    id: int
    phone_number: str
    display_name: str
    is_active: bool
    enrolled_at: str
    last_message_at: Optional[str]
    is_group: bool = False


@dataclass
class ContactProfile:
    contact_id: int
    relationship_type: str
    writing_style: dict
    topics: list
    user_avg_response_delay_min: float
    notes: str
    analyzed_at: str


@dataclass
class Message:
    id: int
    contact_id: int
    direction: str  # "incoming" | "outgoing"
    content: str
    timestamp: str
    is_ai_generated: bool


@dataclass
class ReplyQueueItem:
    id: int
    contact_id: int
    content: str
    send_after: str
    status: str  # "pending" | "sent" | "cancelled"


@asynccontextmanager
async def get_db():
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA journal_mode=WAL")
        yield db


async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        await db.executescript("""
            CREATE TABLE IF NOT EXISTS contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phone_number TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                enrolled_at TEXT NOT NULL,
                last_message_at TEXT,
                is_group INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS contact_profiles (
                contact_id INTEGER PRIMARY KEY REFERENCES contacts(id),
                relationship_type TEXT NOT NULL,
                writing_style_json TEXT NOT NULL DEFAULT '{}',
                topics_json TEXT NOT NULL DEFAULT '[]',
                user_avg_response_delay_min REAL NOT NULL DEFAULT 30.0,
                notes TEXT NOT NULL DEFAULT '',
                analyzed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                contact_id INTEGER NOT NULL REFERENCES contacts(id),
                direction TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                is_ai_generated INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_messages_contact_ts
                ON messages(contact_id, timestamp);

            CREATE TABLE IF NOT EXISTS reply_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                contact_id INTEGER NOT NULL REFERENCES contacts(id),
                content TEXT NOT NULL,
                send_after TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
            );

            CREATE INDEX IF NOT EXISTS idx_reply_queue_status_time
                ON reply_queue(status, send_after);
        """)

        # ── Migrations for pre-existing databases ─────────────────────────────
        # `CREATE TABLE IF NOT EXISTS` won't add new columns to an existing table,
        # so backfill any columns added after the initial schema.
        async with db.execute("PRAGMA table_info(contacts)") as cur:
            cols = {r["name"] for r in await cur.fetchall()}
        if "is_group" not in cols:
            await db.execute(
                "ALTER TABLE contacts ADD COLUMN is_group INTEGER NOT NULL DEFAULT 0"
            )

        await db.commit()


# ── Contact helpers ──────────────────────────────────────────────────────────

def _normalize_phone(phone: str) -> str:
    """Strip leading + and whitespace so lookups always match regardless of format."""
    return phone.strip().lstrip("+")


async def upsert_contact(
    db: aiosqlite.Connection, phone: str, name: str, is_group: bool = False
) -> int:
    now = datetime.utcnow().isoformat()
    phone = _normalize_phone(phone)
    await db.execute(
        """INSERT INTO contacts (phone_number, display_name, is_active, enrolled_at, is_group)
           VALUES (?, ?, 0, ?, ?)
           ON CONFLICT(phone_number) DO UPDATE SET display_name=excluded.display_name""",
        (phone, name, now, int(is_group)),
    )
    await db.commit()
    async with db.execute("SELECT id FROM contacts WHERE phone_number=?", (phone,)) as cur:
        row = await cur.fetchone()
    return row["id"]


async def set_contact_active(db: aiosqlite.Connection, contact_id: int, active: bool):
    await db.execute(
        "UPDATE contacts SET is_active=? WHERE id=?", (int(active), contact_id)
    )
    await db.commit()


async def get_contact_by_phone(db: aiosqlite.Connection, phone: str) -> Optional[Contact]:
    phone = _normalize_phone(phone)
    async with db.execute("SELECT * FROM contacts WHERE phone_number=?", (phone,)) as cur:
        row = await cur.fetchone()
    if not row:
        return None
    return Contact(**dict(row))


async def get_contact(db: aiosqlite.Connection, contact_id: int) -> Optional[Contact]:
    async with db.execute("SELECT * FROM contacts WHERE id=?", (contact_id,)) as cur:
        row = await cur.fetchone()
    return Contact(**dict(row)) if row else None


async def get_all_contacts(db: aiosqlite.Connection) -> list[Contact]:
    async with db.execute("SELECT * FROM contacts ORDER BY display_name") as cur:
        rows = await cur.fetchall()
    return [Contact(**dict(r)) for r in rows]


async def touch_contact(db: aiosqlite.Connection, contact_id: int):
    now = datetime.utcnow().isoformat()
    await db.execute(
        "UPDATE contacts SET last_message_at=? WHERE id=?", (now, contact_id)
    )
    await db.commit()


# ── Profile helpers ──────────────────────────────────────────────────────────

async def save_profile(db: aiosqlite.Connection, profile: ContactProfile):
    now = datetime.utcnow().isoformat()
    await db.execute(
        """INSERT INTO contact_profiles
               (contact_id, relationship_type, writing_style_json, topics_json,
                user_avg_response_delay_min, notes, analyzed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(contact_id) DO UPDATE SET
               relationship_type=excluded.relationship_type,
               writing_style_json=excluded.writing_style_json,
               topics_json=excluded.topics_json,
               user_avg_response_delay_min=excluded.user_avg_response_delay_min,
               notes=excluded.notes,
               analyzed_at=excluded.analyzed_at""",
        (
            profile.contact_id,
            profile.relationship_type,
            json.dumps(profile.writing_style),
            json.dumps(profile.topics),
            profile.user_avg_response_delay_min,
            profile.notes,
            now,
        ),
    )
    await db.commit()


async def get_profile(db: aiosqlite.Connection, contact_id: int) -> Optional[ContactProfile]:
    async with db.execute(
        "SELECT * FROM contact_profiles WHERE contact_id=?", (contact_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return None
    return ContactProfile(
        contact_id=row["contact_id"],
        relationship_type=row["relationship_type"],
        writing_style=json.loads(row["writing_style_json"]),
        topics=json.loads(row["topics_json"]),
        user_avg_response_delay_min=row["user_avg_response_delay_min"],
        notes=row["notes"],
        analyzed_at=row["analyzed_at"],
    )


# ── Message helpers ──────────────────────────────────────────────────────────

async def save_message(
    db: aiosqlite.Connection,
    contact_id: int,
    direction: str,
    content: str,
    timestamp: Optional[str] = None,
    is_ai_generated: bool = False,
) -> int:
    ts = timestamp or datetime.utcnow().isoformat()
    async with db.execute(
        """INSERT INTO messages (contact_id, direction, content, timestamp, is_ai_generated)
           VALUES (?, ?, ?, ?, ?)""",
        (contact_id, direction, content, ts, int(is_ai_generated)),
    ) as cur:
        row_id = cur.lastrowid
    await db.commit()
    return row_id


async def get_recent_messages(
    db: aiosqlite.Connection, contact_id: int, limit: int = 30
) -> list[Message]:
    async with db.execute(
        """SELECT * FROM messages WHERE contact_id=?
           ORDER BY timestamp DESC LIMIT ?""",
        (contact_id, limit),
    ) as cur:
        rows = await cur.fetchall()
    msgs = [
        Message(
            id=r["id"],
            contact_id=r["contact_id"],
            direction=r["direction"],
            content=r["content"],
            timestamp=r["timestamp"],
            is_ai_generated=bool(r["is_ai_generated"]),
        )
        for r in rows
    ]
    return list(reversed(msgs))  # chronological order


async def get_weekly_message_counts(
    db: aiosqlite.Connection, contact_id: int, weeks: int = 4
) -> list[int]:
    """Returns message count per week for the last `weeks` weeks, oldest first."""
    async with db.execute(
        """SELECT strftime('%W-%Y', timestamp) as week, COUNT(*) as cnt
           FROM messages
           WHERE contact_id=?
             AND timestamp >= datetime('now', ? || ' days')
           GROUP BY week
           ORDER BY week""",
        (contact_id, f"-{weeks * 7}"),
    ) as cur:
        rows = await cur.fetchall()
    return [r["cnt"] for r in rows]


# ── Reply queue helpers ──────────────────────────────────────────────────────

async def enqueue_reply(
    db: aiosqlite.Connection, contact_id: int, content: str, send_after: datetime
) -> int:
    async with db.execute(
        """INSERT INTO reply_queue (contact_id, content, send_after, status)
           VALUES (?, ?, ?, 'pending')""",
        (contact_id, content, send_after.isoformat()),
    ) as cur:
        row_id = cur.lastrowid
    await db.commit()
    return row_id


async def get_pending_replies(db: aiosqlite.Connection) -> list[ReplyQueueItem]:
    now = datetime.utcnow().isoformat()
    async with db.execute(
        """SELECT * FROM reply_queue
           WHERE status='pending' AND send_after <= ?
           ORDER BY send_after""",
        (now,),
    ) as cur:
        rows = await cur.fetchall()
    return [ReplyQueueItem(**dict(r)) for r in rows]


async def mark_reply_sent(db: aiosqlite.Connection, reply_id: int):
    await db.execute(
        "UPDATE reply_queue SET status='sent' WHERE id=?", (reply_id,)
    )
    await db.commit()


async def cancel_pending_replies(db: aiosqlite.Connection, contact_id: int):
    await db.execute(
        "UPDATE reply_queue SET status='cancelled' WHERE contact_id=? AND status='pending'",
        (contact_id,),
    )
    await db.commit()


async def get_reply(db: aiosqlite.Connection, reply_id: int) -> Optional[ReplyQueueItem]:
    async with db.execute("SELECT * FROM reply_queue WHERE id=?", (reply_id,)) as cur:
        row = await cur.fetchone()
    return ReplyQueueItem(**dict(row)) if row else None


async def update_reply_content(db: aiosqlite.Connection, reply_id: int, content: str) -> bool:
    """Edit a queued reply's text. Only affects rows still pending. Returns True if updated."""
    async with db.execute(
        "UPDATE reply_queue SET content=? WHERE id=? AND status='pending'",
        (content, reply_id),
    ) as cur:
        changed = cur.rowcount
    await db.commit()
    return changed > 0


async def cancel_reply(db: aiosqlite.Connection, reply_id: int) -> bool:
    """Cancel a single queued reply. Only affects rows still pending. Returns True if cancelled."""
    async with db.execute(
        "UPDATE reply_queue SET status='cancelled' WHERE id=? AND status='pending'",
        (reply_id,),
    ) as cur:
        changed = cur.rowcount
    await db.commit()
    return changed > 0


async def get_recent_activity(db: aiosqlite.Connection, limit: int = 50) -> list[dict]:
    async with db.execute(
        """SELECT m.*, c.display_name
           FROM messages m
           JOIN contacts c ON c.id = m.contact_id
           WHERE m.is_ai_generated = 1
           ORDER BY m.timestamp DESC
           LIMIT ?""",
        (limit,),
    ) as cur:
        rows = await cur.fetchall()
    return [dict(r) for r in rows]
