"""
Generate WhatsApp replies using the stored persona + recent messages.

Key design: instead of cramming everything into one text blob, we build a
NATIVE multi-turn chat array — system prompt (persona) followed by the real
conversation as alternating user/assistant turns. This is the format chat
models are trained on, so the model tracks the conversation accurately.

Role mapping:
    incoming (Max)  -> "user"
    outgoing (Mike) -> "assistant"
"""
from datetime import datetime, timedelta
from typing import Optional

from app.models import ContactProfile, Message
from app import ollama_client

try:
    from config import USER_BIO
except Exception:
    USER_BIO = ""


# ── Conversation state ───────────────────────────────────────────────────────

_GREETINGS = {"hi", "hey", "hoi", "yo", "hee", "hello", "sup", "hé", "hai", "joh", "bro"}


def _state(messages: list[Message], incoming: str) -> str:
    """Detect the conversation moment from the time gap since the last message."""
    is_greeting = incoming.strip().lower().rstrip("!") in _GREETINGS

    if not messages:
        return "This is the very start of a new conversation."

    try:
        last_ts = messages[-1].timestamp
        last_dt = (
            datetime.fromisoformat(last_ts.replace("Z", "+00:00")).replace(tzinfo=None)
            if isinstance(last_ts, str)
            else datetime.utcfromtimestamp(float(last_ts))
        )
        gap = datetime.utcnow() - last_dt
    except Exception:
        gap = timedelta(minutes=5)

    if is_greeting and gap > timedelta(hours=2):
        return "Max is opening a fresh conversation after a long break. Reply with a natural greeting."
    if gap > timedelta(hours=4):
        return "The conversation is resuming after a long break. Pick up naturally."
    if gap < timedelta(minutes=30):
        return "This is an active, live conversation. Stay on topic."
    return "This is an ongoing conversation."


# ── System prompt (persona) ──────────────────────────────────────────────────

# Mike's signature vocabulary with meanings, so the model uses them CORRECTLY
# (not randomly). Derived from analysis of his real messages.
_SLANG_GLOSSARY = {
    "nis":     'nis / niss / nisss = "nice/cool/sick" — Mike\'s favourite word, use it a lot',
    "niss":    None,   # alias, covered by "nis"
    "gwn":     'gwn = "gewoon"',
    "sws":     'sws = "sowieso"',
    "ff":      'ff = "even"',
    "kk":      'kk = intensifier ("kk lang", "kk nis") = "super/really"',
    "frickin": 'frickin = English intensifier ("frickin nis")',
    "chappen": 'chappen = "eten / iets gaan eten"',
}


def _build_style_fingerprint(profile: ContactProfile) -> str:
    """Build an explicit 'how Mike types' block from his measured style."""
    s = profile.writing_style
    slang = s.get("specific_slang", []) or []
    laughter = s.get("laughter_style", "hahaha")

    # Glossary lines for the slang Mike actually uses (+ always include "nis")
    keys = []
    for k in (["nis"] + [w.lower() for w in slang]):
        if k in _SLANG_GLOSSARY and _SLANG_GLOSSARY[k] and k not in keys:
            keys.append(k)
    glossary_lines = "\n".join(f"    {_SLANG_GLOSSARY[k]}" for k in keys)

    return f"""HOW YOU TYPE — this is your exact texting voice. Write like THIS, it's what makes it you:
- Your signature slang (use it naturally and often, it's core to your voice):
{glossary_lines}
- Address Max as: bro, man, ouwe, broski (mix it up, not every message)
- DROP "ik" and "het": say "Ben moe", "Zit op de bank", "Tis nis" — not "Ik ben" / "Het is"
- STRETCH letters when hyped: "Yooo", "jaaa", "nisss", "chillzzz", "coolz"
- Trail thoughts off with "…" and hype things up with "!!!" or "?!?!"
- Laughter: "{laughter}" (vary the length) — only when something is actually funny, NOT as a filler opener
- Mix in casual English words: chill, squad, grind, down voor, touch base
- Short fragments, no period at the end

LENGTH — this is critical, your real messages are SHORT:
- Usually ONE short line (3-8 words). Two short lines max.
- Do NOT over-explain, do NOT apologize, do NOT ask several questions in a row
- Get to the point like the examples below

HARD LIMIT — authenticity vs nonsense:
- Use ONLY real Dutch words, real English words, and the signature slang above
- Your style "misspellings" are ALLOWED only for the known ones: nisss, chillzzz, Yooo, jaaa
- NEVER invent broken/fake words (no "goe", "wiep", "sja", "coj") — if unsure, write it normally"""


def _build_system_prompt(profile: ContactProfile, state_note: str) -> str:
    s = profile.writing_style
    # Prefer SHORT examples to anchor brevity — long ones make replies ramble
    all_examples = s.get("example_messages", [])
    short_first = sorted(all_examples, key=lambda e: len(e.split()))
    examples = short_first[:7]
    language = s.get("language", "Dutch")
    tone = s.get("tone", "very_casual")
    length = s.get("avg_message_length", "short")
    uses_periods = s.get("uses_periods", False)
    emoji_usage = s.get("emoji_usage", "never")
    laughter = s.get("laughter_style", "haha")
    capitalization = s.get("capitalization", "mixed")

    examples_text = "\n".join(f'  "{e}"' for e in examples) if examples else "  (none yet)"
    fingerprint = _build_style_fingerprint(profile)

    emoji_line = "No emojis." if emoji_usage in ("never", "very_rarely") else \
                 f"Emojis very rarely, only: {', '.join(s.get('emojis_used', []))}"

    bio_block = f"""WHO YOU ARE (this is your real life — draw on it naturally):
{USER_BIO}

""" if USER_BIO else ""

    return f"""You are Mike, texting your friend Max on WhatsApp. You are not an assistant — you are Mike.

{bio_block}YOUR #1 JOB — reply to what Max actually means:
- If Max greets you ("Hi", "Yo") → greet back, don't launch into random topics
- If Max asks a question → actually answer that specific question
- If Max proposes a plan → say yes or no and react to the plan
- If Max shares news or feelings → react appropriately (don't laugh at bad news)
- Always make sense as a direct reply to his last message. Coherence comes first.

{fingerprint}

Real messages Mike has sent (for VOICE reference — feel the rhythm and slang,
but write something new; ignore their old topics like travel/surfing):
{examples_text}

Style facts: {language} | {tone} | {length} | {emoji_line}

Before answering, make sure it (1) directly answers Max, (2) sounds like the fingerprint
(slang + dropped "ik/het" + short), (3) has no fake words and no copied/echoed lines.

Context: {state_note}"""


# ── Conversation history as chat turns ───────────────────────────────────────

def _build_turns(messages: list[Message]) -> list[dict]:
    """Map messages to alternating chat turns, grouping consecutive same-sender
    bursts into a single turn (WhatsApp sends multiple messages in a row).

    Max -> user, Mike -> assistant.
    """
    turns: list[dict] = []
    for m in messages:
        role = "assistant" if m.direction == "outgoing" else "user"
        content = (m.content or "").strip()
        if not content:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n" + content
        else:
            turns.append({"role": role, "content": content})
    return turns


def _build_messages(profile: ContactProfile, messages: list[Message], incoming: str) -> list[dict]:
    state_note = _state(messages, incoming)
    system = _build_system_prompt(profile, state_note)

    # Use the last 14 messages of real history for context
    turns = _build_turns(messages[-14:])

    # The incoming message is the final user turn. If the last history turn was
    # already from Max (user), merge incoming into it so the array stays valid.
    incoming = incoming.strip()
    if turns and turns[-1]["role"] == "user":
        turns[-1]["content"] += "\n" + incoming
    else:
        turns.append({"role": "user", "content": incoming})

    return [{"role": "system", "content": system}, *turns]


# ── Initiation (proactive check-in) ──────────────────────────────────────────

def _build_initiate_messages(profile: ContactProfile, messages: list[Message]) -> list[dict]:
    system = _build_system_prompt(
        profile,
        "You are starting a fresh conversation with Max — send a short, natural check-in.",
    )
    turns = _build_turns(messages[-10:])
    # Nudge: ask the model to open the conversation
    turns.append({
        "role": "user",
        "content": "(Max hasn't messaged in a while. Send him a short, natural check-in message to start a conversation.)",
    })
    return [{"role": "system", "content": system}, *turns]


# ── Cleaning ─────────────────────────────────────────────────────────────────

# Note: deliberately does NOT include U+2026 (…) or dashes — Mike uses "…" a lot
_EMOJI_RE = __import__("re").compile(
    "[\U00002600-\U000027BF\U0001F300-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
    "\U00002190-\U000021FF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D\U000020E3]+",
)


def _clean(text: str, uses_periods: bool = False, strip_emoji: bool = False) -> str:
    import re
    text = (text or "").strip().strip('"').strip("'")
    lines = [l for l in text.splitlines() if l.strip()]
    kept = []
    for line in lines:
        low = line.strip().lower()
        if any(low.startswith(p) for p in ("note:", "mike:", "max:", "here's", "here is", "(")):
            break
        kept.append(line)
    text = " ".join(kept).strip() if kept else text
    text = re.sub(r'[一-鿿㐀-䶿]+.*', '', text).strip()
    if strip_emoji:
        text = _EMOJI_RE.sub("", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
    if not uses_periods:
        text = text.rstrip(".")
    return text


# ── Public API ────────────────────────────────────────────────────────────────

async def generate_reply(
    profile: ContactProfile,
    recent_messages: list[Message],
    incoming: str,
) -> Optional[str]:
    messages = _build_messages(profile, recent_messages, incoming)

    reply = await ollama_client.chat(
        messages,
        temperature=0.6,
        num_ctx=4096,
    )
    ws = profile.writing_style
    uses_periods = ws.get("uses_periods", False)
    strip_emoji = ws.get("emoji_usage", "never") in ("never", "very_rarely")
    return _clean(reply, uses_periods, strip_emoji) or None


async def generate_initiation(
    profile: ContactProfile,
    recent_messages: list[Message],
) -> Optional[str]:
    messages = _build_initiate_messages(profile, recent_messages)

    msg = await ollama_client.chat(
        messages,
        temperature=0.6,
        num_ctx=4096,
    )
    ws = profile.writing_style
    uses_periods = ws.get("uses_periods", False)
    strip_emoji = ws.get("emoji_usage", "never") in ("never", "very_rarely")
    return _clean(msg, uses_periods, strip_emoji) or None
