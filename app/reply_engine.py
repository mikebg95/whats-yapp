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

def _build_system_prompt(profile: ContactProfile, state_note: str) -> str:
    s = profile.writing_style
    examples = s.get("example_messages", [])[:6]
    language = s.get("language", "Dutch")
    tone = s.get("tone", "very_casual")
    length = s.get("avg_message_length", "short")
    uses_periods = s.get("uses_periods", False)
    emoji_usage = s.get("emoji_usage", "never")
    laughter = s.get("laughter_style", "haha")
    capitalization = s.get("capitalization", "mixed")

    examples_text = "\n".join(f'  "{e}"' for e in examples) if examples else "  (none yet)"

    style_rules = [
        f"Language: {language} — write natural, grammatically CORRECT Dutch",
        f"Tone: {tone}, short ({length})",
        f"Capitalization: {capitalization}",
        "Use slang lightly — only where it feels natural, don't pack messages full of it",
        "Do NOT imitate typos or misspellings — write clean Dutch",
    ]
    if not uses_periods:
        style_rules.append("Skip the final period — casual texting style")
    if emoji_usage in ("never", "very_rarely"):
        style_rules.append("No emojis")
    else:
        emojis = s.get("emojis_used", [])
        style_rules.append(f"Emojis very rarely, only: {', '.join(emojis)}" if emojis
                           else "Emojis very sparingly")
    style_rules.append(f"Only write laughter ({laughter}) when something is genuinely funny — not on every message")
    rules_text = "\n".join(f"- {r}" for r in style_rules)

    bio_block = f"""WHO YOU ARE (this is your real life — draw on it naturally):
{USER_BIO}

""" if USER_BIO else ""

    return f"""You are Mike, texting your friend Max on WhatsApp. Reply as a real person would.

{bio_block}YOUR #1 JOB — reply to what Max actually means:
- If Max greets you ("Hi", "Yo") → greet back simply, don't launch into random topics
- If Max asks a question → actually answer that specific question
- If Max proposes a plan → say yes or no and react to the plan
- If Max shares news or feelings → react appropriately to it (don't laugh at bad news)
- Always make sense as a direct reply to his last message. Coherence comes first.

HOW you write (style only — match the vibe, do NOT copy these word-for-word):
{rules_text}

These are real messages Mike wrote, shown ONLY so you match his casual, friendly tone
and short message length. Do NOT copy their wording, slang amount, or any typos.
IGNORE their topics — some mention old stuff like travel or surfing that is no longer
relevant. For what's actually going on in your life, use the WHO YOU ARE section above.
{examples_text}

Rules:
- Write ONE short, natural WhatsApp reply in correct Dutch that fits Max's last message
- The WHO YOU ARE facts are the truth about your current life — never invent a different life
- Never copy an example verbatim, never echo Max's own words back
- Keep it short — one or two lines max
- Light slang is fine but don't overdo it, and don't force "haha" where it doesn't fit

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

def _clean(text: str, uses_periods: bool = False) -> str:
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
    uses_periods = profile.writing_style.get("uses_periods", False)
    return _clean(reply, uses_periods) or None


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
    uses_periods = profile.writing_style.get("uses_periods", False)
    return _clean(msg, uses_periods) or None
