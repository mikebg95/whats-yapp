"""
One-time persona analysis: measure Mike's writing style from his real outgoing messages.
Deterministic code handles all countable facts (punctuation, emoji, length).
LLM only picks the best style examples and describes tone/relationship.
"""
import re
import json
import logging
import aiosqlite
from datetime import datetime
from collections import Counter

from app.models import ContactProfile, Message, save_profile
from app import ollama_client

logger = logging.getLogger(__name__)

# ── Deterministic measurements ──────────────────────────────────────────────

_EMOJI_RE = re.compile(
    "[\U00002600-\U000027BF\U0001F300-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF]+",
    flags=re.UNICODE,
)


def _measure_style(msgs: list[str]) -> dict:
    """Measure observable style facts from messages. No LLM needed for these."""
    if not msgs:
        return {}

    # Periods
    msgs_with_period = sum(1 for m in msgs if "." in m)
    period_ratio = msgs_with_period / len(msgs)
    uses_periods = period_ratio > 0.15  # <15% = effectively never

    # Emojis
    msgs_with_emoji = sum(1 for m in msgs if _EMOJI_RE.search(m))
    emoji_ratio = msgs_with_emoji / len(msgs)
    if emoji_ratio == 0:
        emoji_usage = "never"
    elif emoji_ratio < 0.05:
        emoji_usage = "very_rarely"
    elif emoji_ratio < 0.15:
        emoji_usage = "rarely"
    elif emoji_ratio < 0.40:
        emoji_usage = "sometimes"
    else:
        emoji_usage = "often"

    all_emojis = []
    for m in msgs:
        all_emojis.extend(_EMOJI_RE.findall(m))
    unique_emojis = list(dict.fromkeys(all_emojis))[:6]

    # Message length
    lengths = [len(m.split()) for m in msgs]
    avg_words = sum(lengths) / len(lengths)
    if avg_words < 4:
        length_label = "very_short (1-4 words)"
    elif avg_words < 10:
        length_label = "short (5-10 words)"
    elif avg_words < 20:
        length_label = "medium (10-20 words)"
    else:
        length_label = "long (20+ words)"

    # Capitalization
    lowercase_count = sum(1 for m in msgs if m and m[0].islower())
    cap_ratio = lowercase_count / len(msgs)
    if cap_ratio > 0.7:
        capitalization = "mostly_lowercase"
    elif cap_ratio < 0.3:
        capitalization = "mostly_capitalized"
    else:
        capitalization = "mixed"

    return {
        "uses_periods": uses_periods,
        "period_ratio": round(period_ratio, 2),
        "emoji_usage": emoji_usage,
        "emojis_used": unique_emojis,
        "avg_message_length": length_label,
        "avg_words": round(avg_words, 1),
        "capitalization": capitalization,
    }


def _select_examples(msgs: list[str], n: int = 10) -> list[str]:
    """
    Pick N diverse, representative short messages that show writing style.
    Avoid very long messages, very short single words, and duplicates.
    Prefer messages that reveal personality/slang/energy.
    """
    # Filter: 2–20 words, not just a single word or URL
    candidates = [
        m for m in msgs
        if 2 <= len(m.split()) <= 20
        and "http" not in m
        and len(m.strip()) > 3
    ]
    if not candidates:
        candidates = msgs

    # Deduplicate and spread across the sample (not just most recent)
    seen = set()
    unique = []
    for m in candidates:
        key = m.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(m)

    # Sample evenly across the full range to capture different moods
    if len(unique) <= n:
        return unique
    step = len(unique) // n
    return [unique[i * step] for i in range(n)]


# ── LLM analysis ────────────────────────────────────────────────────────────

_EXAMPLE_SELECTION_PROMPT = """\
Below are real WhatsApp messages sent by Mike. Your job is to select the 8 messages \
that best reveal his unique writing style, slang, tone, and personality.

Choose messages that:
- Show his actual slang and abbreviations in natural context
- Are varied (greetings, reactions, jokes, opinions, plans)
- Feel the most "Mike" — his energy, humour, directness
- Are short to medium length (1–15 words ideal)

Do NOT choose:
- Messages that are just a single emoji
- Messages that contain URLs
- Very long explanatory messages
- Duplicate or near-duplicate messages

Mike's messages:
{messages}

Return a JSON object with exactly one field:
{{"examples": ["message1", "message2", ..., "message8"]}}

Pick the 8 best ones. Exact quotes only."""


_TONE_PROMPT = """\
Read these WhatsApp messages from Mike to a friend.

{messages}

Return a JSON object:
{{
  "relationship_type": one of ["romantic","casual_romantic","friendship","family","colleague","acquaintance"],
  "tone": one of ["very_casual","casual","neutral","formal"],
  "language": primary language, e.g. "Dutch with English slang",
  "laughter_style": how Mike writes laughter, e.g. "hahaha" or "haha" or "lol",
  "greeting_style": how Mike typically opens a conversation, e.g. "Yo" or "jumps straight in",
  "relationship_notes": one sentence describing the vibe between Mike and this person
}}"""


def _split(messages: list[Message]) -> tuple[list[str], list[str]]:
    outgoing = [m.content for m in messages if m.direction == "outgoing" and not m.is_ai_generated]
    incoming = [m.content for m in messages if m.direction == "incoming"]
    return outgoing, incoming


async def analyze_and_save_profile(
    db: aiosqlite.Connection,
    contact_id: int,
    messages: list[Message],
    user_phone: str = "",
) -> ContactProfile:
    outgoing, incoming = _split(messages)

    if not outgoing:
        logger.warning("No outgoing messages for contact %s — using default profile", contact_id)
        profile = _default_profile(contact_id)
        await save_profile(db, profile)
        return profile

    sample = outgoing[-100:]  # last 100 real outgoing messages

    # Step 1: Deterministic measurement (fast, accurate)
    measured = _measure_style(sample)
    logger.info(
        "Measured style for contact %s: %s",
        contact_id,
        {k: v for k, v in measured.items() if k != "emojis_used"},
    )

    # Step 2: LLM picks best style examples
    candidates = _select_examples(sample, n=30)
    example_text = "\n".join(f'"{m}"' for m in candidates)

    try:
        ex_result = await ollama_client.chat_json(
            [
                {
                    "role": "system",
                    "content": "You are a writing style analyst. Output only valid JSON.",
                },
                {"role": "user", "content": _EXAMPLE_SELECTION_PROMPT.format(messages=example_text)},
            ],
            temperature=0.3,
        )
        examples = ex_result.get("examples", candidates[:8])
    except Exception as e:
        logger.error("Example selection failed: %s", e)
        examples = candidates[:8]

    # Step 3: LLM judges tone and relationship (qualitative only)
    short_sample = "\n".join(f'"{m}"' for m in sample[-40:])
    try:
        tone_result = await ollama_client.chat_json(
            [
                {
                    "role": "system",
                    "content": "You are a writing style analyst. Output only valid JSON.",
                },
                {"role": "user", "content": _TONE_PROMPT.format(messages=short_sample)},
            ],
            temperature=0.3,
        )
    except Exception as e:
        logger.error("Tone analysis failed: %s", e)
        tone_result = {}

    profile = ContactProfile(
        contact_id=contact_id,
        relationship_type=tone_result.get("relationship_type", "friendship"),
        writing_style={
            # Deterministic measurements — these are exact, not LLM guesses
            "uses_periods":       measured["uses_periods"],
            "emoji_usage":        measured["emoji_usage"],
            "emojis_used":        measured["emojis_used"],
            "avg_message_length": measured["avg_message_length"],
            "capitalization":     measured["capitalization"],
            # LLM qualitative observations
            "language":           tone_result.get("language", "Dutch"),
            "tone":               tone_result.get("tone", "very_casual"),
            "laughter_style":     tone_result.get("laughter_style", "haha"),
            "greeting_style":     tone_result.get("greeting_style", "jumps straight in"),
            # Curated real examples — the model will learn style from these
            "example_messages":   examples,
        },
        topics=[],
        user_avg_response_delay_min=30.0,
        notes=tone_result.get("relationship_notes", ""),
        analyzed_at=datetime.utcnow().isoformat(),
    )
    await save_profile(db, profile)
    logger.info(
        "Profile saved for contact %s: %s, %s, periods=%s, emoji=%s",
        contact_id,
        profile.relationship_type,
        measured["avg_message_length"],
        measured["uses_periods"],
        measured["emoji_usage"],
    )
    return profile


def _default_profile(contact_id: int) -> ContactProfile:
    return ContactProfile(
        contact_id=contact_id,
        relationship_type="friendship",
        writing_style={
            "uses_periods": False,
            "emoji_usage": "very_rarely",
            "emojis_used": [],
            "avg_message_length": "short (5-10 words)",
            "capitalization": "mostly_lowercase",
            "language": "Dutch",
            "tone": "very_casual",
            "laughter_style": "haha",
            "greeting_style": "jumps straight in",
            "example_messages": [],
        },
        topics=[],
        user_avg_response_delay_min=30.0,
        notes="",
        analyzed_at=datetime.utcnow().isoformat(),
    )
