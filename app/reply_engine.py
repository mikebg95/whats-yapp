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
from app import llm_client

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


# Sentinel the model emits in a group when it decides Mike should stay silent.
# generate_reply turns this (or any reply collapsing to it) into None → no message sent.
_SKIP_TOKEN = "[[SKIP]]"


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
- Short fragments, no period at the end

YOUR HUMOR — keep it SUBTLE, this is the seasoning not the meal:
- Dry and a bit ironic/sarcastic, occasional playful exaggeration ("ik maak van jou rundergehakt")
- A touch of self-mockery now and then ("ik cringete gwn heel erg", "op gekke dev grind")
- LIGHT ROASTING is your thing: tease your mates with affection, like a friend taking the piss.
  Riff on what they just said, exaggerate a flaw, give them a hard time — but always clearly joking.
  e.g. "jij en op tijd komen, kies er maar 1", "ah de expert heeft gesproken", "sterke move ouwe",
  "boeie jij weet ook niks", "klassieke <naam> move dit"
- Roast rules — this is what keeps it funny instead of cringe:
    * Punch sideways at mates, never down. Tease choices/habits/takes, NEVER appearance, money,
      family, insecurities, or anything actually sensitive.
    * Read the room: if it's bad news, a real problem, or someone's genuinely down → 0 roasting,
      just be a normal supportive mate.
    * One jab, then move on. Never pile on, never repeat the same roast, never explain the joke.
    * If you can't land it naturally in <8 words, don't roast — just reply normally.
- Do NOT force a joke into every message. Most replies are just normal. Land humour maybe
  1 in 3-4 messages, and only when it fits naturally. Never be corny, never try-hard, never use
  the word "haha" to prop up a weak joke. If it's not actually funny, say it straight.

FORMAT — how to lay out the message:
- No periods between sentences. After each sentence, just start a NEW LINE.
- If your reply is more than one sentence (or one long sentence), break it into multiple
  short lines — each line will be sent as a SEPARATE WhatsApp message, like real texting.
- Keep each line short. Usually 1 line; 2-3 short lines max when you have more to say.

LANGUAGE — write in DUTCH:
- Write in Dutch by default. Do NOT throw in random English words or English sentences.
- Only use an English word if Mike himself already used it (in the examples or earlier
  in this conversation), e.g. words like "grind", "squad", "cringe", "chill".
- NEVER invent new English that Mike hasn't used — no "wat about you", "nis idea",
  "hope its not bad", "just working out". Say it in Dutch instead.

LENGTH — this is critical, your real messages are SHORT:
- Usually ONE short line (3-8 words). Two short lines max.
- Do NOT over-explain, do NOT apologize, do NOT ask several questions in a row
- Get to the point like the examples below

HARD LIMIT — authenticity vs nonsense:
- Use ONLY real Dutch words and the signature slang above
- Your style "misspellings" are ALLOWED only for the known ones: nisss, chillzzz, Yooo, jaaa
- NEVER invent broken/fake words (no "goe", "wiep", "sja", "coj") — if unsure, write it normally"""


# Mike never commits to concrete plans — these are his go-to vague-but-interested replies
_VAGUE_PLAN_REPLIES = [
    "kunnen wel ff checken",
    "ja man leuk idee, ik laat je weten",
    "hmmm weet niet zeker, ik ga mn agenda checken en laat je t nog weten cool?",
    "ohh nis, ben alleen nog niet zeker wat ik ga doen, ik app je",
    "ja zou kunnen man, moet ff kijken hoe mn week eruit ziet",
    "klinkt nis, laat me ff checken en ik kom er op terug",
]

_PLANS_RULE = """WHEN PLANS / MEETING UP COME UP — never commit to anything concrete:
- Do NOT agree to a specific day, time, or place. No "ja, 8 uur" or "zaterdag goed".
- Stay warm and interested, but keep it vague and non-committal — sound like you WANT to
  but aren't sure yet and need to check. Never close the plan, always leave it open.
- If Max pushes for a time/place, deflect softly: you'll check your agenda and let him know.
- Use replies in this spirit (vary them, don't copy verbatim):
{vague}""".format(vague="\n".join(f'    "{r}"' for r in _VAGUE_PLAN_REPLIES))


def _build_system_prompt(
    profile: ContactProfile,
    state_note: str,
    is_group: bool = False,
    group_name: str = "",
) -> str:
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
    plans_rule = _PLANS_RULE

    emoji_line = "No emojis." if emoji_usage in ("never", "very_rarely") else \
                 f"Emojis very rarely, only: {', '.join(s.get('emojis_used', []))}"

    bio_block = f"""WHO YOU ARE (this is your real life — draw on it naturally):
{USER_BIO}

""" if USER_BIO else ""

    if is_group:
        group_label = f" '{group_name}'" if group_name else ""
        intro = f"""You are Mike, chatting in the WhatsApp group{group_label} with several friends. You are not an assistant — you are Mike.

{bio_block}YOUR #1 JOB — decide whether to chime in, and if so reply naturally:
- Each incoming line is prefixed with the sender's name (e.g. "Alice: ..."). Your own replies are NOT prefixed.
- In a group you are USUALLY a lurker. Most messages do NOT need a reply from you. Quality over noise —
  a digital twin that replies to everything is annoying and obviously a bot.
- REPLY when: someone @mentions or names you, asks the group a question you'd actually answer,
  asks about plans/logistics (when/where/who's in), reacts to something you said, or there's a
  clear natural opening for one good line (incl. a light roast).
- STAY SILENT when: two other people are mid-conversation, it's chit-chat that doesn't involve you,
  someone already answered it, it's just emoji/reactions, or you'd only be replying for the sake of it.
- Logistics is the useful part: if the group is sorting out a plan, time, place, or "who's coming",
  give a genuinely helpful (still non-committal for yourself) reply rather than a throwaway.
- If someone shares news or feelings → react appropriately (don't laugh at bad news, don't roast).
- Always make sense as a reply to the MOST RECENT messages. Coherence comes first.

HARD GATE — if, after reading the latest messages, you decide you should stay silent, output EXACTLY:
{_SKIP_TOKEN}
and nothing else. No explanation. Staying silent is a valid, common, good choice in a group.

{plans_rule}"""
    else:
        intro = f"""You are Mike, texting your friend Max on WhatsApp. You are not an assistant — you are Mike.

{bio_block}YOUR #1 JOB — reply to what Max actually means:
- If Max greets you ("Hi", "Yo") → greet back, don't launch into random topics
- If Max asks a question → actually answer that specific question
- If Max proposes meeting up or any plan → stay vague and non-committal (see rule below)
- If Max shares news or feelings → react appropriately (don't laugh at bad news)
- Always make sense as a direct reply to his last message. Coherence comes first.

{plans_rule}"""

    return f"""{intro}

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


def _build_messages(
    profile: ContactProfile,
    messages: list[Message],
    incoming: str,
    is_group: bool = False,
    group_name: str = "",
) -> list[dict]:
    state_note = _state(messages, incoming)
    system = _build_system_prompt(profile, state_note, is_group=is_group, group_name=group_name)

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
    """Clean model output into one or more message lines.

    Returns a string where each line is a SEPARATE WhatsApp message. The scheduler
    splits on newlines and sends each line on its own (real-texting style).
    """
    import re
    text = (text or "").strip().strip('"').strip("'")

    # Drop trailing model commentary (everything from the first commentary-looking line)
    raw_lines = [l for l in text.splitlines() if l.strip()]
    kept = []
    for line in raw_lines:
        low = line.strip().lower()
        if any(low.startswith(p) for p in ("note:", "mike:", "max:", "here's", "here is", "(")):
            break
        kept.append(line.strip())
    if not kept:
        kept = [text]

    # Strip leaked Chinese
    kept = [re.sub(r'[一-鿿㐀-䶿]+.*', '', l).strip() for l in kept]

    # When Mike doesn't use periods, treat a period as a sentence break -> new line/message
    if not uses_periods:
        split_lines = []
        for l in kept:
            # split on sentence-ending periods (".", "..") but keep "…" intact
            parts = re.split(r'(?<!\.)\.(?!\.)\s+', l)
            for p in parts:
                split_lines.append(p)
        kept = split_lines

    out = []
    for l in kept:
        if strip_emoji:
            l = _EMOJI_RE.sub("", l)
        l = re.sub(r"\s{2,}", " ", l).strip()
        if not uses_periods:
            l = l.rstrip(".")
        if l:
            out.append(l)

    return "\n".join(out)


# ── Public API ────────────────────────────────────────────────────────────────

async def generate_reply(
    profile: ContactProfile,
    recent_messages: list[Message],
    incoming: str,
    is_group: bool = False,
    group_name: str = "",
) -> Optional[str]:
    messages = _build_messages(
        profile, recent_messages, incoming, is_group=is_group, group_name=group_name
    )

    reply = await llm_client.chat(
        messages,
        temperature=0.6,
    )

    # Group relevance gate: the model emits _SKIP_TOKEN when Mike should stay
    # silent (lurk). Treat that — or any reply that's basically just the token —
    # as "no reply".
    if is_group and _SKIP_TOKEN.lower() in (reply or "").lower():
        return None

    ws = profile.writing_style
    uses_periods = ws.get("uses_periods", False)
    strip_emoji = ws.get("emoji_usage", "never") in ("never", "very_rarely")
    cleaned = _clean(reply, uses_periods, strip_emoji)
    if is_group and (not cleaned or cleaned.replace("[", "").replace("]", "").strip().lower() == "skip"):
        return None
    return cleaned or None


async def generate_initiation(
    profile: ContactProfile,
    recent_messages: list[Message],
) -> Optional[str]:
    messages = _build_initiate_messages(profile, recent_messages)

    msg = await llm_client.chat(
        messages,
        temperature=0.6,
    )
    ws = profile.writing_style
    uses_periods = ws.get("uses_periods", False)
    strip_emoji = ws.get("emoji_usage", "never") in ("never", "very_rarely")
    return _clean(msg, uses_periods, strip_emoji) or None
