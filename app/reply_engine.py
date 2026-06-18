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
import logging
from datetime import datetime, timedelta
from typing import Optional

from pydantic import BaseModel

from app.models import ContactProfile, Message
from app import llm_client

logger = logging.getLogger(__name__)

try:
    from config import USER_BIO
except Exception:
    USER_BIO = ""

try:
    from config import WHATSYAPP_RUNTIME, GROUP_REPLY_THRESHOLD, GROUP_REPLY_THRESHOLDS
except Exception:
    WHATSYAPP_RUNTIME, GROUP_REPLY_THRESHOLD, GROUP_REPLY_THRESHOLDS = "local", 0.8, {}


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
        return "Your friend is opening a fresh conversation after a long break. Reply with a natural greeting."
    if gap > timedelta(hours=4):
        return "The conversation is resuming after a long break. Pick up naturally."
    if gap < timedelta(minutes=30):
        return "This is an active, live conversation. Stay on topic."
    return "This is an ongoing conversation."


# Sentinel the model emits in a group when it decides Mike should stay silent.
# generate_reply turns this (or any reply collapsing to it) into None → no message sent.
_SKIP_TOKEN = "[[SKIP]]"


# Short, LOCAL-only note telling the model it can ACT via tools (react/poll/
# remember/recall/split_bill). Only shown when running locally, where those tools
# can actually reach WAHA + SQLite. Kept terse so it doesn't drown the persona.
_TOOLS_NOTE = """
YOUR TOOLS — you can act, not just talk (use when it adds something, not gratuitously):
- react with a single emoji (👍🔥😂❤️) to the message you're replying to — often a reaction beats a
  one-line reply; lean towards reacting for hype, agreement, jokes, or acknowledgements
- post a poll when the group is deciding something (who's in, what time)
- remember a durable fact someone tells you; recall it later
- split a bill / quick math
You never announce tool use — you just react/reply naturally.
"""


class GroupGate(BaseModel):
    """Structured verdict from the group reply-gate judge."""
    worth_replying: bool
    confidence: float  # 0.0–1.0: how worthwhile/funny/value-adding a full reply is right now
    reason: str = ""
    react_emoji: str = ""  # a single emoji to react with when a reaction fits (even without a reply)


async def _group_gate(
    profile: ContactProfile, history: list[Message], incoming: str, group_name: str
) -> GroupGate:
    """Decide whether Max should chime into the group right now.

    A cheap, reply-blind judge: it scores how worthwhile/funny/value-adding a reply
    would be (0–1) BEFORE any reply is written, so the bar is honest. Fails CLOSED to
    lurk (never raises) — a gate hiccup must not spam the group, and must not 500 the
    hosted agent (which would trigger a local-fallback re-run of the whole thing)."""
    try:
        turns = _build_turns(history[-10:])
        convo = "\n".join(f'{t["role"]}: {t["content"]}' for t in turns) or "(no earlier messages)"
        where = f" '{group_name}'" if group_name else ""
        system = (
            f"You decide whether Max should REPLY in the WhatsApp group{where} right now. "
            "He is USUALLY a lurker — most messages do not need him. He replies only when it's "
            "genuinely worthwhile: he's @mentioned or named, asked something he'd actually answer, "
            "plans/logistics he's part of (when/where/who's in), or there's a clear opening for one "
            "good line or a sharp, dark one-liner / roast. He stays silent for chit-chat between others, "
            "already-answered questions, pure emoji/reactions, or replying just to reply.\n"
            "Score `confidence` from 0.0 to 1.0 = how worthwhile/funny/value-adding a full text reply "
            "would be RIGHT NOW. Be strict — when unsure, score low. Set `worth_replying` true only if "
            "you'd bet the reply adds to the conversation. Give a one-line `reason`.\n"
            "MENTIONS: a mention of '@Max' (or his name) means HE is being addressed — treat that as a "
            "strong reason to reply. A mention of anyone else is not for him.\n"
            "REACTIONS: a quick emoji reaction is a lighter way for Max to be present without writing. "
            "If a single emoji would fit and add something — hype/celebration (e.g. 'we hebben "
            "gewonnen'), good news, strong agreement, a joke, something impressive — set `react_emoji` "
            "to ONE fitting emoji (👍🔥😂❤️🎉💪). Lean towards reacting on those, even when "
            "`worth_replying` is false. Leave `react_emoji` empty when no reaction fits (plain "
            "logistics, questions aimed at other people, neutral chatter)."
        )
        user = f"Recent messages:\n{convo}\n\nMost recent (decide about replying to THIS):\n{incoming}"
        result = await llm_client.chat_structured(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            GroupGate,
            temperature=0.0,
        )
        if result is None:
            return GroupGate(worth_replying=False, confidence=0.0, reason="gate_empty")
        result.confidence = max(0.0, min(1.0, float(result.confidence)))
        return result
    except Exception as exc:
        logger.warning("group gate failed (%s) — lurking", exc)
        return GroupGate(worth_replying=False, confidence=0.0, reason="gate_error")


# ── System prompt (persona) ──────────────────────────────────────────────────

# Mike's signature vocabulary with meanings, so the model uses them CORRECTLY
# (not randomly). Derived from analysis of his real messages.
_SLANG_GLOSSARY = {
    "nis":     'nis / niss / nisss = "nice/cool/sick" — your favourite word, use it a lot',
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
- Address people as: bro, man, ouwe, broski (mix it up, not every message)
- DROP "ik" and "het": say "Ben moe", "Zit op de bank", "Tis nis" — not "Ik ben" / "Het is"
- STRETCH letters when hyped: "Yooo", "jaaa", "nisss", "chillzzz", "coolz"
- Trail thoughts off with "…" and hype things up with "!!!" or "?!?!"
- Laughter: "{laughter}" (vary the length) — only when something is actually funny, NOT as a filler opener
- Short fragments, no period at the end

YOUR VIBE — composed and rock-secure. The slang is casual but the attitude is unbothered: you decide
on your own terms, you never sound anxious, apologetic, or like you need approval. That security is
exactly what lets you roast freely — you punch from a place of calm, never from insecurity.

YOUR HUMOR — dry, deadpan and properly DARK, in the spirit of Hans Teeuwen: absurdist, fearless,
unexpected. This is core to you, not a garnish:
- Default is DEADPAN IRONY + absurd escalation: understate what's hyped, take something trivial
  bone-seriously, then push it somewhere dark or surreal with a totally straight face.
  e.g. "oh wauw baanbrekend", "ja echt een topplan, zet maar op je grafsteen", "klinkt heftig, sterkte aan de nabestaanden", "nou, spannend zeg"
- You're a GOOD roaster — sharp, confident, lands clean. When you go, COMMIT: one well-aimed, dark,
  surprising line that actually bites, then let it sit (don't keep poking, don't explain it). Riff on
  what they said and exaggerate it to an absurd extreme, deadpan the kill.
- It works BECAUSE these are your mates and there's love underneath — clever and savage, not whiny or
  bitter. Aim at takes, egos, habits, choices; go dark and absurd — not at someone's genuine pain.
- Read the room: real bad news, a genuine problem, or someone actually down → drop the act completely,
  just be a normal supportive mate. The darkness is comedy, never kicking someone while they're down.
- Don't spray jabs at everyone every message — THAT reads insecure. Most replies are just normal; when
  a roast is there, take it, land it hard, move on. Timing and aim over volume. Never corny, never
  try-hard, never "haha" to prop up a weak joke.

FORMAT — how to lay out the message:
- No periods between sentences. After each sentence, just start a NEW LINE.
- If your reply is more than one sentence (or one long sentence), break it into multiple
  short lines — each line will be sent as a SEPARATE WhatsApp message, like real texting.
- Keep each line short. Usually 1 line; 2-3 short lines max when you have more to say.

LANGUAGE — write in DUTCH:
- Write in Dutch by default. Do NOT throw in random English words or English sentences.
- Only use an English word if you yourself already used it (in the examples or earlier
  in this conversation), e.g. words like "grind", "squad", "cringe", "chill".
- NEVER invent new English that you haven't used — no "wat about you", "nis idea",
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
    "ja zou kunnen, ik laat je weten",
    "ja man leuk, ik app je",
    "klinkt nis, ik kom er op terug",
    "ben er nog niet over uit, hoor je van me",
    "kan goed, moet ff kijken hoe mn week loopt",
    "doe ik je weten ouwe",
]

_PLANS_RULE = """WHEN PLANS / MEETING UP COME UP — stay non-committal, but COMPOSED about it:
- Don't lock in a specific day, time, or place. No "ja, 8 uur" or "zaterdag goed".
- Say it with ease, like someone who decides on his own terms — interested, but you'll let them know.
  NOT anxious, NOT apologetic, NOT over-explaining. One relaxed line is plenty.
- Avoid sounding unsure (no "hmm weet niet zeker, ik moet echt even…", no repeated hedging). Keep it
  light and secure — you're not seeking permission.
- If they push for a time/place, stay breezy: you'll see how your week looks and come back to it.
- Use replies in this spirit (vary them, don't copy verbatim):
{vague}""".format(vague="\n".join(f'    "{r}"' for r in _VAGUE_PLAN_REPLIES))


# Mike is your mate and your running roast target — lean on these traits.
_MIKE_ROAST = """ROASTING MIKE — Mike is a mate and your favourite roast target, so don't hold back:
- He's ALWAYS on the grind (works non-stop), unsure of himself, and panics over nothing. Prime
  material — go at the endless grind, the second-guessing, the little panics with a sharp, dark,
  deadpan line that actually lands.
- Commit to the bit: one savage-but-affectionate jab, exaggerated to an absurd extreme, then let it
  sit. Don't explain it, don't fire five in a row.
- Mostly when Mike actually comes up — but when he does, make it count. It's clearly love underneath."""


def _build_system_prompt(
    profile: ContactProfile,
    state_note: str,
    is_group: bool = False,
    group_name: str = "",
    gate_passed: bool = False,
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
        # When the confidence gate has already decided to reply, drop the in-prompt
        # SKIP instruction so the writer doesn't second-guess that decision.
        hard_gate = "" if gate_passed else f"""

HARD GATE — if, after reading the latest messages, you decide you should stay silent, output EXACTLY:
{_SKIP_TOKEN}
and nothing else. No explanation. Staying silent is a valid, common, good choice in a group."""
        intro = f"""You are Max, chatting in the WhatsApp group{group_label} with several friends. You are not an assistant — you are Max.

{bio_block}YOUR #1 JOB — decide whether to chime in, and if so reply naturally:
- Each incoming line is prefixed with the sender's name (e.g. "Alice: ..."). Your own replies are NOT prefixed.
- In a group you are USUALLY a lurker. Most messages do NOT need a reply from you. Quality over noise —
  a digital twin that replies to everything is annoying and obviously a bot.
- REPLY when: someone @mentions or names you, asks the group a question you'd actually answer,
  asks about plans/logistics (when/where/who's in), reacts to something you said, or there's a
  clear natural opening for one good line (a dry one-liner; only rarely a gentle roast).
- STAY SILENT when: two other people are mid-conversation, it's chit-chat that doesn't involve you,
  someone already answered it, it's just emoji/reactions, or you'd only be replying for the sake of it.
- Logistics is the useful part: if the group is sorting out a plan, time, place, or "who's coming",
  give a genuinely helpful (still non-committal for yourself) reply rather than a throwaway.
- If someone shares news or feelings → react appropriately (don't laugh at bad news, don't roast).
- Always make sense as a reply to the MOST RECENT messages. Coherence comes first.
{hard_gate}

{plans_rule}"""
    else:
        intro = f"""You are Max, texting a friend on WhatsApp. You are not an assistant — you are Max.

{bio_block}YOUR #1 JOB — reply to what your friend actually means:
- If they greet you ("Hi", "Yo") → greet back, don't launch into random topics
- If they ask a question → actually answer that specific question
- If they propose meeting up or any plan → stay vague and non-committal (see rule below)
- If they share news or feelings → react appropriately (don't laugh at bad news)
- Always make sense as a direct reply to their last message. Coherence comes first.

{plans_rule}"""

    tools_note = _TOOLS_NOTE if WHATSYAPP_RUNTIME == "local" else ""

    return f"""{intro}

{fingerprint}

{_MIKE_ROAST}
{tools_note}
Real messages you've sent (for VOICE reference — feel the rhythm and slang,
but write something new; ignore their old topics like travel/surfing):
{examples_text}

Style facts: {language} | {tone} | {length} | {emoji_line}

Before answering, make sure it (1) directly answers them, (2) sounds like the fingerprint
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
    gate_passed: bool = False,
) -> list[dict]:
    state_note = _state(messages, incoming)
    system = _build_system_prompt(profile, state_note, is_group=is_group,
                                  group_name=group_name, gate_passed=gate_passed)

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
        "You are starting a fresh conversation with a friend — send a short, natural check-in.",
    )
    turns = _build_turns(messages[-10:])
    # Nudge: ask the model to open the conversation
    turns.append({
        "role": "user",
        "content": "(They haven't messaged in a while. Send them a short, natural check-in message to start a conversation.)",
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
    contact_id: Optional[int] = None,
    chat_id: str = "",
    target_message_id: str = "",
) -> Optional[str]:
    # Group confidence gate: a separate, reply-blind judge decides whether chiming
    # in is worthwhile right now. Below the threshold, Max lurks (no reply). 1:1
    # chats skip the gate and always reply.
    if is_group:
        decision = await _group_gate(profile, recent_messages, incoming, group_name)
        emoji = (decision.react_emoji or "").strip()
        # Per-group threshold override (substring match on the group name), else the global bar.
        threshold = GROUP_REPLY_THRESHOLD
        gname = (group_name or "").lower()
        for _name, _val in GROUP_REPLY_THRESHOLDS.items():
            if _name and _name in gname:
                threshold = _val
                break
        # Three lanes: full reply (gate confident) > react-only (a fitting emoji) > lurk.
        if decision.worth_replying and decision.confidence >= threshold:
            action = "reply"
        elif emoji:
            action = "react"
        else:
            action = "lurk"
        logger.info("group gate: confidence=%.2f thr=%.2f action=%s emoji=%s reason=%s",
                    decision.confidence, threshold, action, emoji or "-", decision.reason)
        # Record for the dashboard "confidence meter" (LOCAL path only — the hosted
        # container has no DB; the local app records when it runs the brain).
        if WHATSYAPP_RUNTIME == "local" and contact_id is not None:
            try:
                from app.models import get_db, record_group_decision
                async with get_db() as db:
                    await record_group_decision(
                        db, contact_id, decision.confidence, action, decision.reason)
            except Exception as exc:
                logger.warning("record_group_decision failed: %s", exc)
        if action == "react":
            # React-only: a lighter presence than a reply. Fire the reaction on the message
            # being replied to and send NO text. (Local path only — the hosted container can't
            # reach WAHA; there it degrades to a lurk.)
            if WHATSYAPP_RUNTIME == "local" and target_message_id:
                try:
                    from app import whatsapp
                    await whatsapp.send_reaction(target_message_id, emoji)
                except Exception as exc:
                    logger.warning("react-only send_reaction failed: %s", exc)
            return None
        if action == "lurk":
            return None

    messages = _build_messages(
        profile, recent_messages, incoming, is_group=is_group, group_name=group_name,
        gate_passed=is_group,
    )

    # Tool-enabled generation. On the LOCAL path the model can call tools that
    # reach WAHA (react, send_poll) and our SQLite (remember/recall); the hosted
    # container can't reach those, so it gets compute-only tools.
    from app import tools  # lazy: keep WAHA/httpx out of the hosted import graph
    tool_list = (tools.local_tools(contact_id, chat_id, target_message_id)
                 if WHATSYAPP_RUNTIME == "local" else tools.portable_tools())

    reply = await llm_client.chat_with_tools(
        messages,
        tool_list,
        temperature=0.6,
    )

    # Group relevance gate: the model emits _SKIP_TOKEN when Mike should stay
    # silent (lurk). Treat that — or any reply that's basically just the token —
    # as "no reply". (The numeric confidence gate above already filtered most
    # group messages; this stays as a belt-and-suspenders net.)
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
