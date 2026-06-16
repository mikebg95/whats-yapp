"""Manual smoke test for the Foundry inference swap.

Runs the REAL prompt-building + GPT-4.1 call path (reply_engine + llm_client)
without needing WAHA or a real WhatsApp message. Requires:
  - `az login`  (and `az account set --subscription <id>` if you have several)
  - FOUNDRY_PROJECT_ENDPOINT set in .env, with a gpt-4.1 deployment in the project

Run:  python test_foundry.py
"""
import asyncio

from dotenv import load_dotenv
load_dotenv()

from app import llm_client, reply_engine
from app.models import ContactProfile, Message


def fake_profile() -> ContactProfile:
    return ContactProfile(
        contact_id=1,
        relationship_type="friendship",
        writing_style={
            "uses_periods": False,
            "emoji_usage": "never",
            "emojis_used": [],
            "avg_message_length": "short (5-10 words)",
            "capitalization": "mostly_lowercase",
            "language": "Dutch",
            "tone": "very_casual",
            "laughter_style": "hahaha",
            "greeting_style": "Yo",
            "specific_slang": ["gwn", "sws", "ff"],
            "example_messages": [
                "yo man alles goed",
                "ja gwn aan het werk",
                "nisss",
                "haha kk random",
                "ff checken en ik laat je weten",
            ],
        },
        topics=[],
        user_avg_response_delay_min=30.0,
        notes="close mate",
        analyzed_at="2026-01-01T00:00:00",
    )


def msg(i, direction, content):
    return Message(id=i, contact_id=1, direction=direction, content=content,
                   timestamp="2026-06-16T12:00:00", is_ai_generated=False)


async def main():
    print("0) raw client check ...")
    out = await llm_client.chat(
        [{"role": "user", "content": "Zeg kort hallo in het Nederlands"}],
        temperature=0.6,
    )
    print("   ->", repr(out), "\n")

    profile = fake_profile()

    print("1) 1:1 reply ...")
    history = [msg(1, "incoming", "yo"), msg(2, "outgoing", "yoo man")]
    reply = await reply_engine.generate_reply(profile, history, "alles goed? wat doe je")
    print("   ->", repr(reply), "\n")

    print("2) group reply (should usually answer a direct question) ...")
    g_history = [
        msg(3, "incoming", "Alice: jongens wie is er zaterdag bij de training"),
        msg(4, "incoming", "Bob: ik ben er"),
    ]
    g_reply = await reply_engine.generate_reply(
        profile, g_history, "Alice: Mike jij ook?",
        is_group=True, group_name="Kickbox Crew",
    )
    print("   ->", repr(g_reply), "(None = stayed silent / lurked)\n")

    print("3) group SKIP gate (two others chatting, not about Mike) ...")
    s_reply = await reply_engine.generate_reply(
        profile, g_history, "Bob: top, tot zaterdag dan Alice",
        is_group=True, group_name="Kickbox Crew",
    )
    print("   ->", repr(s_reply), "(None = correctly stayed silent)")


if __name__ == "__main__":
    asyncio.run(main())
