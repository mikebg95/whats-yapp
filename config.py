import os

WAHA_BASE_URL = os.getenv("WAHA_BASE_URL", "http://localhost:3000")
WAHA_SESSION = os.getenv("WAHA_SESSION", "default")
WAHA_API_KEY = os.getenv("WAHA_API_KEY", "")

# Azure AI Foundry (Microsoft Agent Framework, FoundryChatClient direct inference).
# Auth is via `az login` (AzureCliCredential) — no key stored here.
FOUNDRY_PROJECT_ENDPOINT = os.getenv("FOUNDRY_PROJECT_ENDPOINT", "")
FOUNDRY_MODEL = os.getenv("FOUNDRY_MODEL", "gpt-4.1")  # Foundry deployment name

DB_PATH = os.getenv("DB_PATH", "data/agent.db")

# Hours considered "sleeping" — agent won't send during these
SLEEP_START_HOUR = int(os.getenv("SLEEP_START_HOUR", "23"))
SLEEP_END_HOUR = int(os.getenv("SLEEP_END_HOUR", "8"))

# Who Mike is — this leads every reply so the agent can talk about his real life.
# The model draws on these facts when relevant (e.g. "what are you up to?").
USER_BIO = os.getenv("USER_BIO", """\
- 30 years old, lives in Amsterdam, Netherlands
- Software developer — works a lot, always "on the grind"
- Trains hard: kickboxing, boxing, into martial arts, stays in shape and works out
- Has a Brazilian girlfriend
- Likes chilling, watching movies, and good food""")
