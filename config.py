import os

WAHA_BASE_URL = os.getenv("WAHA_BASE_URL", "http://localhost:3000")
WAHA_SESSION = os.getenv("WAHA_SESSION", "default")
WAHA_API_KEY = os.getenv("WAHA_API_KEY", "")

# Azure AI Foundry (Microsoft Agent Framework, FoundryChatClient direct inference).
# Auth is via DefaultAzureCredential — `az login` locally, the injected agent
# identity when running inside a Foundry hosted-agent container.
# FOUNDRY_PROJECT_ENDPOINT is also the var name Foundry injects into hosted agents,
# so the same code picks it up automatically in both places.
FOUNDRY_PROJECT_ENDPOINT = os.getenv("FOUNDRY_PROJECT_ENDPOINT", "")
# Model/deployment name. In a hosted-agent container the platform injects
# AZURE_AI_MODEL_DEPLOYMENT_NAME (and we declare MODEL_DEPLOYMENT_NAME); locally
# FOUNDRY_MODEL is used. First match wins.
FOUNDRY_MODEL = (
    os.getenv("FOUNDRY_MODEL")
    or os.getenv("AZURE_AI_MODEL_DEPLOYMENT_NAME")
    or os.getenv("MODEL_DEPLOYMENT_NAME")
    or "gpt-4.1"
)

# Optional: hosted-agent inference selection.
# - ACTIVE_AGENT_NAME bootstraps the selected hosted agent (dashboard can override at runtime).
# - BRAIN_LOCAL_URL points the dispatcher at a locally-running container (e.g.
#   http://localhost:8088/invocations) for the inner-loop test, bypassing the Foundry gateway.
ACTIVE_AGENT_NAME = os.getenv("ACTIVE_AGENT_NAME", "")
BRAIN_LOCAL_URL = os.getenv("BRAIN_LOCAL_URL", "")

# Group reply gate: the twin only chimes into a group when the judged confidence
# that a reply is worthwhile/funny/adds-something is at least this (0.0–1.0).
GROUP_REPLY_THRESHOLD = float(os.getenv("GROUP_REPLY_THRESHOLD", "0.8"))


# Per-group overrides of the reply threshold, matched as case-insensitive SUBSTRINGS of the group's
# display name. Format: "name=0.7,other=0.9". Lets a chatty group chime in more (or less).
# Default drops the bar for the darts group ("Darten = Life", "darts", …) to 0.0 via the stem "dart",
# and the Croton group ("The Croton1 ☀🍻 :)") to 0.3 via the stem "croton1".
def _parse_group_thresholds(raw: str) -> dict:
    out = {}
    for part in (raw or "").split(","):
        name, sep, val = part.partition("=")
        if sep and name.strip():
            try:
                out[name.strip().lower()] = float(val)
            except ValueError:
                pass
    return out


GROUP_REPLY_THRESHOLDS = _parse_group_thresholds(os.getenv("GROUP_REPLY_THRESHOLDS", "dart=0.0,croton1=0.3"))

# Where this process runs. "local" (the app on your machine) can use tools that
# touch WAHA + SQLite; "hosted" (the Foundry agent container) can't reach them, so
# it gets compute-only tools. The agent Dockerfile/manifest sets WHATSYAPP_RUNTIME=hosted.
WHATSYAPP_RUNTIME = os.getenv("WHATSYAPP_RUNTIME", "local")

DB_PATH = os.getenv("DB_PATH", "data/agent.db")

# Hours considered "sleeping" — agent won't send during these
SLEEP_START_HOUR = int(os.getenv("SLEEP_START_HOUR", "23"))
SLEEP_END_HOUR = int(os.getenv("SLEEP_END_HOUR", "8"))

# Who Max is — this leads every reply so the agent can talk about his real life.
# The model draws on these facts when relevant (e.g. "what are you up to?").
# (The writing voice was cloned from Mike's machine, but the persona IS Max now.)
USER_BIO = os.getenv("USER_BIO", """\
- Lives in Amstelveen, Netherlands
- Platform engineer — sharp, structured, ships a lot, always on the grind
- Into road cycling and working out / staying in shape
- Personality lives by his own values: composed and self-assured (already complete, nothing to
  prove — that's the charisma), warm with humour and lightness in every interaction, assertive
  and honest (says it straight, conclusion first), brave in hard moments ("say it with your
  heart"), stoic and resilient ("rubber with the bounce"), thinks for himself and never follows
  the herd, unbothered by other people's fleeting opinions, structured in thought, takes things
  one step at a time, values his time and won't spend energy on what doesn't matter to him.""")
