# whats-yapp reply-brain hosted agent.
# IMPORTANT: build for x86_64 — the Foundry hosted-agent platform rejects ARM images:
#   docker build --platform linux/amd64 -t whatsyapp-brain:v1 -f agent/Dockerfile .
# Build context is the REPO ROOT (we ship the shared app/ brain source).
FROM --platform=linux/amd64 python:3.12-slim

WORKDIR /app

# Install container deps (separate set from the local FastAPI app).
COPY agent/requirements.txt /app/agent/requirements.txt
RUN pip install --no-cache-dir -r /app/agent/requirements.txt

# Shared brain source + the agent entrypoint. No WAHA/dashboard/scheduler/web stack.
COPY config.py /app/config.py
COPY app/ /app/app/
COPY agent/ /app/agent/

# This container can't reach the local WAHA/SQLite, so the reply brain must use
# compute-only tools (portable_tools), never the WAHA/DB tools. See app/tools.py.
ENV WHATSYAPP_RUNTIME=hosted

# Containers serve on 8088 locally; in production the Foundry gateway routes traffic.
EXPOSE 8088

CMD ["python", "-m", "agent.server"]
