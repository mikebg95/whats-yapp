#!/bin/bash
set -e

# Ensure data dir exists
mkdir -p data waha-sessions

# Start WAHA in Docker
echo "Starting WAHA..."
docker compose up -d

# Wait a moment for WAHA to come up
sleep 3

# Activate venv if present
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

# Start the Python backend
echo "Starting backend on http://localhost:8000 ..."
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
