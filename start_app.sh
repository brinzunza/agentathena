#!/bin/bash

# Run Athena as one process: build the web app if it is missing or out of date,
# then serve it and the API together on http://127.0.0.1:8000 (this machine only).
# For working on the code, use start_backend.sh and start_frontend.sh (or `make dev`) instead.

cd "$(dirname "$0")" || exit 1
PORT="${PORT:-8000}"

if [ ! -f frontend/build/index.html ] || [ -n "$(find frontend/src frontend/public frontend/package.json -newer frontend/build/index.html -print -quit)" ]; then
    echo "building the web app..."
    (cd frontend && { [ -d node_modules ] || npm install; } && npm run build) || exit 1
fi

# Picks the Python to run with (backend/env_check.py decides which are complete; --repair completes backend_env)
source scripts/python.sh

echo "athena is running at http://127.0.0.1:${PORT}"
cd backend || exit 1
exec "$PYTHON" -m uvicorn main:app --host 127.0.0.1 --port "$PORT"
