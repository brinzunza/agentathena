#!/bin/bash

# The API for development: restarts by itself when a file in backend/ or app/ changes.
# Listens on this machine only. Set LOG_LEVEL=DEBUG to see more, PORT to use another port.

cd "$(dirname "$0")" || exit 1
source scripts/python.sh

cd backend || exit 1
exec "$PYTHON" -m uvicorn main:app --host 127.0.0.1 --port "${PORT:-8000}" --reload --reload-dir . --reload-dir ../app
