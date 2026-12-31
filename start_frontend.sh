#!/bin/bash

# The web app for development, on http://localhost:3000: reloads by itself when a file in frontend/src changes.
# It talks to the API on port 8000 (start_backend.sh).

cd "$(dirname "$0")/frontend" || exit 1
[ -d node_modules ] || npm install
exec npm start
