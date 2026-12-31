# Working on Athena

```bash
make setup      # once
make dev        # both servers, reloading as you edit: open http://localhost:3000
make check      # lint, tests and build: what CI runs
```

No key or model is needed to run the tests: they use a temporary chats folder and scripted models, and can't reach your `.env` or your chats. To try things in the app itself without a key, use Ollama.

## How a question is answered

1. `frontend/src/App.js` posts it to `/chats/{id}/qa/chat/stream` (`backend/main.py`).
2. `app/turns.py` saves the question and an empty reply, and keeps the reply up to date from the same events the browser gets.
3. `app/agent.py` loops: the model answers, or asks for tools (`app/agent_tools.py`), whose results go back to it. Searches go through `app/retrieval.py`.
4. Each event goes out as a line of server-sent events; `frontend/src/conversation.js` folds it into what is on the screen.

Everything about a chat is a plain file in `backend/chats/<id>/`: `messages.json`, `context.json` (the model's memory), `config.json` (settings), `files/` (documents as Markdown) and `chroma_db/` (their index). Change them only through `app/chat_manager.py`, which locks and writes whole files at a time.

## Things that go together

Tests fail when most of these fall out of step, and say what is missing.

| When you change | Also change |
|---|---|
| a setting | only `app/settings_schema.py`: the screen, validation and defaults are drawn from it |
| a prompt or a tool's description | the snapshot: `UPDATE_PROMPT_SNAPSHOT=1 python3 -m pytest tests/test_prompt_snapshot.py` |
| an import of a new package | `backend/requirements.txt` and the two lists in `backend/env_check.py` |
| an event of the reply stream | `TurnRecorder` in `app/turns.py` **and** `applyEvent` in `frontend/src/conversation.js` |
| the states of an upload, a step or a research job | `uploadStatus.js`, `steps.js` or `researchStatus.js` in `frontend/src` |

## Conventions

- Logic that can be a plain function lives outside components and endpoints, with tests beside it (`frontend/src/*.test.js`, `tests/test_*.py`). A bug fix comes with a test that fails without it.
- Log with `logging`, never `print`; `app/logging_setup.py` masks secrets. Don't log document or message text that isn't needed.
- Module names in `app/` sit on the import path next to installed packages, so avoid generic ones (a module called `pricing` was once shadowed by someone else's).
- Anything shaped like a key in a test is written in pieces (`"sk-" + "..."`) so secret scanners stay quiet.
- Never commit `.env` or `backend/chats/`.
