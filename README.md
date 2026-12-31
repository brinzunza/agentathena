<div style="margin-bottom: 20px;">
  <img src="athena.jpg" alt="athena" width="100%" style="display: block;"/>
</div>

# Athena

A document-grounded AI agent. Upload PDFs, ask questions about them, and let the assistant search your documents and the web, do math, run Python, and research a topic in the background. It runs on OpenAI, Claude, or a local model through Ollama, so it can work with no API key and nothing leaving your machine.

## What it does

- **Chats with their own documents.** Each chat has its own set of PDFs. A new chat can start empty or copy another chat's documents.
- **Resumable uploads.** PDFs are sent in chunks and the progress bar counts bytes the server has confirmed. If the connection drops, the upload retries and then offers a resume button; if you close the tab, choosing the same file again continues from where it stopped, even after a backend restart. Files can be up to 200 MB. **Pause, resume or cancel** works at any point, also while a document is being converted and indexed: it stops after the current step, the chat stays usable, and resuming doesn't repeat what was done. (A paused upload is remembered until the backend restarts.)
- **Cited answers.** Passages from your documents are highlighted in the reply, and the source chips open the document with the passage that matched marked strongly inside the larger section the model read, which is lightly shaded.
- **An agent, not a fixed pipeline.** For each message the model decides what it needs and the steps show up in the chat:
  - search, read and list your documents
  - search the web (including the text of the top pages) and read a web page
  - exact arithmetic, and today's date
  - run Python for analysis and coding
  - manage its own memory, only when you ask it to
- **Branches.** Fork a chat to follow a side question without touching the main one. A branch starts with a snapshot of the chat's messages, memory and documents (so it keeps working if the original is deleted), nests under it in the sidebar, and can be branched again. Merge it back by picking answers, adding a summary, or replacing the main chat. Documents added in a branch stay in the branch.
- **Small documents are read whole.** If you say "this project" or "my homework" and what you uploaded is short (about 9,000 characters or less), it is handed to the model directly instead of searched.
- **Code runs with your permission.** Three modes per chat: *safe* (never runs code), *ask first* (shows the code and waits, the default) and *bypass*. Each prompt also offers **allow for this chat**, which stops the questions for that kind of action until you restart or change the mode, and every step that ran without asking says why (in the step list and the terminal). *Bypass* has a floor: code that reaches for private keys, deletes whole folders, changes system settings or starts other programs is still put to you (marked as such, and never remembered), and a few things (wiping your home folder or a disk) are refused whatever anyone answers. These checks read the code's text; they catch accidents and a steered model, not a determined program.
- **Saving files for you.** Ask it to put code it just showed you into a folder, such as one on your Desktop, and it saves that code block by path, without retyping it. You approve each save (the prompt shows the path and the whole file, and says if it would replace an existing file). It only writes inside your home folder, never into hidden folders or `~/Library`, and never over an existing file unless you say so. Inside the code sandbox `~` is the chat's private workspace, so files meant for you go to full paths.
- **Cut-off replies are recovered.** The reply limit is 4096 tokens. A reply that hits it is continued automatically (up to three times, with the answer so far given back to the model and any repeated words trimmed), and a tool call that was cut off is asked for again with twice the room. Only if that still isn't enough does the reply say it was cut off, and the save tool refuses an unfinished code block instead of saving half a file.
- **The server keeps the conversation.** Your question and the reply are saved by the backend as they stream, not by the browser afterwards, so closing the tab or losing the connection mid-reply keeps what was written (marked as stopped), and a second tab or a merge can't be overwritten by a stale copy.
- **Provider errors are sorted by cause.** A busy or rate-limited service, a timeout or a dropped connection is retried with a short wait before you see anything; a wrong key, no credits, a missing model or a conversation too long for the model is shown with what to do. Setting `LLM_FALLBACK` (see Configuration) lets another provider answer when the chosen one is unusable.
- **Chats name themselves.** Leave the name blank when creating a chat and it is called "new chat" until its first reply, then given a short title written from that exchange. Search runs on a full-text index (`backend/chats/.search.db`, rebuilt by itself if deleted).
- **Memory you control.** The context the model sees is stored per chat, editable, and sized by a token budget. Edit it from the context screen or with slash commands.
- **Background research.** `/research <topic>` plans sub-questions, investigates each with your documents and the web, and writes a report you can download as Markdown. It keeps running if you leave the chat.
- **Code stays out of the way.** Code in a reply isn't shown as it is written: a small sign says *Building…* (cells laying down one by one, with a live line count) and turns to *Built* when the block is done. Afterwards a short snippet reads as normal and a long block folds behind *show code*; the code a step ran folds the same way (an approval prompt always shows it in full, since you're deciding on it). At the end of the reply, every file it created, edited or deleted is listed with its line counts, and a click shows the diff. The list covers files saved with `save_code`, files code writes into the chat's workspace, and files code writes to a place in your home folder that it spells out as text (such as `/Users/you/Desktop/app.py`); a path the code builds while it runs can't be seen, so it may be missing from the list. Nothing is listed that didn't change. Diffs are saved with the reply, and long ones (or files that aren't text) are listed without one.
- **Tunable, down to the details.** The **settings** screen (sidebar) is drawn from one schema (`app/settings_schema.py`) and holds about 55 settings per chat in six groups, each with its range, unit, help text and the name of the setting it is stored under. A dot marks anything not at its default and resets it; a filter finds a setting by any word; settings that don't apply to the chosen provider or method say why. **Use for new chats** saves the current settings as what new chats start with, and settings export to and import from a JSON file. See *Tuning* below.
- **See what a reply did.** Under each agent reply a *trace* line says which model answered, how many model calls, tool calls and searches it took, tokens where the provider reports them, and the time. Open it for the sampling that was actually sent, each model call and tool call with its duration and size, every search with its candidates (vector and keyword scores, what was dropped and why) and the settings that weren't at their defaults. Traces carry sizes and scores, never the text of a prompt or an answer.
- **A panel beside the chat.** The chat card has a panel on its right, on the same paper, about the open chat: the documents in its database (with chunk counts), a graphic of the model's memory (how much of the token budget is used, and a cell for each exchange showing whether it is still sent to the model or has been left out), the agent's model, code permission and tools, and the chat's branches. Each part links to the screen that edits it. `details` in the sidebar (or the × on the panel) hides it, and it is hidden on its own when the window is under about 1180 px wide.
- **Terminal.** A read-only console under the chat (`terminal` in the sidebar, or ctrl + `) that logs what the agent does as it does it: each tool call, the Python it ran, and what came back. It runs nothing itself.
- **Chat niceties.** Markdown rendering (tables, code, lists), copy, regenerate and edit-last-message, stop, and chat history that survives a reload.
- **Light and dark themes.** A grainy charcoal page (or pale grey in light) with one paper card for the chat, plain type with a single serif word, and scribbles around the numbers. Blue marks what's interactive and green marks text that comes from your documents. It follows your system until you press the sun/moon button, and then remembers your choice. Motion is switched off if your system asks for reduced motion.
- **Three providers.** OpenAI, Claude (Anthropic) and Ollama, switchable in the app without losing your keys. Installed Ollama models can be picked from a dropdown. Ollama isn't started with the app, so if it isn't running the **ai provider** screen shows a **run ollama** button that starts it (the Mac app if installed, otherwise `ollama serve`) and waits until it answers.

## Slash commands

| Command | What it does |
|---|---|
| `/context` | Open the context screen: view, delete and tune what the model remembers |
| `/compact [focus]` | Summarize the whole context; an optional focus says what to keep detail on |
| `/forget <topic>` | Remove everything in the context that mentions a topic |
| `/context keep only info on <topic>` | The reverse: drop everything unrelated to a topic |
| `/context clear` | Empty the context |
| `/research <topic>` | Start a background research report |
| `/branch [name]` | Fork this chat into a branch |
| `/merge` | Merge the open branch into the chat it came from |

## How it works

**Ingestion.** PDFs are converted to Markdown, with images described by a vision model (`gemma3:4b` through Ollama unless `OLLAMA_VISION_MODEL` says otherwise; only needed for PDFs that contain images). The text is split into chunks and each chunk is prefixed with a short AI-generated summary of where it sits in the document (contextual retrieval). Chunks are embedded locally with Nomic and stored in a per-chat Chroma database. Embeddings always run locally, whichever chat provider you use.

**Small chunks to find, bigger sections to read.** The search matches small chunks (1200 characters by default; chunking is a setting), so a question about one clause finds that clause. The model is then given the larger section of the document each hit sits in (about 3000 characters, split at headings and paragraphs, at most 9000 in all), so it can see which part of the document a passage is from and what surrounds it. Hits in the same section are shown once. Sections aren't stored: each chunk already records where it starts in the document's Markdown file, so the section is worked out from that file when you ask, which means chats indexed earlier get it with nothing re-embedded. The answer still cites and highlights the small chunk that matched. If the document can't be read or has changed since it was indexed, the model gets the chunk alone. The sizes are settings (*retrieval*, *chunking*); the defaults are the ones above.

**Answering.** Each message runs a tool-calling loop (`app/agent.py`): the model either answers or asks for tools, the results go back to it, and this repeats up to a step limit you can set. If the model can't call tools, or you turn the agent off, a classic flow takes over: retrieve, drop chunks that aren't relevant to the question, then answer.

**Small local models.** Models around 3B parameters are unreliable at choosing tools, so the code guards against the common mistakes: no tools for small talk, no code unless the message is about code, documents before the web, and a retry when a tool call comes back as broken JSON. A larger model such as `llama3.1:8b` follows instructions noticeably better but answers more slowly.

## Tuning

Every setting is per chat; a new chat copies the saved defaults (or the built-in ones). Changes to cheap settings save as you make them. The ones that mean re-indexing, and (while *try changes without saving* is on) the retrieval ones, wait for **apply**.

| Group | What you can set |
|---|---|
| **model** | Provider and model for this chat, a cheaper *utility model* for housekeeping (titles, compaction, query rewriting, reranking, grading), temperature, top-p, max output tokens, context window (Ollama), seed, stop sequences, and extra instructions added to the system prompt. Only what a provider accepts is sent to it: Claude's current models take none of temperature, top-p, seed or stop, and the screen says so. *The prompt* shows the exact system prompt and tool descriptions the next reply starts from. |
| **retrieval** | Method: *similarity*, *MMR* (varied results), *keyword* (BM25) or *hybrid* (meaning and keywords fused by rank, with a weight and the RRF constant). Passages kept and candidate pool, a minimum score, query rewriting, multi-query or HyDE, LLM reranking, restricting to named documents, a per-document cap, dropping near-duplicates. What the model reads: the matched chunk alone, its section, its neighbouring chunks or the whole document, with size and character limits, ordering and the location header. Every search stage fails soft: if a model call fails the search carries on without it and the trace says so. |
| **chunking** | Chunk size and overlap, the splitter (paragraphs, or Markdown headings first) and whether each chunk gets a model-written summary line (one model call per chunk). These apply when documents are indexed, so the *index* panel compares what each document was built with against the settings and **rebuild the index** re-chunks and re-embeds from the stored Markdown. The new index is built beside the old one and swapped in only when complete. |
| **tools** | Switch any tool off (the model isn't told it exists), set the web tools' result counts and page sizes, the code timeout and output limit, how much of a document one read returns, and when a small document is read whole. Each code tool can be set to *ask* (even in bypass), *allow* (no prompt, except for risky code) or *deny*, over the chat's permission mode. |
| **context**, **agent** | The memory budget, auto-compaction, the agent on or off, code permission and the step limit. |

**Try a search** (retrieval tab) runs a query with the settings as they are, or with unsaved changes next to the saved ones, and shows what the model would be given, without asking a question. The same engine answers questions, so what you see is what the agent gets (`POST /chats/{id}/retrieval/preview`).

## Experiments

*experiments* (sidebar) measures the agent instead of guessing. It runs your real agent, headless and on throwaway state, so nothing is written to the chat, code never runs, and web search is off unless you allow it.

1. **Questions.** A small set per chat, each with rules for a good answer: phrases it must or mustn't include, documents it must cite, tools it must or mustn't call, a pattern, a step limit. A rule gives the same verdict every time. A rubric, graded 0 to 1 by a model, is there for what a rule can't say, and is the noisier of the two. *Add the questions asked in this chat* starts the set from your history.
2. **Experiment.** Pick settings to try (presets for retrieval, search extras, which model answers and agent limits, or any setting that doesn't need re-indexing). *Compare* runs the chat as it is next to each value, one change at a time. *Tune* goes through the settings in turn and keeps a change only when it is a clear win. Each run is scored `success − λ·dollars per question − μ·seconds per question` (λ = 10, μ = 0.01 by default, spelled out in words on the screen).
3. **Plan first.** *Check the plan* shows how many runs, which models, whether they're priced, and that questions go to your provider. Nothing is asked of a model until you confirm. Set a dollar or run limit and it stops there; it runs in the background and can be stopped.
4. **Results.** Success rate, cost and time per question, tool calls, the score, and a verdict against the baseline: a difference counts only when it is more than two standard errors over at least three paired runs, otherwise it says *within noise*. ◆ marks settings nothing else beats on success, cost and time together. Click any cell to read the answer and each check. *Use* puts a variant's settings on the chat.
5. **Monitor.** How the agent has been doing in ordinary use, from the traces saved with replies (time, tokens, cost per model; tool calls and failure rates; searches). It asks no model anything.

Cost is the answer model's tokens at the published price (`app/model_prices.py`, dated; override or add models in `chats/_prices.json` through the screen). A cloud model with no known price shows no cost rather than zero, and Ollama models are free. Experiments live in `<chat>/experiments/`, questions in `<chat>/evals.json`. The API is in `backend/runtime_routes.py`.

## Requirements

- Python 3.10+
- Node.js 18+
- One of:
  - an OpenAI API key, or an Anthropic (Claude) API key
  - [Ollama](https://ollama.com) running locally (free and private)

## Quick start

### 1. Pick a model provider

**Ollama (local).** Start Ollama and pull a chat model:
```bash
ollama pull llama3.1:8b      # recommended; llama3.2 is smaller and faster but less reliable with tools
```
No `.env` is needed. Athena uses Ollama when no API key is set.

**OpenAI or Claude.** Either copy `.env.example` to `.env` and add a key, or skip this and paste the key into the app's **ai provider** screen, which saves it to `.env` for you:
```bash
cp .env.example .env
```

### 2. Start Athena

```bash
./start_app.sh
```
The first run creates a Python environment in `backend_env/`, installs what is needed and builds the web app, which takes a few minutes. Then open http://127.0.0.1:8000, create a chat, drop in a PDF, and ask a question. Pick your provider and model under **ai provider**, and the tools and code permission under **settings**.

This is one process serving the web app and the API, on this machine only. The web app is built again whenever its source changes. Use `PORT=8001 ./start_app.sh` to pick another port. To work on the code, see *Development*.

**Which Python it uses.** `backend_env/` if it has every package the backend imports. One from before a dependency was added is brought up to date: only the missing packages are installed, and only into `backend_env` itself, never into a system Python. If there is no `backend_env` your system `python3` is used if it is complete, and otherwise the environment is created. `python3 backend/env_check.py` shows what any Python is missing. The desktop app makes the same choice except that it doesn't create an environment, and an app opened from Finder doesn't see your shell's `PATH` (there, `python3` is a macOS stub with no packages), so it asks your login shell which `python3` it would run, then tries every installed Python.framework version and Homebrew.

## Desktop app (macOS)

A small native window (about 3 MB) around the same backend, with its own icon. It needs [Rust](https://rustup.rs):
```bash
cd desktop
npm install
npm run build        # builds the web app, then desktop/src-tauri/target/release/bundle/macos/Athena.app
open src-tauri/target/release/bundle/macos/Athena.app
```
Opening the app starts the backend if it isn't already running and stops it when you quit. If a backend is already running on the port, the app uses it and leaves it running. The app finds the project folder from where it was built, so rebuild it if you move the repository, or set `ATHENA_HOME` to the folder. `ATHENA_PORT` changes the port. Backend output goes to `~/Library/Logs/Athena-backend.log`.

## Configuration

Settings live in `.env` (or are set from the app). All are optional.

| Variable | Meaning | Default |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI key | unset |
| `ANTHROPIC_API_KEY` | Anthropic (Claude) key | unset |
| `LLM_PROVIDER` | `openai`, `anthropic` or `ollama`: which one answers | the first of OpenAI, Claude with a key, otherwise Ollama |
| `OPENAI_MODEL` | OpenAI model | `gpt-4o-mini` |
| `ANTHROPIC_MODEL` | Claude model | `claude-haiku-5-5` |
| `OLLAMA_MODEL` | Ollama chat model | `llama3.2:latest` |
| `OLLAMA_VISION_MODEL` | Ollama model that describes images in PDFs | `gemma3:4b` |
| `LOG_LEVEL` | How much the backend logs: `DEBUG`, `INFO`, `WARNING` or `ERROR`. Secrets are masked at every level. Set it in the shell, not in `.env` | `INFO` |
| `LLM_FALLBACK` | `openai`, `anthropic` or `ollama`: answer with this provider when the chosen one is unusable (no credits, bad key, overloaded, unreachable). Off by default, because it sends your messages and the documents' text to a different provider | unset |

Per-chat settings (model, retrieval, chunking, tools, code permission, context) are in the app and saved with each chat in `config.json`; see *Tuning*. `GET /settings/schema` lists every one with its default and range.

## Safety notes

- **Code execution.** `run_python` runs in a separate process inside the chat's workspace folder, with a time limit, a CPU and file-size cap, capped output and no API keys in its environment. It is not a sandbox: the code can read files and use the network like any program you run. Leave the permission on *ask first* unless you trust the model and your documents.
- **Secrets are masked.** Anything shaped like an API key, token, password or private key in what code prints or a web page returns is replaced with `[redacted ...]` before the model reads it and before it is shown, saved or logged. It matches shapes, so a secret that looks like ordinary text gets through.
- **Untrusted content.** Web pages and documents can contain text aimed at the model. Tool results are treated as data, web fetching refuses private network addresses, and code needs your approval by default.
- **No login.** The backend has no authentication and listens only on `127.0.0.1`. Don't expose it to a network.
- **Your data.** Documents and chats stay in `backend/chats/` on your machine. With a cloud provider, the relevant excerpts and your messages go to that provider; web searches go to a public search engine (switchable off per chat).

## Development

```bash
make setup      # once: backend_env with the test tools, and the web app's packages
make dev        # the API on :8000 and the web app on :3000, both reloading as you edit
make test       # every test; no model or network needed
make lint       # ruff and eslint
```
`make` lists the rest. `./start_backend.sh` and `./start_frontend.sh` run the two servers separately, and the API describes itself at http://localhost:8000/docs. [CONTRIBUTING.md](CONTRIBUTING.md) says how the code is organised and what to keep in step when you change it.

The exact wording of every prompt and tool description the model sees is committed in `tests/snapshots/prompt_surface.txt`, and a test fails when it changes, so a reworded line shows up in review. After a deliberate change: `UPDATE_PROMPT_SNAPSHOT=1 python3 -m pytest tests/test_prompt_snapshot.py`, and commit the file. The system prompt keeps its fixed rules first and puts everything that varies (date, documents, tools, facts) last, so a local model can reuse the processed start between messages: measured on `llama3.1:8b`, the second message's prompt took 0.9 s instead of 3.0 s.

`tests/live/` has scripts that replay conversations against a real local model, for comparing models or checking a prompt change. They need Ollama running:
```bash
OLLAMA_MODEL=llama3.1:8b python3 tests/live/agent_scenarios.py
```

## Project layout

```
app/                  core logic, shared by the API
  agent.py              the tool-calling loop
  agent_tools.py        tools, web search, URL safety, Python sandbox
  approvals.py          when code and saves ask, bypass's floor, "allow for this chat"
  redaction.py          masks secrets in tool output, errors and logs
  llm_errors.py         sorts provider failures: message, retry waits, fallback
  turns.py              saves a question and its streamed reply as they happen
  file_changes.py       which files a reply created or changed, and their diffs
  titles.py             names a chat after its first exchange
  chat_index.py         full-text search index over chats
  context_manager.py    editable, token-budgeted conversation memory
  research.py           background research jobs
  llm_config.py         OpenAI / Claude / Ollama selection and keys
  llm_prompts.py        prompts
  settings_schema.py    every per-chat setting: type, default, range, help; validation
  retrieval.py          search engine: similarity, MMR, BM25, hybrid, rewrite, rerank, assembly
  index_state.py        what each document was indexed with; stale detection
  turn_trace.py         per-reply trace: model calls, tools, tokens, searches
  agent_runtime.py      headless runs, experiments (compare, tune), scoring, monitor
  eval_sets.py          the questions and rules an agent is graded on
  model_prices.py       dollars per million tokens, dated, with your overrides
  document_processor.py chunking, contextual summaries, sections
  local_embeddings.py   the embedding model, run on this machine (downloaded once, then offline)
  pdf_converter.py      PDF to Markdown with image descriptions
  qa_workflow.py        the classic flow: retrieve, filter, answer
  chat_manager.py       per-chat storage: messages, context, config
  branches.py           forking a chat and merging a branch back
  uploads.py            chunked, resumable upload sessions
  document_jobs.py      background conversion, indexing and rebuilding
  logging_setup.py      logging, with secrets masked
backend/main.py       FastAPI server
backend/runtime_routes.py  endpoints for questions, experiments, prices, monitor
frontend/src/         React app
  App.js                the page: which chat is open, and what its buttons do
  hooks/                messages and saving them; uploads
  conversation.js       how a streamed reply is put together
  components/           what is on the screen
desktop/              Tauri desktop window (Rust) around the backend
tests/                backend tests; tests/live/ for real-model scenarios
docs/                 demo video
scripts/              picking (or creating) the Python environment
```

## Limitations

- PDFs only, up to 200 MB each. Unfinished uploads are discarded after a day.
- Small local models make more mistakes with tools. Use a larger Ollama model or a cloud model for better results.
- Documents longer than about 9,000 characters are searched rather than read whole, so answers about the whole document depend more on the model.
- Token counts are estimated (about four characters per token), not exact.
