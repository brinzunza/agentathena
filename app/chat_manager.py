import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime
from typing import List, Optional

import chat_index
import settings_schema
from document_processor import list_documents

log = logging.getLogger(__name__)

CHATS_ROOT = "chats"
UNTITLED_NAME = "new chat"
MAX_CHAT_NAME_CHARS = 80

# Serializes read-modify-write cycles on messages.json (see update_messages).
_messages_lock = threading.RLock()
_meta_lock = threading.Lock()
_config_lock = threading.RLock()


class ChatNotFound(ValueError):
    """There is no chat with that id."""

    def __init__(self, chat_id: str):
        super().__init__(f"Chat not found: {chat_id}")


def _write_json_atomic(path: str, data) -> None:
    """Replace a JSON file in one step, so a reader (or a crash) never meets half of it."""
    # A name of its own: two writers sharing one temporary file would trip over each other
    tmp_path = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _chat_dir(chat_id: str) -> str:
    return os.path.join(CHATS_ROOT, chat_id)


def _meta_path(chat_id: str) -> str:
    return os.path.join(_chat_dir(chat_id), "meta.json")


def _messages_path(chat_id: str) -> str:
    return os.path.join(_chat_dir(chat_id), "messages.json")


def _context_path(chat_id: str) -> str:
    return os.path.join(_chat_dir(chat_id), "context.json")


def _config_path(chat_id: str) -> str:
    return os.path.join(_chat_dir(chat_id), "config.json")


def get_workspace_path(chat_id: str) -> str:
    """
    Absolute path of the chat's scratch folder for agent-run code (created on demand).

    Raises:
        ChatNotFound: if the chat doesn't exist (it may have been deleted while a tool was about to
            run; making the folder then would leave one behind that belongs to nothing)
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    path = os.path.abspath(os.path.join(_chat_dir(chat_id), "workspace"))
    os.makedirs(path, exist_ok=True)
    return path


def chat_exists(chat_id: str) -> bool:
    return os.path.exists(_meta_path(chat_id))


def get_messages(chat_id: str) -> List[dict]:
    """
    Load a chat's persisted conversation history.

    Args:
        chat_id: The chat's id

    Returns:
        List of message dicts, oldest first. Empty if none saved yet.

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    path = _messages_path(chat_id)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_messages(chat_id: str, messages: List[dict]) -> None:
    """
    Persist a chat's full conversation history, overwriting whatever was
    saved before. The frontend calls this with its current in-memory
    message list at each settled point (a message finishing, not mid-stream)
    rather than one message at a time, so this is a full replace, not an
    append.

    Args:
        chat_id: The chat's id
        messages: The complete message list to save

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    update_messages(chat_id, lambda _: messages)


def update_messages(chat_id: str, updater) -> List[dict]:
    """
    Atomically apply updater(messages) -> new_messages to a chat's history.

    Merging a branch appends to its parent's messages on the server, which
    must not interleave with the client saving the same list.

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    with _messages_lock:
        messages = get_messages(chat_id)
        new_messages = updater(messages)
        _write_json_atomic(_messages_path(chat_id), new_messages)
        return new_messages


def get_chat_paths(chat_id: str):
    """
    Resolve a chat's chroma_db/files paths.

    Args:
        chat_id: The chat's id

    Returns:
        (chroma_db_path, files_path) tuple

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    chat_dir = _chat_dir(chat_id)
    return os.path.join(chat_dir, "chroma_db"), os.path.join(chat_dir, "files")


def _all_meta() -> List[dict]:
    """The metadata of every chat, in no particular order. One that can't be read (being deleted, damaged) is left out."""
    try:
        entries = os.listdir(CHATS_ROOT)
    except FileNotFoundError:
        return []
    found = []
    for entry in entries:
        meta = _read_json_object(_meta_path(entry))
        if meta.get("id") == entry and "name" in meta and "created_at" in meta:
            found.append(meta)
    return found


def _with_details(meta: dict) -> dict:
    """A chat's metadata as the API returns it: every field present, and how many documents it has."""
    chat_dir = _chat_dir(meta["id"])
    try:
        documents = len(list_documents(os.path.join(chat_dir, "chroma_db"), os.path.join(chat_dir, "files")))
    except Exception as error:        # one unreadable index must not take every chat off the screen
        log.warning("couldn't list the documents of chat %s: %s", meta["id"], error)
        documents = 0
    return {"parent_id": None, "branch_point": None, "untitled": False, **meta, "document_count": documents}


def list_chats() -> List[dict]:
    """
    List all chats with their document counts, oldest first.

    Returns:
        List of {id, name, created_at, document_count, parent_id, branch_point, untitled} dicts
    """
    # One marked "building" is a branch still being copied: not a chat yet
    chats = [_with_details(meta) for meta in _all_meta() if not meta.get("building")]
    return sorted(chats, key=lambda c: c["created_at"])


def get_chat(chat_id: str) -> dict:
    """One chat, shaped as list_chats() shapes it. Raises ChatNotFound."""
    return _with_details(get_meta(chat_id))


SEARCH_SNIPPET_CHARS = 140


def _snippet(text: str, terms: List[str]) -> str:
    """A one-line excerpt of `text` around the first place a search term appears."""
    flat = " ".join(text.split())
    lowered = flat.lower()
    at = min((lowered.find(term) for term in terms if term in lowered), default=0)
    start = max(0, at - SEARCH_SNIPPET_CHARS // 3)
    end = min(len(flat), start + SEARCH_SNIPPET_CHARS)
    return ("…" if start > 0 else "") + flat[start:end].strip() + ("…" if end < len(flat) else "")


def search_chats(query: str, limit: int = 50, per_chat: int = 5) -> List[dict]:
    """
    Find chats by name and messages by text.

    Every word of the query must appear (in any order, ignoring case). Chats
    are searched newest first and so are the messages inside each one, so what
    comes back first is what was said most recently.

    Candidates come from the full-text index (chat_index.py); where SQLite can't provide one, every chat's
    messages are read and scanned instead, with the same results.

    Returns:
        [{chat_id, chat_name, index, role, snippet}] where `index` is the
        message's position in the chat, or None when the chat's name matched.
    """
    terms = query.lower().split()
    if not terms:
        return []
    chats = sorted((meta for meta in _all_meta() if not meta.get("building")), key=lambda chat: chat["created_at"], reverse=True)

    def matches(text: str) -> bool:
        lowered = text.lower()
        return all(term in lowered for term in terms)

    hits = None            # chat id -> [(position, role, content)], when the index could answer
    try:
        if chat_index.available():
            hits = {}
            for chat_id, position, role, content in chat_index.candidates(
                    CHATS_ROOT, [chat["id"] for chat in chats], terms, matches):
                hits.setdefault(chat_id, []).append((position, role, content))
    except chat_index.IndexUnavailable as error:
        log.warning("the chat search index couldn't be used (%s); scanning instead", error)
        hits = None

    results = []
    for chat in chats:
        found = 0
        if hits is not None:
            rows = sorted(hits.get(chat["id"], []), key=lambda row: row[0], reverse=True)
            name_matched = any(position == -1 for position, _, _ in rows)
            messages = None
        else:
            name_matched = matches(chat["name"])
            rows = None
            try:
                messages = get_messages(chat["id"])
            except (ValueError, OSError):
                messages = []
        if name_matched:
            results.append({"chat_id": chat["id"], "chat_name": chat["name"], "index": None,
                            "role": "chat", "snippet": chat["name"]})
        if rows is None:
            rows = [(index, message["role"], message["content"])
                    for index, message in reversed(list(enumerate(messages)))
                    if message.get("role") in ("user", "assistant") and isinstance(message.get("content"), str)
                    and matches(message["content"])]
        for position, role, content in rows:
            if position < 0:
                continue
            results.append({"chat_id": chat["id"], "chat_name": chat["name"], "index": position,
                            "role": role, "snippet": _snippet(content, terms)})
            found += 1
            if found >= per_chat:
                break
        if len(results) >= limit:
            break
    return results[:limit]


def create_chat(name: str, copy_from: Optional[str] = None, in_progress_upload_chat_ids: Optional[set] = None,
                parent_id: Optional[str] = None, branch_point: Optional[int] = None, building: bool = False) -> dict:
    """
    Create a new chat, either empty or as a copy of another chat's documents.

    Copying is a plain filesystem copy of the source chat's chroma_db/ and
    files/ directories, not a re-embed through the Chroma API - so cloning
    even a large collection is near-instant and re-uses the already-computed
    summaries and embeddings at no cost.

    Args:
        name: Display name for the new chat
        copy_from: Optional id of an existing chat to clone documents from
        in_progress_upload_chat_ids: chat ids that currently have an upload in
            progress (see document_jobs.py) - copying a chat mid-write risks
            cloning a half-written collection
        parent_id, branch_point: set when the chat is a branch of another
            (see branches.create_branch): the chat it came from, and how many
            of that chat's messages it started with
        building: mark the chat as still being put together. It is left out of
            list_chats() until finish_building() clears the mark, and
            discard_unfinished_chats() removes one a crash left behind

    Returns:
        The new chat's metadata dict (matches list_chats()'s shape)

    Raises:
        ValueError: if the name is too long, or copy_from is invalid or has an upload in progress
    """
    name = (name or "").strip()
    if len(name) > MAX_CHAT_NAME_CHARS:
        raise ValueError(f"A chat name can be at most {MAX_CHAT_NAME_CHARS} characters")
    if copy_from is not None:
        if not chat_exists(copy_from):
            raise ChatNotFound(copy_from)
        if in_progress_upload_chat_ids and copy_from in in_progress_upload_chat_ids:
            raise ValueError("Source chat has an upload in progress - try again once it finishes")

    chat_id = str(uuid.uuid4())
    chat_dir = _chat_dir(chat_id)
    meta = {
        "id": chat_id,
        # No name given: shown as a placeholder until the first exchange, then named after it (titles.py)
        "name": name or UNTITLED_NAME,
        "created_at": datetime.now().isoformat(),
    }
    if not name:
        meta["untitled"] = True
    if parent_id is not None:
        meta["parent_id"] = parent_id
        meta["branch_point"] = branch_point
    if building:
        meta["building"] = True

    try:
        os.makedirs(chat_dir)
        if copy_from is not None:
            src_chroma_db, src_files = get_chat_paths(copy_from)
            if os.path.exists(src_chroma_db):
                shutil.copytree(src_chroma_db, os.path.join(chat_dir, "chroma_db"))
            if os.path.exists(src_files):
                shutil.copytree(src_files, os.path.join(chat_dir, "files"))
            src_index = os.path.join(_chat_dir(copy_from), "index.json")          # how the documents were indexed (index_state.py)
            if os.path.exists(src_index):
                shutil.copy2(src_index, os.path.join(chat_dir, "index.json"))
        os.makedirs(os.path.join(chat_dir, "files"), exist_ok=True)
        # Written last: a folder without it isn't a chat, so a half-made copy never shows
        _write_json_atomic(_meta_path(chat_id), meta)
        if has_saved_defaults():
            save_config(chat_id, get_default_settings())      # starts from the user's own defaults
    except Exception:
        shutil.rmtree(chat_dir, ignore_errors=True)         # e.g. the disk filled up half way through a copy
        raise
    return _with_details(meta)


def get_meta(chat_id: str) -> dict:
    """
    A chat's stored metadata: {id, name, created_at, parent_id, branch_point}.

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    with open(_meta_path(chat_id), "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta.setdefault("parent_id", None)
    meta.setdefault("branch_point", None)
    return meta


def finish_building(chat_id: str) -> dict:
    """Clear a chat's 'still being built' mark, so it shows up in the list. Returns its metadata."""
    with _meta_lock:
        meta = get_meta(chat_id)
        if meta.pop("building", None):
            _write_json_atomic(_meta_path(chat_id), meta)
        return meta


def discard_unfinished_chats() -> int:
    """
    Delete chats still marked as being built. Meant for startup, when nothing can be mid-copy:
    one that is left was cut short by a crash or a killed process. Returns how many were removed.
    """
    unfinished = [meta["id"] for meta in _all_meta() if meta.get("building")]
    for chat_id in unfinished:
        shutil.rmtree(_chat_dir(chat_id), ignore_errors=True)
    return len(unfinished)


def update_meta(chat_id: str, **fields) -> dict:
    """Change fields of a chat's metadata (not its id). Returns the new metadata."""
    with _meta_lock:
        meta = get_meta(chat_id)
        meta.update({key: value for key, value in fields.items() if key != "id"})
        _write_json_atomic(_meta_path(chat_id), meta)
        return meta


def rename_chat(chat_id: str, name: str) -> dict:
    """
    Give a chat a new display name.

    Raises:
        ValueError: if the chat doesn't exist or the name is empty or too long
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("A chat name can't be empty")
    if len(name) > MAX_CHAT_NAME_CHARS:
        raise ValueError(f"A chat name can be at most {MAX_CHAT_NAME_CHARS} characters")
    return update_meta(chat_id, name=name, untitled=False)


def set_generated_title(chat_id: str, title: str) -> Optional[str]:
    """
    Name a chat that is still untitled, atomically: if the user has named it since the title was asked for, their
    name stays. Returns the title when it was applied, else None.
    """
    with _meta_lock:
        if not chat_exists(chat_id):
            return None
        meta = get_meta(chat_id)
        if not meta.get("untitled"):
            return None
        meta.update({"name": title[:MAX_CHAT_NAME_CHARS], "untitled": False})
        _write_json_atomic(_meta_path(chat_id), meta)
        return meta["name"]


def get_children(chat_id: str) -> List[str]:
    """Ids of the chats branched directly from this one."""
    return [meta["id"] for meta in _all_meta() if meta["id"] != chat_id and meta.get("parent_id") == chat_id]


def delete_chat(chat_id: str) -> bool:
    """
    Delete a chat entirely - its documents, files, and metadata.

    Branches of the chat survive: each holds its own copy of the documents, and
    moves up to be a branch of the deleted chat's parent (or a top-level chat).

    Args:
        chat_id: The chat's id

    Returns:
        True if the chat was found and deleted, False if it didn't exist
    """
    if not chat_exists(chat_id):
        return False
    grandparent = get_meta(chat_id).get("parent_id")
    children = get_children(chat_id)
    # Without its metadata it is no longer a chat, so anything still working on it stops writing there. What such work
    # writes while the folder is being removed can keep the folder from going, hence the second pass.
    os.remove(_meta_path(chat_id))
    for _ in range(2):
        shutil.rmtree(_chat_dir(chat_id), ignore_errors=True)
    if os.path.exists(_chat_dir(chat_id)):
        log.warning("some files of the deleted chat %s could not be removed", chat_id)
    for child in children:
        update_meta(child, parent_id=grandparent)
    return True


# --- Conversation context & per-chat configuration ---
#
# The context is what the model is shown of the conversation so far, kept
# separate from messages.json (what the UI displays) so the user can prune,
# compact, or narrow it without touching the visible chat history.
#
# Each entry is one of:
#   {"id", "kind": "turn",    "question", "answer", "created_at"}
#   {"id", "kind": "summary", "text",               "created_at"}
# Compacting or narrowing the context folds entries into a single summary
# entry, so there is at most one, and it's always first.

# Every setting and its default are described in settings_schema.py; this is the same thing as a plain dict
DEFAULT_CONFIG = settings_schema.defaults()

PERMISSION_MODES = ("safe", "ask", "bypass")

# Serializes read-modify-write cycles on context.json: a streaming response
# appending its turn can land at the same moment as a delete or compact.
_context_lock = threading.Lock()


def get_context(chat_id: str) -> List[dict]:
    """
    Load a chat's context entries, oldest first.

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    path = _context_path(chat_id)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def update_context(chat_id: str, updater) -> List[dict]:
    """
    Atomically apply updater(entries) -> new_entries to a chat's context.

    Args:
        chat_id: The chat's id
        updater: Callable taking the current entry list and returning the
            list to save. Runs under a lock, so keep it quick - do slow
            work (like LLM calls) before calling this, and have the updater
            only splice the result into whatever is current.

    Returns:
        The saved entry list

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    with _context_lock:
        entries = get_context(chat_id)
        new_entries = updater(entries)
        _write_json_atomic(_context_path(chat_id), new_entries)
        return new_entries


def _defaults_path() -> str:
    return os.path.join(CHATS_ROOT, "_defaults.json")


def _read_json_object(path: str) -> dict:
    """A JSON file's object, or {} when it's missing, unreadable or not an object (a bad file must not break a turn)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def get_default_settings() -> dict:
    """The settings a new chat starts with: what the user saved as their defaults, else the app's."""
    return settings_schema.sanitize(_read_json_object(_defaults_path()))


def has_saved_defaults() -> bool:
    return os.path.exists(_defaults_path())


def save_default_settings(config: dict) -> dict:
    """Remember `config` as what new chats start with. Chats that already exist keep what they have."""
    clean = settings_schema.sanitize(config)
    os.makedirs(CHATS_ROOT, exist_ok=True)
    _write_json_atomic(_defaults_path(), clean)
    return clean


def clear_default_settings() -> dict:
    """Go back to the app's own defaults for new chats."""
    try:
        os.remove(_defaults_path())
    except FileNotFoundError:
        pass
    return settings_schema.defaults()


def get_config(chat_id: str) -> dict:
    """
    Load a chat's configuration, with defaults filled in for anything unset and anything unusable
    replaced or clamped (see settings_schema.sanitize).

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    return settings_schema.sanitize(_read_json_object(_config_path(chat_id)))


def save_config(chat_id: str, config: dict) -> dict:
    """
    Persist a chat's configuration. Only known settings are kept.

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    if not chat_exists(chat_id):
        raise ChatNotFound(chat_id)
    merged = settings_schema.sanitize(config)
    _write_json_atomic(_config_path(chat_id), merged)
    return merged


def update_config(chat_id: str, updater) -> dict:
    """
    Atomically apply updater(config) -> new_config to a chat's settings, so two changes at once both count.

    Raises:
        ChatNotFound: if the chat doesn't exist
    """
    with _config_lock:
        return save_config(chat_id, updater(get_config(chat_id)))


def reset_config(chat_id: str, keys: Optional[List[str]] = None) -> dict:
    """Put a chat's settings (all of them, or just `keys`) back to the defaults for new chats."""
    base = get_default_settings()
    wanted = base if keys is None else {key: base[key] for key in keys if key in base}
    return update_config(chat_id, lambda current: {**current, **wanted})
