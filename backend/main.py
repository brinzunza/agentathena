"""Athena's HTTP API. The work is done by the modules in app/; this file maps requests onto them."""

import contextlib
import json
import logging
import os
import shutil
import sys
import threading
from typing import Any, Dict, List, Literal, Optional

from fastapi import BackgroundTasks, Body, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

# The app's modules live in app/, beside this folder
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'app'))

import agent_runtime
import agent_tools
import approvals
import branches
import chat_manager
import context_manager
import document_jobs
import index_state
import llm_config
import llm_errors
import logging_setup
import ollama_runner
import processing_status as pstatus
import research
import runtime_routes
import settings_schema
import titles
import uploads
from agent import preview_prompt, run_agent
from chat_manager import ChatNotFound
from document_jobs import (
    in_progress_upload_chat_ids,
    process_documents_background,
    reindex_background,
    upload_progress,
)
from document_processor import clear_vectorstore_cache, delete_document, has_documents, list_documents, warm_up
from qa_workflow import classic_events
from redaction import redact
from retrieval import preview as preview_retrieval
from turns import TurnRecorder, settle_interrupted_replies

logging_setup.configure()
log = logging.getLogger("athena")

# What a previous run may have left half done, put right before the first request
_HOUSEKEEPING = (
    ("abandoned upload(s) removed", uploads.cleanup_stale),
    ("unfinished branch(es) removed", chat_manager.discard_unfinished_chats),
    ("chat(s) had PDFs left over from interrupted processing", document_jobs.discard_leftover_pdfs),
    ("interrupted reply(ies) settled", settle_interrupted_replies),
    ("interrupted research job(s) marked", research.recover_interrupted),
)


def tidy_up() -> None:
    """Run every housekeeping task. One failing must not keep the others, or the server, from starting."""
    for what, task in _HOUSEKEEPING:
        try:
            count = task()
            if count:
                log.info("%d %s", count, what)
        except Exception:
            log.exception("housekeeping failed (%s)", what)


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    tidy_up()
    threading.Thread(target=warm_up, name="warm-up", daemon=True).start()
    yield


app = FastAPI(title="Athena API", version="1.0.0", lifespan=lifespan)

# CORS middleware to allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Evaluation sets, experiments, prices and the monitor (registered first, so the app's catch-all route can't shadow them)
app.include_router(runtime_routes.router)


@app.exception_handler(ChatNotFound)
async def chat_not_found(_request: Request, error: ChatNotFound):
    """Any route that is given a chat that doesn't exist answers 404"""
    return JSONResponse({"detail": str(error)}, status_code=404)


# Pydantic models for request/response
class ChatMessage(BaseModel):
    content: str
    # Ignored: the server owns each chat's conversation context (see
    # context_manager), which the user can edit. Kept only so older clients
    # that still send it don't fail validation.
    conversation_history: Optional[List[tuple]] = []

class KeepContextRequest(BaseModel):
    topic: str

class UndoTurnRequest(BaseModel):
    question: str

class CompactContextRequest(BaseModel):
    focus: str = ""

class StatusResponse(BaseModel):
    status: str
    message: str

class DatabaseStatus(BaseModel):
    exists: bool
    file_count: int

class UploadResponse(BaseModel):
    upload_id: str
    status: str
    message: str

class CreateUploadRequest(BaseModel):
    filename: str
    size: int
    last_modified: int = 0

class ProcessUploadsRequest(BaseModel):
    upload_ids: List[str] = Field(min_length=1, max_length=uploads.MAX_OPEN_SESSIONS)

class UploadProgress(BaseModel):
    upload_id: str
    status: str  # one of processing_status.ALL
    progress: int  # 0-100
    message: str
    current_file: Optional[str] = None
    total_files: int = 0
    processed_files: int = 0
    files: List[str] = []           # the names of the uploaded files
    stopping: Optional[str] = None  # "pause" or "cancel" from when it was asked for until the job gets to it
    stoppable: bool = False         # whether it can be paused or cancelled (not once the index is being changed)

class DocumentInfo(BaseModel):
    name: str
    chunk_count: int
    uploaded_at: str

class ChatInfo(BaseModel):
    id: str
    name: str
    created_at: str
    document_count: int
    # Set when the chat is a branch of another: that chat, and how many of its
    # messages the branch started with.
    parent_id: Optional[str] = None
    branch_point: Optional[int] = None
    # True until a chat started without a name has been given one from its first exchange
    untitled: bool = False

class CreateChatRequest(BaseModel):
    name: str = ""          # left empty, the chat is named after its first exchange
    copy_from: Optional[str] = None

class RenameChatRequest(BaseModel):
    name: str

class BranchRequest(BaseModel):
    name: Optional[str] = None
    # Branch from this message (0-based, as saved) instead of from the end
    at_index: Optional[int] = Field(default=None, ge=0)

class MergeRequest(BaseModel):
    mode: Literal["pick", "summary", "replace"]
    message_indexes: Optional[List[int]] = None
    focus: str = Field(default="", max_length=500)
    delete_branch: bool = False

class ApiKeyStatus(BaseModel):
    # has_key / masked_key describe the provider currently answering; the
    # `providers` map has every cloud provider's own key state.
    has_key: bool
    masked_key: Optional[str] = None
    provider: str
    provider_id: str
    model: str
    providers: Dict[str, Dict] = {}

class SetApiKeyRequest(BaseModel):
    api_key: str
    provider: Literal["openai", "anthropic"] = "openai"

class SetOllamaModelRequest(BaseModel):
    model: str

class SetProviderRequest(BaseModel):
    provider: Literal["openai", "anthropic", "ollama"]

class SaveMessagesRequest(BaseModel):
    messages: List[Dict]


# Helper functions
def get_database_status(chroma_db_path: str, files_path: str):
    """Check if any documents are indexed and get file count"""
    exists = has_documents(chroma_db_path)
    file_count = len(list_documents(chroma_db_path, files_path)) if exists else 0
    return DatabaseStatus(exists=exists, file_count=file_count)

@contextlib.contextmanager
def reporting(action: str):
    """Turn what goes wrong inside into an HTTP error: a bad request (ValueError) is a 400, anything else a logged 500"""
    try:
        yield
    except (HTTPException, ChatNotFound):
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.exception("failed to %s", action)
        raise HTTPException(status_code=500, detail=f"failed to {action}: {e}")

@contextlib.contextmanager
def reporting_llm(action: str):
    """The same for work that asks a model: the detail is {message, code}, so the browser can offer the right fix"""
    try:
        yield
    except (HTTPException, ChatNotFound):
        raise
    except Exception as e:
        log.exception("failed to %s", action)
        code, message = classify_llm_error(e)
        raise HTTPException(status_code=500, detail={"message": f"failed to {action}: {message}", "code": code})

def refuse_while_processing(chat_id: str) -> None:
    """409 while the chat's documents are being worked on: changing them underneath would corrupt the index"""
    if chat_id in in_progress_upload_chat_ids():
        raise HTTPException(status_code=409, detail="documents are being processed for this chat. try again when that finishes.")

def resolve_chat_paths(chat_id: str):
    """A chat's (index, files) folders. Raises ChatNotFound, which becomes a 404"""
    return chat_manager.get_chat_paths(chat_id)

def classify_llm_error(error: Exception):
    """
    Sort an LLM provider failure into a code the UI can act on, plus a plain-language message (see
    llm_errors.py for the codes and what each one means for retrying).
    """
    failure = llm_errors.classify(error, llm_config.get_model_info()["provider"], sys.executable)
    return failure.code, failure.message


# API Routes

@app.get("/")
async def root():
    index = _frontend_file("index.html")
    if index:
        return FileResponse(index, headers=_NO_CACHE)
    return {"message": "ai assistant api"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# --- Settings (global, shared across all chats) ---

def api_key_status() -> ApiKeyStatus:
    info = llm_config.get_model_info()
    return ApiKeyStatus(
        has_key=info["location"] == "cloud",
        masked_key=llm_config.get_masked_api_key(),
        providers=llm_config.get_providers_status(),
        **{k: v for k, v in info.items() if k != "location"},
    )

@app.get("/settings/api-key")
def get_api_key_status():
    """Report which provider is active and each cloud provider's key state"""
    return api_key_status()

@app.post("/settings/api-key")
def set_api_key(request: SetApiKeyRequest):
    """Set (or replace) a provider's API key and switch to it, applied immediately without a restart"""
    key = request.api_key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="api_key cannot be empty")
    # The two providers' keys are easy to paste into the wrong box
    if request.provider == "anthropic" and not key.startswith("sk-ant-"):
        raise HTTPException(status_code=400, detail="that doesn't look like a Claude key. they start with sk-ant-")
    if request.provider == "openai" and key.startswith("sk-ant-"):
        raise HTTPException(status_code=400, detail="that's a Claude key. add it under Claude instead")
    with reporting("save api key"):
        llm_config.set_api_key(key, request.provider)
    return api_key_status()

@app.delete("/settings/api-key")
def remove_api_key(provider: Optional[Literal["openai", "anthropic"]] = None):
    """Remove a provider's key (the active one by default); another provider with a key, or local Ollama, takes over immediately"""
    with reporting("remove api key"):
        llm_config.clear_api_key(provider)
    return api_key_status()

@app.post("/settings/provider")
def set_provider(request: SetProviderRequest):
    """Choose which provider answers: OpenAI, Claude, or local Ollama (keys are kept either way)"""
    with reporting("switch provider"):
        llm_config.set_active_provider(request.provider)
    return api_key_status()


@app.get("/settings/ollama-models")
def get_ollama_models():
    """The chat models installed in local Ollama, and which one is selected"""
    models = llm_config.list_ollama_models()
    return {
        "reachable": models is not None,
        "models": models or [],
        "selected": llm_config.get_providers_status()["ollama"]["model"],
    }

@app.post("/settings/ollama/start")
def start_ollama():
    """
    Start Ollama (the Mac app if installed, else `ollama serve`) and wait for it to answer.
    Always answers 200 with {running, started, code, message}: failing to start is a result to show, not a server error.
    """
    return ollama_runner.start()


@app.post("/settings/ollama-model")
def set_ollama_model(request: SetOllamaModelRequest):
    """Choose which installed Ollama model answers"""
    with reporting("save model"):
        llm_config.set_ollama_model(request.model)
    return api_key_status()


# --- Chat management ---

@app.get("/chats")
def get_chats():
    """List all chats with their document counts"""
    with reporting("list chats"):
        return [ChatInfo(**c) for c in chat_manager.list_chats()]

@app.get("/chats/search")
def search_chats(q: str = ""):
    """Search chat names and message text (every word of `q` must appear)"""
    query = q.strip()[:200]
    return {"query": query, "results": chat_manager.search_chats(query)}

@app.post("/chats")
def create_chat(request: CreateChatRequest):
    """Create a new chat, empty or cloned from an existing one's documents"""
    with reporting("create chat"):
        return ChatInfo(**chat_manager.create_chat(
            request.name, copy_from=request.copy_from, in_progress_upload_chat_ids=in_progress_upload_chat_ids()))

@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, request: RenameChatRequest):
    """Rename a chat"""
    with reporting("rename chat"):
        chat_manager.rename_chat(chat_id, request.name)
        return ChatInfo(**chat_manager.get_chat(chat_id))

@app.post("/chats/{chat_id}/branch")
def branch_chat(chat_id: str, request: Optional[BranchRequest] = None):
    """Fork a chat: the branch carries on from a snapshot of its messages, memory and documents"""
    request = request or BranchRequest()
    with reporting("branch chat"):
        return ChatInfo(**branches.create_branch(
            chat_id, request.name, request.at_index, in_progress_upload_chat_ids=in_progress_upload_chat_ids()))

@app.post("/chats/{chat_id}/merge")
def merge_branch(chat_id: str, request: MergeRequest):
    """Merge a branch back into the chat it came from"""
    resolve_chat_paths(chat_id)
    with reporting_llm("merge branch"):
        try:
            return branches.merge_into_parent(
                chat_id, request.mode, request.message_indexes, request.focus, request.delete_branch)
        except ChatNotFound:
            raise
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

@app.delete("/chats/{chat_id}")
def remove_chat(chat_id: str):
    """Delete a chat and all its documents"""
    resolve_chat_paths(chat_id)
    with reporting("delete chat"):
        # Whatever is still working for this chat is told to stop first
        document_jobs.chat_deleted(chat_id)
        research.cancel_chat(chat_id)
        agent_runtime.cancel_chat(chat_id)
        chat_manager.delete_chat(chat_id)
        approvals.forget_chat(chat_id)
    return StatusResponse(status="success", message=f"deleted chat {chat_id}")

@app.get("/chats/{chat_id}/messages")
def get_messages(chat_id: str):
    """Load a chat's persisted conversation history"""
    with reporting("load messages"):
        return {"messages": chat_manager.get_messages(chat_id)}

@app.put("/chats/{chat_id}/messages")
def save_messages(chat_id: str, request: SaveMessagesRequest):
    """Persist a chat's full conversation history"""
    with reporting("save messages"):
        chat_manager.save_messages(chat_id, request.messages)
    return StatusResponse(status="success", message="messages saved")


# --- Per-chat conversation context & configuration ---

@app.get("/chats/{chat_id}/context")
def read_context(chat_id: str):
    """A chat's context entries and its configuration"""
    resolve_chat_paths(chat_id)
    return {
        "entries": chat_manager.get_context(chat_id),
        "config": chat_manager.get_config(chat_id),
        "usage": context_manager.usage(chat_id),
    }

@app.get("/chats/{chat_id}/context/usage")
def read_context_usage(chat_id: str):
    """How full a chat's context window is"""
    resolve_chat_paths(chat_id)
    return context_manager.usage(chat_id)

@app.delete("/chats/{chat_id}/context/{entry_id}")
def delete_context_entry(chat_id: str, entry_id: str):
    """Remove one entry from a chat's context"""
    resolve_chat_paths(chat_id)
    if not context_manager.delete_entry(chat_id, entry_id):
        raise HTTPException(status_code=404, detail=f"context entry not found: {entry_id}")
    return StatusResponse(status="success", message="context entry deleted")

@app.delete("/chats/{chat_id}/context")
def clear_context(chat_id: str):
    """Remove every entry from a chat's context"""
    resolve_chat_paths(chat_id)
    context_manager.clear(chat_id)
    return StatusResponse(status="success", message="context cleared")

@app.post("/chats/{chat_id}/context/compact")
def compact_context(chat_id: str, request: Optional[CompactContextRequest] = None):
    """Replace a chat's context with a single summary of it, optionally focused on something"""
    resolve_chat_paths(chat_id)
    with reporting_llm("compact context"):
        result = context_manager.compact(chat_id, request.focus if request else "")
    return {**result, "entries": chat_manager.get_context(chat_id), "usage": context_manager.usage(chat_id)}

@app.post("/chats/{chat_id}/context/keep")
def keep_context(chat_id: str, request: KeepContextRequest):
    """Narrow a chat's context to what concerns one topic"""
    resolve_chat_paths(chat_id)
    topic = request.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required")
    with reporting_llm("narrow context"):
        result = context_manager.keep_only(chat_id, topic)
    return {**result, "entries": chat_manager.get_context(chat_id), "usage": context_manager.usage(chat_id)}

@app.post("/chats/{chat_id}/context/fold")
def fold_context(chat_id: str):
    """Fold the exchanges that no longer fit the window into the summary"""
    resolve_chat_paths(chat_id)
    with reporting_llm("summarize older context"):
        result = context_manager.compact_overflow(chat_id)
    return {**result, "entries": chat_manager.get_context(chat_id), "usage": context_manager.usage(chat_id)}

@app.post("/chats/{chat_id}/context/undo")
def undo_context_turn(chat_id: str, request: UndoTurnRequest):
    """Forget the latest exchange when it answered `question` (for regenerate and edit)"""
    resolve_chat_paths(chat_id)
    return {"removed": context_manager.undo_turn(chat_id, request.question)}

@app.post("/chats/{chat_id}/context/forget")
def forget_context(chat_id: str, request: KeepContextRequest):
    """Drop whatever in a chat's context concerns one topic"""
    resolve_chat_paths(chat_id)
    topic = request.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required")
    with reporting_llm("remove from context"):
        result = context_manager.forget(chat_id, topic)
    return {**result, "entries": chat_manager.get_context(chat_id), "usage": context_manager.usage(chat_id)}

# --- Settings: what every chat can be tuned by (see settings_schema.py) ---

def _checked(values: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    """`values` laid over `base`, or a 422 naming each setting that is wrong"""
    if not isinstance(values, dict):
        raise HTTPException(status_code=422, detail=[{"field": "", "message": "expected an object of settings"}])
    config, errors = settings_schema.validate(values, base)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    return config

@app.get("/settings/schema")
def read_settings_schema():
    """Every setting: its default, range, help text and what it depends on. The settings screen is drawn from this."""
    return settings_schema.schema()

@app.get("/settings/defaults")
def read_default_settings():
    """What a new chat starts with"""
    return {"settings": chat_manager.get_default_settings(), "saved": chat_manager.has_saved_defaults(),
            "builtin": settings_schema.defaults()}

@app.put("/settings/defaults")
def write_default_settings(values: Dict[str, Any] = Body(...)):
    """Save settings as what new chats start with (chats that already exist keep theirs)"""
    config = _checked(values, chat_manager.get_default_settings())
    return {"settings": chat_manager.save_default_settings(config), "saved": True}

@app.delete("/settings/defaults")
def clear_default_settings():
    """Go back to the app's own defaults for new chats"""
    return {"settings": chat_manager.clear_default_settings(), "saved": False}

@app.get("/chats/{chat_id}/config")
def read_chat_config(chat_id: str):
    """A chat's configuration"""
    resolve_chat_paths(chat_id)
    return chat_manager.get_config(chat_id)

@app.put("/chats/{chat_id}/config")
def write_chat_config(chat_id: str, values: Dict[str, Any] = Body(...)):
    """Change a chat's settings: send all of them or just the ones that change. A 422 lists each one that is wrong."""
    resolve_chat_paths(chat_id)
    before = chat_manager.get_config(chat_id)
    config = chat_manager.update_config(chat_id, lambda current: _checked(values, current))
    if config["permission_mode"] != before["permission_mode"]:
        approvals.forget_chat(chat_id)       # "allow for this chat" belongs to the mode it was given in
    return config

@app.post("/chats/{chat_id}/config/reset")
def reset_chat_config(chat_id: str, body: Dict[str, Any] = Body(default={})):
    """Put settings back to the defaults for new chats: all of them, or just the `keys` given"""
    resolve_chat_paths(chat_id)
    keys = body.get("keys")
    if keys is not None and (not isinstance(keys, list) or any(k not in settings_schema.FIELDS_BY_KEY for k in keys)):
        raise HTTPException(status_code=422, detail=[{"field": "keys", "message": "must be a list of setting names"}])
    before = chat_manager.get_config(chat_id)
    config = chat_manager.reset_config(chat_id, keys)
    if config["permission_mode"] != before["permission_mode"]:
        approvals.forget_chat(chat_id)
    return config

@app.get("/chats/{chat_id}/config/export")
def export_chat_config(chat_id: str):
    """A chat's settings as a file that can be imported into another chat (PUT /chats/{id}/config)"""
    resolve_chat_paths(chat_id)
    config = chat_manager.get_config(chat_id)
    return JSONResponse({"athena_settings": 1, "settings": config},
                        headers={"Content-Disposition": 'attachment; filename="athena-settings.json"'})


# --- Per-chat document database ---

@app.get("/chats/{chat_id}/database/status")
def database_status(chat_id: str):
    """Get the current database status for a chat"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    return get_database_status(chroma_db_path, files_path)

@app.post("/chats/{chat_id}/database/reset")
def reset_database(chat_id: str):
    """Wipe a chat's documents, keeping the chat itself"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    refuse_while_processing(chat_id)
    with reporting("reset database"):
        for folder in (chroma_db_path, files_path):
            if os.path.exists(folder):
                shutil.rmtree(folder)
        clear_vectorstore_cache()
        os.makedirs(files_path, exist_ok=True)
        index_state.clear(chroma_db_path)
    return StatusResponse(status="success", message="database reset successfully")

# --- How the documents were indexed, and rebuilding them with other chunking (see index_state.py) ---

def index_report(chat_id: str) -> Dict[str, Any]:
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    documents = list_documents(chroma_db_path, files_path) if has_documents(chroma_db_path) else []
    report = index_state.status(chroma_db_path, files_path, chat_manager.get_config(chat_id), [d["name"] for d in documents])
    report["chunks"] = sum(d["chunk_count"] for d in documents)
    report["job"] = document_jobs.running_job(chat_id)      # what to ask /documents/upload/status about
    report["rebuilding"] = report["job"] is not None
    return report

@app.get("/chats/{chat_id}/index")
def read_index(chat_id: str):
    """How the chat's documents were chunked, whether that matches its settings, and what a rebuild would cost"""
    return index_report(chat_id)

@app.post("/chats/{chat_id}/index/rebuild")
def rebuild_index(chat_id: str, background_tasks: BackgroundTasks):
    """Re-chunk and re-embed every document under the chat's current chunking settings, in the background"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    refuse_while_processing(chat_id)
    documents = list_documents(chroma_db_path, files_path) if has_documents(chroma_db_path) else []
    if not documents:
        raise HTTPException(status_code=400, detail="there are no documents to rebuild")
    lost = [d["name"] for d in documents if not os.path.exists(os.path.join(files_path, f"{d['name']}.md"))]
    if lost:
        raise HTTPException(status_code=409, detail="the stored text of " + ", ".join(lost) + " is gone, so it can't be re-chunked. "
                            "upload it again, or remove it.")
    settings = chat_manager.get_config(chat_id)
    upload_id = document_jobs.new_job(chat_id, pstatus.INDEXING, len(documents), kind=document_jobs.REBUILD)
    background_tasks.add_task(reindex_background, upload_id, chroma_db_path, files_path, settings)
    return UploadResponse(upload_id=upload_id, status="processing", message=f"rebuilding the index for {len(documents)} document(s)")

@app.get("/chats/{chat_id}/prompt")
def read_prompt(chat_id: str):
    """The system prompt and tools the next reply starts from, under the chat's settings"""
    resolve_chat_paths(chat_id)
    return preview_prompt(chat_id, chat_manager.get_config(chat_id))


class RetrievalPreviewRequest(BaseModel):
    query: str
    settings: Dict[str, Any] = {}           # settings to try, over the chat's own (not saved)
    compare: bool = False                   # also run with the chat's saved settings, for a side-by-side


@app.post("/chats/{chat_id}/retrieval/preview")
def retrieval_preview(chat_id: str, request: RetrievalPreviewRequest):
    """
    Run a search with draft settings and show what the model would read, without answering anything.
    The chat's settings are not changed. Searches that rewrite, expand or rerank use the model, as a reply would.
    """
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail=[{"field": "query", "message": "type something to search for"}])
    if len(query) > 2000:
        raise HTTPException(status_code=422, detail=[{"field": "query", "message": "that is longer than 2000 characters"}])
    if not has_documents(chroma_db_path):
        raise HTTPException(status_code=400, detail="there are no documents in this chat to search")
    saved = chat_manager.get_config(chat_id)
    draft = _checked(request.settings, saved)
    try:
        body = {"draft": preview_retrieval(chroma_db_path, files_path, query, draft)}
        if request.compare:
            body["saved"] = preview_retrieval(chroma_db_path, files_path, query, saved)
    except Exception as e:
        log.exception("a retrieval preview failed")
        raise HTTPException(status_code=500, detail=f"the search failed: {classify_llm_error(e)[1]}")
    body["changed"] = [key for key in settings_schema.FIELDS_BY_KEY if draft.get(key) != saved.get(key)]
    return body


@app.get("/chats/{chat_id}/documents")
def get_documents(chat_id: str):
    """List indexed documents with chunk counts and upload dates"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    with reporting("list documents"):
        return [DocumentInfo(**doc) for doc in list_documents(chroma_db_path, files_path)]

@app.get("/chats/{chat_id}/documents/{name}/content")
def get_document_content(chat_id: str, name: str):
    """Get the raw markdown content of a document, for citation highlighting"""
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="invalid document name")
    _, files_path = resolve_chat_paths(chat_id)
    path = os.path.join(files_path, f"{name}.md")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"document not found: {name}")
    with reporting("read document"), open(path, "r", encoding="utf-8") as f:
        return {"name": name, "content": f.read()}

@app.delete("/chats/{chat_id}/documents/{name}")
def remove_document(chat_id: str, name: str):
    """Delete a single document from the index"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    refuse_while_processing(chat_id)
    with reporting("delete document"):
        if not delete_document(name, chroma_db_path, files_path):
            raise HTTPException(status_code=404, detail=f"document not found: {name}")
        index_state.forget(chroma_db_path, f"{name}.md")
    return StatusResponse(status="success", message=f"deleted {name}")

# --- Chunked, resumable uploads ---
#
# The browser announces a file, sends it in pieces (each at an explicit offset),
# and asks for the batch to be processed once every file has fully arrived. A
# broken upload picks up where the server's stored count says it stopped.

def upload_http_error(e: "uploads.UploadError") -> HTTPException:
    return HTTPException(status_code=e.status, detail=e.detail())


async def read_limited_body(request: Request, limit: int) -> bytes:
    """The request body, refusing to buffer more than `limit` bytes whatever the client claims."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise uploads.UploadError(413, "that chunk is too big", "chunk_too_big")
    body = bytearray()
    async for piece in request.stream():
        body.extend(piece)
        if len(body) > limit:
            raise uploads.UploadError(413, "that chunk is too big", "chunk_too_big")
    return bytes(body)


@app.post("/chats/{chat_id}/uploads")
def create_upload_session(chat_id: str, request: CreateUploadRequest):
    """Start uploading a file, or resume an unfinished upload of the same file"""
    resolve_chat_paths(chat_id)
    try:
        return uploads.create_session(chat_id, request.filename, request.size, request.last_modified)
    except uploads.UploadError as e:
        raise upload_http_error(e)


@app.get("/chats/{chat_id}/uploads")
def list_upload_sessions(chat_id: str):
    """Unfinished uploads in a chat, with how much of each the server has"""
    resolve_chat_paths(chat_id)
    uploads.cleanup_stale(chat_id)
    return {"uploads": [uploads.get_session(chat_id, meta["id"]) for meta in uploads.list_sessions(chat_id)]}


@app.post("/chats/{chat_id}/uploads/process")
def process_uploads(chat_id: str, request: ProcessUploadsRequest, background_tasks: BackgroundTasks):
    """Move fully uploaded files into the chat and process them in the background"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    upload_id = document_jobs.new_job(chat_id, pstatus.CONVERTING, len(set(request.upload_ids)), progress=10,
                                      message="queued for processing")
    try:
        stored = uploads.finalize(chat_id, request.upload_ids, document_jobs.staging_folder(chat_id, upload_id))
    except BaseException as e:
        upload_progress.pop(upload_id, None)        # nothing was started
        if isinstance(e, uploads.UploadError):
            raise upload_http_error(e)
        raise
    upload_progress[upload_id]["files"] = [name for _, name in stored]
    background_tasks.add_task(process_documents_background, upload_id, [path for path, _ in stored],
                              chroma_db_path, files_path)
    return UploadResponse(
        upload_id=upload_id,
        status="processing",
        message=f"received {len(stored)} files, processing in background"
    )


@app.get("/chats/{chat_id}/uploads/{upload_id}")
def read_upload_session(chat_id: str, upload_id: str):
    """How much of an upload the server has stored (to resume from)"""
    resolve_chat_paths(chat_id)
    try:
        session = uploads.get_session(chat_id, upload_id)
    except uploads.UploadError as e:
        raise upload_http_error(e)
    if not session:
        raise HTTPException(status_code=404, detail={"message": "upload not found", "code": "not_found"})
    return session


@app.put("/chats/{chat_id}/uploads/{upload_id}")
async def put_upload_chunk(chat_id: str, upload_id: str, request: Request, offset: int = Query(ge=0)):
    """Store the next chunk of an upload; `offset` must equal the bytes already stored"""
    resolve_chat_paths(chat_id)
    try:
        data = await read_limited_body(request, uploads.MAX_CHUNK_BYTES)
        # Off the event loop: it waits for the disk
        return await run_in_threadpool(uploads.append_chunk, chat_id, upload_id, offset, data, request.headers.get("x-chunk-sha256"))
    except uploads.UploadError as e:
        raise upload_http_error(e)


@app.delete("/chats/{chat_id}/uploads/{upload_id}")
def abort_upload_session(chat_id: str, upload_id: str):
    """Cancel an upload and discard what was stored"""
    resolve_chat_paths(chat_id)
    try:
        uploads.abort(chat_id, upload_id)
    except uploads.UploadError as e:
        raise upload_http_error(e)
    return {"status": "success"}


def job_report(upload_id: str) -> UploadProgress:
    progress_data = upload_progress.get(upload_id)
    if progress_data is None:
        raise HTTPException(status_code=404, detail="upload not found")
    return UploadProgress(
        upload_id=upload_id,
        status=progress_data["status"],
        progress=progress_data["progress"],
        message=progress_data["message"],
        current_file=progress_data.get("current_file"),
        total_files=progress_data["total_files"],
        processed_files=progress_data["processed_files"],
        files=progress_data.get("files", []),
        stopping=progress_data.get("stopping"),
        stoppable=document_jobs.stoppable(progress_data),
    )


@app.get("/documents/upload/status/{upload_id}")
async def get_upload_status(upload_id: str):
    """Get the status of an upload/processing job"""
    return job_report(upload_id)


@app.get("/chats/{chat_id}/documents/processing")
def list_processing(chat_id: str):
    """The chat's uploads that are being processed or are paused, so a page that was reloaded can show them again"""
    resolve_chat_paths(chat_id)
    return {"jobs": [job_report(job_id) for job_id in document_jobs.uploads_in(chat_id)]}


@app.post("/documents/upload/{upload_id}/{action}")
def control_upload(upload_id: str, action: Literal["pause", "resume", "cancel"], background_tasks: BackgroundTasks):
    """
    Pause, resume or cancel the processing of an upload. A running job stops at its next checkpoint: until then its
    status says what it was asked in `stopping`. 409 once it's too late.
    """
    try:
        if action == "pause":
            document_jobs.pause(upload_id)
        elif action == "cancel":
            document_jobs.cancel(upload_id)
        else:
            work = document_jobs.resume(upload_id)
            if work:
                background_tasks.add_task(process_documents_background, upload_id, *work)
    except KeyError:
        raise HTTPException(status_code=404, detail="upload not found")
    except document_jobs.CannotStop as error:
        raise HTTPException(status_code=409, detail=str(error))
    return job_report(upload_id)

def sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


@app.post("/chats/{chat_id}/qa/chat/stream")
def qa_chat_stream(chat_id: str, message: ChatMessage):
    """Process a chat message, streaming the response as server-sent events"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    config = chat_manager.get_config(chat_id)
    use_agent = config["agent_enabled"]
    if not use_agent and not has_documents(chroma_db_path):
        raise HTTPException(status_code=400, detail="no database found. upload documents first.")

    # Logged for whoever runs the server; what looks like a key is masked
    log.info("%s request in chat %s: %s", "agent" if use_agent else "classic", chat_id, redact(message.content))
    history = context_manager.build_history(chat_id)

    # A plain (sync) generator: Starlette iterates it in a worker thread, so
    # model calls, tools and waits for the user's approval never block the
    # server's event loop.
    # The server saves the question and the reply as they happen (turns.py), so closing the page
    # mid-reply keeps what was written. The first event tells the browser it no longer needs to.
    recorder = TurnRecorder(chat_id, message.content)
    recorder.begin()

    def event_stream():
        def out(event):
            recorder.apply(event)
            return sse(event)

        # Everything, the first event included, is inside this try, so closing the generator at any point settles
        # the saved reply. A browser that goes away doesn't close it promptly, though (Starlette just stops
        # asking, and the generator is only closed whenever it is garbage collected), which is why the response
        # also settles the reply itself, below.
        try:
            yield sse({"type": "started"})
            try:
                if use_agent:
                    fell_back = False
                    for event in run_agent(chat_id, message.content, history, config):
                        if event["type"] == "fallback":
                            fell_back = True
                            break
                        yield out(event)
                    if not fell_back:
                        return
                    yield out({"type": "notice", "message": "this model can't use tools, so Athena answered in classic mode."})
                for event in classic_events(chat_id, message.content, history, chroma_db_path, files_path):
                    yield out(event)
            except Exception as e:
                log.exception("a reply failed")
                code, message_text = classify_llm_error(e)
                recorder.fail(message_text, code)
                yield sse({"type": "error", "message": message_text, "code": code})
        finally:
            recorder.interrupted()      # a no-op once the turn has ended; otherwise the browser went away
            if recorder.completed:
                titles.schedule(chat_id, message.content, recorder.reply["content"])    # a chat with no name yet gets one

    return StreamingResponse(
        event_stream(),
        background=BackgroundTask(recorder.interrupted),     # runs once the response is over, finished or dropped
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )


class ResearchRequest(BaseModel):
    topic: str


@app.post("/chats/{chat_id}/research")
def start_research_job(chat_id: str, request: ResearchRequest):
    """Start a background research job on a topic"""
    resolve_chat_paths(chat_id)
    try:
        return research.start_research(chat_id, request.topic, classify_llm_error)
    except research.AlreadyRunning as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/chats/{chat_id}/research/{job_id}")
def read_research_job(chat_id: str, job_id: str):
    """A research job's progress and, when finished, its report"""
    resolve_chat_paths(chat_id)
    job = research.get_job(chat_id, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="research job not found")
    return job


@app.post("/chats/{chat_id}/research/{job_id}/cancel")
def cancel_research_job(chat_id: str, job_id: str):
    """Stop a running research job"""
    resolve_chat_paths(chat_id)
    if not research.cancel_job(chat_id, job_id):
        raise HTTPException(status_code=404, detail="no running research job with that id")
    return {"status": "success"}


class PermissionDecision(BaseModel):
    approve: bool
    # "chat": yes for every call of this kind in this chat from now on (not honoured for risky code)
    scope: Literal["once", "chat"] = "once"

@app.post("/chats/{chat_id}/agent/permissions/{request_id}")
def decide_permission(chat_id: str, request_id: str, decision: PermissionDecision):
    """Approve or deny a pending request from the agent (e.g. to run code)"""
    resolve_chat_paths(chat_id)
    if not agent_tools.resolve_permission_request(chat_id, request_id, decision.approve, remember=decision.scope == "chat"):
        raise HTTPException(status_code=404, detail="that request has expired or was already answered")
    return {"status": "success"}


# --- The built web app ---
# When `npm run build` has produced frontend/build, the backend serves the app
# itself, so Athena is one process instead of a Node dev server plus an API.

FRONTEND_BUILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend", "build")
_API_PREFIXES = {"chats", "settings", "documents", "runtime", "health", "docs", "redoc", "openapi.json"}
_NO_CACHE = {"Cache-Control": "no-cache"}
_FOREVER = {"Cache-Control": "public, max-age=31536000, immutable"}   # build/static/* has the content hash in its name


def _frontend_file(path: str) -> Optional[str]:
    """A file inside the build folder, or None. Anything that resolves outside it is refused."""
    root = os.path.realpath(FRONTEND_BUILD)
    candidate = os.path.realpath(os.path.join(root, path))
    if candidate != root and not candidate.startswith(root + os.sep):
        return None
    return candidate if os.path.isfile(candidate) else None


# Registered last, so every API route above wins; only paths nothing else handled land here
@app.get("/{path:path}", include_in_schema=False)
async def frontend(path: str):
    if path.split("/")[0] in _API_PREFIXES:
        raise HTTPException(status_code=404, detail="not found")
    file = _frontend_file(path)
    if file:
        return FileResponse(file, headers=_FOREVER if path.startswith("static/") else _NO_CACHE)
    index = _frontend_file("index.html")
    if not index:
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(index, headers=_NO_CACHE)       # a page of the single-page app, e.g. a reload on a deep link


if __name__ == "__main__":
    import uvicorn
    os.makedirs(chat_manager.CHATS_ROOT, exist_ok=True)
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
