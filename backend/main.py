from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Request, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field
from typing import Any, List, Optional, Dict, Literal
import os
import shutil
import time
import json
import traceback
import sys
import uuid

# Add the app directory to the path to import existing modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'app'))

from pdf_converter import pdf_to_markdown
from retrieval import ConfiguredRetriever, context_text, preview as preview_retrieval
from document_processor import index_documents, list_documents, delete_document, has_documents, clear_vectorstore_cache
from qa_workflow import build_graph as build_qa_graph
import chat_manager
import index_state
import settings_schema
import context_manager
import branches
import agent_tools
import approvals
import research
import uploads
import processing_status as pstatus
import ollama_runner
import titles
from agent import preview_prompt, run_agent
from turns import TurnRecorder, settle_interrupted_replies
from redaction import redact
import llm_config
import llm_errors

app = FastAPI(title="AI Assistant API", version="1.0.0")

# CORS middleware to allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload progress tracking - upload_id is globally unique (uuid4), so this
# doesn't need to be scoped by chat_id to work correctly. Each entry also
# records which chat it belongs to, so create_chat() can refuse to clone a
# chat that's mid-upload.
upload_progress: Dict[str, Dict] = {}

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

class ChatResponse(BaseModel):
    content: str
    response_time: float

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

def in_progress_upload_chat_ids():
    """Chat ids with an upload currently converting/indexing/uploading"""
    return {
        v["chat_id"] for v in upload_progress.values()
        if v.get("chat_id") and pstatus.is_active(v)
    }

def resolve_chat_paths(chat_id: str):
    """get_chat_paths, translating a missing chat into a 404"""
    try:
        return chat_manager.get_chat_paths(chat_id)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"chat not found: {chat_id}")

def classify_llm_error(error: Exception):
    """
    Sort an LLM provider failure into a code the UI can act on, plus a plain-language message (see
    llm_errors.py for the codes and what each one means for retrying).
    """
    failure = llm_errors.classify(error, llm_config.get_model_info()["provider"], sys.executable)
    return failure.code, failure.message

def describe_llm_error(error: Exception) -> str:
    """Just the plain-language message from classify_llm_error"""
    return classify_llm_error(error)[1]

def settings_of_job(upload_id: str) -> Dict[str, Any]:
    """The chat settings a background job works under (the app's defaults for a job with no chat)"""
    chat_id = upload_progress.get(upload_id, {}).get("chat_id")
    try:
        return chat_manager.get_config(chat_id) if chat_id else settings_schema.defaults()
    except ValueError:
        return settings_schema.defaults()

def indexing_options(settings: Dict[str, Any]) -> Dict[str, Any]:
    """index_documents' arguments for a chat's chunking settings"""
    return {"chunk_size": settings["chunk_size"], "chunk_overlap": settings["chunk_overlap"],
            "splitter": settings["chunk_splitter"], "summary_line": settings["chunk_summary_line"]}

def process_documents_background(upload_id: str, file_paths: List[str], chroma_db_path: str, files_path: str):
    """Background task to process uploaded documents"""
    stage = pstatus.CONVERTING
    try:
        total_files = len(file_paths)
        print(f"\n=== BACKGROUND PROCESSING START (ID: {upload_id}) ===")

        # Stage 1: Convert PDFs to markdown
        upload_progress[upload_id].update({
            "status": pstatus.CONVERTING,
            "progress": 10,
            "message": "converting PDFs to markdown",
            "current_file": None,
            "processed_files": 0
        })

        print("Converting PDFs to markdown...")
        conversion_start = time.time()
        for i, pdf_path in enumerate(file_paths):
            filename = os.path.basename(pdf_path)
            print(f"Converting PDF {i+1}/{total_files}: {filename}")

            upload_progress[upload_id]["current_file"] = filename
            upload_progress[upload_id]["processed_files"] = i
            upload_progress[upload_id]["progress"] = 10 + int((i / total_files) * 40)

            pdf_to_markdown(pdf_path, output_dir=files_path)
            print(f"  - Converted: {filename}")

        conversion_time = time.time() - conversion_start
        print(f"PDF conversion completed in {conversion_time:.3f}s")

        # Stage 2: Build vector database
        stage = pstatus.INDEXING
        upload_progress[upload_id].update({
            "status": pstatus.INDEXING,
            "progress": 50,
            "message": "building vector database",
            "current_file": None,
            "processed_files": total_files
        })

        def indexing_progress(current_chunk, total_chunks, file_name):
            pct = int((current_chunk / total_chunks) * 40) if total_chunks else 0
            upload_progress[upload_id].update({
                "status": pstatus.INDEXING,
                "progress": 50 + pct,
                "message": f"summarizing chunk {current_chunk}/{total_chunks}",
                "current_file": file_name,
                "processed_files": total_files
            })

        print("Building vector database...")
        db_start = time.time()
        settings = settings_of_job(upload_id)
        index_documents(files_path, chroma_db_path, progress_callback=indexing_progress, **indexing_options(settings))
        index_state.record(chroma_db_path, [os.path.basename(p).replace(".pdf", ".md") for p in file_paths], settings)
        db_time = time.time() - db_start
        print(f"Vector database updated in {db_time:.3f}s")

        # Stage 3: Cleanup - delete PDF files to save storage
        stage = pstatus.CLEANUP
        upload_progress[upload_id].update({
            "status": pstatus.CLEANUP,
            "progress": 90,
            "message": "cleaning up temporary files",
            "current_file": None,
            "processed_files": total_files
        })

        print("Cleaning up PDF files...")
        cleanup_start = time.time()
        deleted_count = 0
        for pdf_path in file_paths:
            try:
                if os.path.exists(pdf_path):
                    file_size = os.path.getsize(pdf_path)
                    os.remove(pdf_path)
                    deleted_count += 1
                    print(f"  - Deleted: {os.path.basename(pdf_path)} ({file_size:,} bytes)")
            except Exception as e:
                print(f"  - Warning: Could not delete {os.path.basename(pdf_path)}: {str(e)}")

        cleanup_time = time.time() - cleanup_start
        print(f"Cleanup completed in {cleanup_time:.3f}s ({deleted_count}/{total_files} files deleted)")

        # Complete
        upload_progress[upload_id].update({
            "status": pstatus.COMPLETED,
            "progress": 100,
            "message": f"successfully processed {total_files} files",
            "current_file": None,
            "processed_files": total_files
        })
        pstatus.finish(upload_progress[upload_id])

        print(f"=== BACKGROUND PROCESSING COMPLETE (ID: {upload_id}) ===\n")

    except Exception as e:
        print(f"ERROR in background processing: {str(e)}")
        traceback.print_exc()
        # Keep how far it got, and say which stage failed
        upload_progress[upload_id].update({
            "status": pstatus.ERROR,
            "message": pstatus.failure_message(stage, e),
            "current_file": None,
        })
        pstatus.finish(upload_progress[upload_id])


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
async def get_api_key_status():
    """Report which provider is active and each cloud provider's key state"""
    return api_key_status()

@app.post("/settings/api-key")
async def set_api_key(request: SetApiKeyRequest):
    """Set (or replace) a provider's API key and switch to it, applied immediately without a restart"""
    key = request.api_key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="api_key cannot be empty")
    # The two providers' keys are easy to paste into the wrong box
    if request.provider == "anthropic" and not key.startswith("sk-ant-"):
        raise HTTPException(status_code=400, detail="that doesn't look like a Claude key. they start with sk-ant-")
    if request.provider == "openai" and key.startswith("sk-ant-"):
        raise HTTPException(status_code=400, detail="that's a Claude key. add it under Claude instead")
    try:
        llm_config.set_api_key(key, request.provider)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to save api key: {str(e)}")
    return api_key_status()

@app.delete("/settings/api-key")
async def remove_api_key(provider: Optional[Literal["openai", "anthropic"]] = None):
    """Remove a provider's key (the active one by default); another provider with a key, or local Ollama, takes over immediately"""
    try:
        llm_config.clear_api_key(provider)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to remove api key: {str(e)}")
    return api_key_status()

@app.post("/settings/provider")
async def set_provider(request: SetProviderRequest):
    """Choose which provider answers: OpenAI, Claude, or local Ollama (keys are kept either way)"""
    try:
        llm_config.set_active_provider(request.provider)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to switch provider: {str(e)}")
    return api_key_status()


@app.get("/settings/ollama-models")
async def get_ollama_models():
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
async def set_ollama_model(request: SetOllamaModelRequest):
    """Choose which installed Ollama model answers"""
    try:
        llm_config.set_ollama_model(request.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to save model: {str(e)}")
    return api_key_status()


# --- Chat management ---

@app.get("/chats")
async def get_chats():
    """List all chats with their document counts"""
    try:
        return [ChatInfo(**c) for c in chat_manager.list_chats()]
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to list chats: {str(e)}")

@app.get("/chats/search")
def search_chats(q: str = ""):
    """Search chat names and message text (every word of `q` must appear)"""
    query = q.strip()[:200]
    return {"query": query, "results": chat_manager.search_chats(query)}

@app.post("/chats")
async def create_chat(request: CreateChatRequest):
    """Create a new chat, empty or cloned from an existing one's documents"""
    try:
        chat = chat_manager.create_chat(
            request.name,
            copy_from=request.copy_from,
            in_progress_upload_chat_ids=in_progress_upload_chat_ids()
        )
        return ChatInfo(**chat)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to create chat: {str(e)}")

@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, request: RenameChatRequest):
    """Rename a chat"""
    try:
        chat_manager.rename_chat(chat_id, request.name)
        chat = next(c for c in chat_manager.list_chats() if c["id"] == chat_id)
    except ValueError as e:
        raise HTTPException(status_code=404 if "not found" in str(e) else 400, detail=str(e))
    return ChatInfo(**chat)

@app.post("/chats/{chat_id}/branch")
def branch_chat(chat_id: str, request: Optional[BranchRequest] = None):
    """Fork a chat: the branch carries on from a snapshot of its messages, memory and documents"""
    request = request or BranchRequest()
    try:
        chat = branches.create_branch(
            chat_id, request.name, request.at_index,
            in_progress_upload_chat_ids=in_progress_upload_chat_ids(),
        )
    except ValueError as e:
        raise HTTPException(status_code=404 if "not found" in str(e) else 400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to branch chat: {str(e)}")
    return ChatInfo(**chat)

@app.post("/chats/{chat_id}/merge")
def merge_branch(chat_id: str, request: MergeRequest):
    """Merge a branch back into the chat it came from"""
    resolve_chat_paths(chat_id)
    try:
        return branches.merge_into_parent(
            chat_id, request.mode, request.message_indexes, request.focus, request.delete_branch
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        code, message_text = classify_llm_error(e)
        raise HTTPException(status_code=500, detail={"message": f"failed to merge branch: {message_text}", "code": code})

@app.delete("/chats/{chat_id}")
async def remove_chat(chat_id: str):
    """Delete a chat and all its documents"""
    try:
        deleted = chat_manager.delete_chat(chat_id)
        approvals.forget_chat(chat_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"chat not found: {chat_id}")
        return StatusResponse(status="success", message=f"deleted chat {chat_id}")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to delete chat: {str(e)}")

@app.get("/chats/{chat_id}/messages")
async def get_messages(chat_id: str):
    """Load a chat's persisted conversation history"""
    try:
        return {"messages": chat_manager.get_messages(chat_id)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to load messages: {str(e)}")

@app.put("/chats/{chat_id}/messages")
async def save_messages(chat_id: str, request: SaveMessagesRequest):
    """Persist a chat's full conversation history"""
    try:
        chat_manager.save_messages(chat_id, request.messages)
        return StatusResponse(status="success", message="messages saved")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to save messages: {str(e)}")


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
    try:
        result = context_manager.compact(chat_id, request.focus if request else "")
    except Exception as e:
        traceback.print_exc()
        code, message_text = classify_llm_error(e)
        raise HTTPException(status_code=500, detail={"message": f"failed to compact context: {message_text}", "code": code})
    return {**result, "entries": chat_manager.get_context(chat_id), "usage": context_manager.usage(chat_id)}

@app.post("/chats/{chat_id}/context/keep")
def keep_context(chat_id: str, request: KeepContextRequest):
    """Narrow a chat's context to what concerns one topic"""
    resolve_chat_paths(chat_id)
    topic = request.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="topic is required")
    try:
        result = context_manager.keep_only(chat_id, topic)
    except Exception as e:
        traceback.print_exc()
        code, message_text = classify_llm_error(e)
        raise HTTPException(status_code=500, detail={"message": f"failed to narrow context: {message_text}", "code": code})
    return {**result, "entries": chat_manager.get_context(chat_id), "usage": context_manager.usage(chat_id)}

@app.post("/chats/{chat_id}/context/fold")
def fold_context(chat_id: str):
    """Fold the exchanges that no longer fit the window into the summary"""
    resolve_chat_paths(chat_id)
    try:
        result = context_manager.compact_overflow(chat_id)
    except Exception as e:
        traceback.print_exc()
        code, message_text = classify_llm_error(e)
        raise HTTPException(status_code=500, detail={"message": f"failed to summarize older context: {message_text}", "code": code})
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
    try:
        result = context_manager.forget(chat_id, topic)
    except Exception as e:
        traceback.print_exc()
        code, message_text = classify_llm_error(e)
        raise HTTPException(status_code=500, detail={"message": f"failed to remove from context: {message_text}", "code": code})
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
    current = chat_manager.get_config(chat_id)
    config = _checked(values, current)
    if config["permission_mode"] != current["permission_mode"]:
        approvals.forget_chat(chat_id)       # "allow for this chat" belongs to the mode it was given in
    return chat_manager.save_config(chat_id, config)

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
async def database_status(chat_id: str):
    """Get the current database status for a chat"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    return get_database_status(chroma_db_path, files_path)

@app.post("/chats/{chat_id}/database/reset")
async def reset_database(chat_id: str):
    """Wipe a chat's documents, keeping the chat itself"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    try:
        if os.path.exists(chroma_db_path):
            shutil.rmtree(chroma_db_path)
            clear_vectorstore_cache()
        if os.path.exists(files_path):
            shutil.rmtree(files_path)
        os.makedirs(files_path, exist_ok=True)
        index_state.clear(chroma_db_path)
        return StatusResponse(status="success", message="database reset successfully")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"failed to reset database: {str(e)}")

# --- How the documents were indexed, and rebuilding them with other chunking (see index_state.py) ---

def reindex_background(upload_id: str, chroma_db_path: str, files_path: str, settings: Dict[str, Any]):
    """
    Rebuild a chat's index from its stored Markdown files under its current chunking settings. The new index is built
    beside the old one and swapped in only once it is complete, so a failure (or a closed laptop) leaves the old
    index exactly as it was.
    """
    building, retired = chroma_db_path + ".new", chroma_db_path + ".old"
    try:
        print(f"\n=== REINDEX START (ID: {upload_id}) ===")
        for leftover in (building, retired):
            shutil.rmtree(leftover, ignore_errors=True)
        total_files = upload_progress[upload_id]["total_files"]
        upload_progress[upload_id].update({"status": pstatus.INDEXING, "progress": 5, "message": "rebuilding the index",
                                           "current_file": None, "processed_files": total_files})

        def progress(current_chunk, total_chunks, file_name):
            upload_progress[upload_id].update({
                "status": pstatus.INDEXING, "progress": 5 + (int((current_chunk / total_chunks) * 85) if total_chunks else 0),
                "message": f"chunk {current_chunk}/{total_chunks}", "current_file": file_name})

        index_documents(files_path, building, progress_callback=progress, **indexing_options(settings))
        upload_progress[upload_id].update({"status": pstatus.CLEANUP, "progress": 95, "message": "switching to the new index"})
        clear_vectorstore_cache()
        if os.path.exists(chroma_db_path):
            os.rename(chroma_db_path, retired)
        os.rename(building, chroma_db_path)
        clear_vectorstore_cache()
        shutil.rmtree(retired, ignore_errors=True)
        index_state.record(chroma_db_path, [f for f in os.listdir(files_path) if f.endswith(".md")], settings)
        upload_progress[upload_id].update({"status": pstatus.COMPLETED, "progress": 100, "message": "the index was rebuilt",
                                           "current_file": None})
        pstatus.finish(upload_progress[upload_id])
        print(f"=== REINDEX COMPLETE (ID: {upload_id}) ===\n")
    except Exception as e:
        print(f"ERROR rebuilding the index: {e}")
        traceback.print_exc()
        shutil.rmtree(building, ignore_errors=True)
        if not os.path.exists(chroma_db_path) and os.path.exists(retired):
            os.rename(retired, chroma_db_path)          # the swap itself failed half way: put the old one back
            clear_vectorstore_cache()
        upload_progress[upload_id].update({
            "status": pstatus.ERROR,
            "message": pstatus.failure_message(pstatus.INDEXING, e) + " (the old index is unchanged)",
            "current_file": None})
        pstatus.finish(upload_progress[upload_id])

def index_report(chat_id: str) -> Dict[str, Any]:
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    documents = list_documents(chroma_db_path, files_path) if has_documents(chroma_db_path) else []
    report = index_state.status(chroma_db_path, files_path, chat_manager.get_config(chat_id), [d["name"] for d in documents])
    report["chunks"] = sum(d["chunk_count"] for d in documents)
    report["rebuilding"] = chat_id in in_progress_upload_chat_ids()
    return report

@app.get("/chats/{chat_id}/index")
def read_index(chat_id: str):
    """How the chat's documents were chunked, whether that matches its settings, and what a rebuild would cost"""
    return index_report(chat_id)

@app.post("/chats/{chat_id}/index/rebuild")
def rebuild_index(chat_id: str, background_tasks: BackgroundTasks):
    """Re-chunk and re-embed every document under the chat's current chunking settings, in the background"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    if chat_id in in_progress_upload_chat_ids():
        raise HTTPException(status_code=409, detail="documents are being processed for this chat. try again when that finishes.")
    documents = list_documents(chroma_db_path, files_path) if has_documents(chroma_db_path) else []
    if not documents:
        raise HTTPException(status_code=400, detail="there are no documents to rebuild")
    lost = [d["name"] for d in documents if not os.path.exists(os.path.join(files_path, f"{d['name']}.md"))]
    if lost:
        raise HTTPException(status_code=409, detail="the stored text of " + ", ".join(lost) + " is gone, so it can't be re-chunked. "
                            "upload it again, or remove it.")
    settings = chat_manager.get_config(chat_id)
    upload_id = str(uuid.uuid4())
    pstatus.prune(upload_progress)
    upload_progress[upload_id] = {"chat_id": chat_id, "status": pstatus.INDEXING, "progress": 0, "message": "queued",
                                  "current_file": None, "total_files": len(documents), "processed_files": 0}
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
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"the search failed: {describe_llm_error(e)}")
    body["changed"] = [key for key in settings_schema.FIELDS_BY_KEY if draft.get(key) != saved.get(key)]
    return body


@app.get("/chats/{chat_id}/documents")
async def get_documents(chat_id: str):
    """List indexed documents with chunk counts and upload dates"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    try:
        docs = list_documents(chroma_db_path, files_path)
        return [DocumentInfo(**doc) for doc in docs]
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to list documents: {str(e)}")

@app.get("/chats/{chat_id}/documents/{name}/content")
async def get_document_content(chat_id: str, name: str):
    """Get the raw markdown content of a document, for citation highlighting"""
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="invalid document name")
    _, files_path = resolve_chat_paths(chat_id)
    try:
        path = os.path.join(files_path, f"{name}.md")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail=f"document not found: {name}")
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        return {"name": name, "content": content}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to read document: {str(e)}")

@app.delete("/chats/{chat_id}/documents/{name}")
async def remove_document(chat_id: str, name: str):
    """Delete a single document from the index"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    try:
        deleted = delete_document(name, chroma_db_path, files_path)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"document not found: {name}")
        os.makedirs(files_path, exist_ok=True)
        index_state.forget(chroma_db_path, f"{name}.md")
        return StatusResponse(status="success", message=f"deleted {name}")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to delete document: {str(e)}")

@app.post("/chats/{chat_id}/documents/upload")
async def upload_documents(chat_id: str, background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    """Upload PDF documents to a chat and process in background"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    try:
        print(f"\n=== DOCUMENT UPLOAD START ===")
        print(f"Number of files received: {len(files)}")

        upload_start = time.time()
        os.makedirs(files_path, exist_ok=True)

        # Generate upload ID
        upload_id = str(uuid.uuid4())
        print(f"Upload ID: {upload_id}")

        # Initialize progress tracking
        pstatus.prune(upload_progress)
        upload_progress[upload_id] = {
            "chat_id": chat_id,
            "status": pstatus.UPLOADING,
            "progress": 0,
            "message": "receiving files",
            "current_file": None,
            "total_files": len(files),
            "processed_files": 0
        }

        # Save uploaded files
        uploaded_files = []
        for i, file in enumerate(files):
            print(f"Receiving file {i+1}/{len(files)}: {file.filename}")

            try:
                safe_name = uploads.sanitize_filename(file.filename)
            except uploads.UploadError as e:
                print(f"ERROR: Invalid file {file.filename}: {e.message}")
                raise HTTPException(status_code=e.status, detail=e.message)

            file_path = os.path.join(files_path, safe_name)
            file_size = 0
            with open(file_path, "wb") as f:
                content = await file.read()
                file_size = len(content)
                f.write(content)
            uploaded_files.append(file_path)

            # Update progress
            upload_progress[upload_id]["progress"] = int((i + 1) / len(files) * 10)
            upload_progress[upload_id]["current_file"] = file.filename
            print(f"  - Saved: {file.filename} ({file_size:,} bytes)")

        upload_time = time.time() - upload_start
        print(f"File upload completed in {upload_time:.3f}s")
        print(f"Starting background processing for {len(uploaded_files)} files")

        # Start background processing
        background_tasks.add_task(process_documents_background, upload_id, uploaded_files, chroma_db_path, files_path)

        return UploadResponse(
            upload_id=upload_id,
            status="processing",
            message=f"received {len(uploaded_files)} files, processing in background"
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"ERROR in upload_documents: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"failed to upload documents: {str(e)}")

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
    try:
        stored = uploads.finalize(chat_id, request.upload_ids, files_path)
    except uploads.UploadError as e:
        raise upload_http_error(e)

    upload_id = str(uuid.uuid4())
    pstatus.prune(upload_progress)
    upload_progress[upload_id] = {
        "chat_id": chat_id,
        "status": pstatus.CONVERTING,
        "progress": 10,
        "message": "queued for processing",
        "current_file": None,
        "total_files": len(stored),
        "processed_files": 0
    }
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
        return uploads.append_chunk(chat_id, upload_id, offset, data, request.headers.get("x-chunk-sha256"))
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


@app.on_event("startup")
def discard_stale_uploads():
    """Uploads abandoned for a day are cleared out whenever the server starts"""
    try:
        removed = uploads.cleanup_stale()
        if removed:
            print(f"Removed {removed} stale upload session(s)")
    except Exception as e:
        print(f"WARNING: stale upload cleanup failed: {e}")


@app.on_event("startup")
def discard_unfinished_branches():
    """A branch that was still being copied when the backend last stopped is incomplete: remove it"""
    try:
        removed = chat_manager.discard_unfinished_chats()
        if removed:
            print(f"Removed {removed} unfinished branch(es)")
    except Exception as e:
        print(f"WARNING: unfinished branch cleanup failed: {e}")


@app.on_event("startup")
def settle_interrupted_replies_at_startup():
    """A reply still marked as streaming belongs to a run the last process never finished: settle it"""
    try:
        settled = settle_interrupted_replies()
        if settled:
            print(f"Settled {settled} reply(ies) that were interrupted")
    except Exception as e:
        print(f"WARNING: settling interrupted replies failed: {e}")


@app.on_event("startup")
def settle_interrupted_research():
    """Research that was running when the backend last stopped can't still be running: record that"""
    try:
        settled = research.recover_interrupted()
        if settled:
            print(f"Marked {settled} interrupted research job(s)")
    except Exception as e:
        print(f"WARNING: research recovery failed: {e}")


@app.get("/documents/upload/status/{upload_id}")
async def get_upload_status(upload_id: str):
    """Get the status of an upload/processing job"""
    if upload_id not in upload_progress:
        raise HTTPException(status_code=404, detail="upload not found")

    progress_data = upload_progress[upload_id]
    return UploadProgress(
        upload_id=upload_id,
        status=progress_data["status"],
        progress=progress_data["progress"],
        message=progress_data["message"],
        current_file=progress_data.get("current_file"),
        total_files=progress_data["total_files"],
        processed_files=progress_data["processed_files"]
    )

@app.post("/chats/{chat_id}/qa/chat")
async def qa_chat(chat_id: str, message: ChatMessage):
    """Process Q&A chat message"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    try:
        print(f"\n=== QA CHAT REQUEST START ===")
        print(f"Question: {redact(message.content)}")
        history = context_manager.build_history(chat_id)
        print(f"Context: {len(history)} entries sent to the model")

        if not has_documents(chroma_db_path):
            print(f"ERROR: no documents indexed at {chroma_db_path}")
            raise HTTPException(status_code=400, detail="no database found. upload documents first.")

        start_time = time.time()
        print(f"Request start time: {start_time}")

        # Build QA graph with retriever
        print("Building QA graph and retriever...")
        retriever_start = time.time()
        config = chat_manager.get_config(chat_id)
        retriever = ConfiguredRetriever(chroma_db_path, config)
        app_graph = build_qa_graph(retriever, files_path, config)
        retriever_time = time.time() - retriever_start
        print(f"QA graph built in {retriever_time:.3f}s")

        inputs = {
            "question": message.content,
            "conversation_history": history
        }
        print(f"Graph inputs prepared: {inputs}")

        # Stream through the graph
        print("Starting graph execution...")
        graph_start = time.time()
        full_response = ""

        final_state = {}
        step_count = 0
        for output in app_graph.stream(inputs):
            step_count += 1
            print(f"Graph step {step_count}: {list(output.keys())}")
            for key, value in output.items():
                if key == "generate":
                    final_state = value
                    print(f"Final generation received (length: {len(value.get('generation', ''))} chars)")

        graph_time = time.time() - graph_start
        print(f"Graph execution completed in {graph_time:.3f}s ({step_count} steps)")

        if final_state:
            full_response = final_state.get("generation", "")
            print(f"Response extracted (length: {len(full_response)} chars)")

        if full_response:
            # The graph appends a "Sources:" block to the answer; keep it out of the stored context
            answer_text = full_response.split("\n\nSources:")[0].strip()
            if answer_text:
                context_manager.record_turn(chat_id, message.content, answer_text)

        if not full_response:
            full_response = "i couldn't generate a response. please try rephrasing your question."
            print("WARNING: No response generated, using fallback message")

        end_time = time.time()
        response_time = end_time - start_time
        print(f"Total request time: {response_time:.3f}s")
        print(f"=== QA CHAT REQUEST END ===\n")

        return ChatResponse(
            content=full_response,
            response_time=response_time
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"ERROR in qa_chat: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"chat processing failed: {describe_llm_error(e)}")

def sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def classic_events(chat_id: str, question: str, history, chroma_db_path: str, files_path: str = ""):
    """
    The classic pipeline as a stream of event dicts: retrieve, relevance-gate
    each chunk, then generate. Used when the agent is switched off or the
    model can't call tools. With no documents indexed it just chats.
    """
    start_time = time.time()
    config = chat_manager.get_config(chat_id)
    docs = []
    if has_documents(chroma_db_path):
        docs = ConfiguredRetriever(chroma_db_path, config).invoke(question)
        print(f"Retrieved {len(docs)} documents")

    # Relevance gate - retrieval always returns its top-k nearest neighbors
    # even when none of them are actually relevant (a "hello" greeting still
    # matches *something* in a homework PDF). Each retrieved chunk is checked
    # individually rather than all at once - see filter_relevant_documents -
    # and only the chunks that pass reach the generator and the sources.
    if docs:
        from llm_prompts import chain_args, get_relevance_checker
        from qa_workflow import filter_relevant_documents
        docs = filter_relevant_documents(question, docs, get_relevance_checker(**chain_args(config)))
        print(f"Relevance check: {len(docs)} chunk(s) kept")

    # The matched chunks are what get cited; the model reads the larger section around each one
    documents_text = context_text(docs, files_path, config, chroma_db_path) if files_path else "".join(doc.page_content for doc in docs)

    from llm_prompts import chain_args, get_generator
    response_content = ""
    for chunk in get_generator(**chain_args(config)).stream({
        "conversation_history": history,
        "document": documents_text,
        "question": question
    }):
        if chunk:
            response_content += chunk
            yield {"content": chunk, "type": "chunk"}

    # Only a fully finished answer joins the context; a response the user
    # cancels never gets here. A failure to save shouldn't cost the user the
    # answer they just watched stream in.
    if response_content.strip():
        try:
            context_manager.record_turn(chat_id, question, response_content)
        except Exception as e:
            print(f"WARNING: failed to record context: {e}")

    # One entry per retrieved chunk (not deduplicated by file) so the frontend
    # can cite and highlight every chunk that contributed to the answer
    from qa_workflow import get_sources_metadata
    sources = get_sources_metadata(docs)
    if sources:
        yield {"content": sources, "type": "sources"}

    if context_manager.maybe_auto_compact(chat_id):
        yield {"type": "notice", "message": "older messages were folded into the context summary."}
    yield {"type": "complete", "response_time": time.time() - start_time}


@app.post("/chats/{chat_id}/qa/chat/stream")
async def qa_chat_stream(chat_id: str, message: ChatMessage):
    """Process a chat message, streaming the response as server-sent events"""
    chroma_db_path, files_path = resolve_chat_paths(chat_id)
    config = chat_manager.get_config(chat_id)
    use_agent = config["agent_enabled"]
    if not use_agent and not has_documents(chroma_db_path):
        raise HTTPException(status_code=400, detail="no database found. upload documents first.")

    print(f"\n=== CHAT REQUEST ({'agent' if use_agent else 'classic'}): {redact(message.content)}")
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
                print(f"ERROR in chat stream: {redact(str(e))}")
                traceback.print_exc()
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
    except ValueError as e:
        raise HTTPException(status_code=409 if "already running" in str(e) else 400, detail=str(e))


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
_API_PREFIXES = {"chats", "settings", "documents", "health", "docs", "openapi.json"}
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
