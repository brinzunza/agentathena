"""
Background work on a chat's documents: turning uploaded PDFs into an index, and rebuilding that index.

A job's progress lives in `upload_progress`, a dict in this process that the browser polls (the states it goes
through are in processing_status.py). Jobs for one chat run one at a time, in the order they were asked for: two at
once could index a file twice, or swap away what the other had just added.

An upload's job can be paused, resumed and cancelled. The job stops at its next checkpoint (between pages, model calls
and batches of vectors) and puts the chat back as it was, so a paused job holds nothing up. What it had worked out is
kept in memory, and resuming runs the job again, going over that part quickly. Once it starts changing the index it is
moments from done and can't be stopped any more.
"""

import hashlib
import logging
import os
import shutil
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional

import chat_manager
import index_state
import processing_status as pstatus
import settings_schema
from document_processor import clear_vectorstore_cache, index_documents
from pdf_converter import markdown_name, pdf_to_markdown
from retrieval import utility_llm

log = logging.getLogger(__name__)

# job id -> {chat_id, kind, status, progress, message, current_file, total_files, processed_files, ...}, and:
#   stopping   "pause" or "cancel" once asked for, until the job gets to a checkpoint
#   saving     True from when the index is being changed: too late to stop
#   work       what process_documents_background was given, to start it again with
#   done       what it has worked out so far (see _Done)
upload_progress: Dict[str, Dict[str, Any]] = {}

UPLOAD, REBUILD = "upload", "rebuild"
PAUSE, CANCEL = "pause", "cancel"

_locks: Dict[str, threading.Lock] = {}
_deleted: set = set()           # chats deleted while a job of theirs was running
_guard = threading.Lock()


class ChatDeleted(Exception):
    """The chat a job was working for is gone."""


class Stopped(Exception):
    """The user asked for the job to be paused or cancelled."""


class CannotStop(Exception):
    """The job isn't in a state where what was asked makes sense. The message is written for the user."""


class _Done:
    """What a job has worked out so far, so that pausing it loses nothing slow."""

    def __init__(self):
        self.markdown: Dict[str, str] = {}              # PDF path -> its text
        self.images: Dict[str, Dict[int, str]] = {}     # PDF path -> descriptions of its images
        self.summaries: Dict[str, str] = {}             # hash of a prompt -> the answer
        self.vectors: Dict[str, Any] = {}               # chunk -> vector

    def remembering(self, ask: Callable[[str], str]) -> Callable[[str], str]:
        def remembered(prompt: str) -> str:
            key = hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest()
            if key not in self.summaries:
                self.summaries[key] = ask(prompt)
            return self.summaries[key]
        return remembered


def new_job(chat_id: str, status: str, total_files: int, progress: int = 0, message: str = "queued", kind: str = UPLOAD) -> str:
    """Register a job that is about to start, and forget the ones that finished a while ago. Returns its id."""
    pstatus.prune(upload_progress)
    job_id = str(uuid.uuid4())
    upload_progress[job_id] = {"chat_id": chat_id, "kind": kind, "status": status, "progress": progress, "message": message,
                               "current_file": None, "total_files": total_files, "processed_files": 0}
    return job_id


def in_progress_upload_chat_ids() -> set:
    """The chats whose documents are being worked on right now."""
    return {job["chat_id"] for job in list(upload_progress.values()) if job.get("chat_id") and pstatus.is_active(job)}


def running_job(chat_id: str) -> Optional[str]:
    """The id of the job working on a chat's documents, so a page opened meanwhile can follow it."""
    return next((job_id for job_id, job in list(upload_progress.items())
                 if job.get("chat_id") == chat_id and pstatus.is_active(job)), None)


def uploads_in(chat_id: str) -> List[str]:
    """The ids of a chat's uploads that are being processed or are paused, for a page that was opened meanwhile."""
    return [job_id for job_id, job in list(upload_progress.items())
            if job.get("chat_id") == chat_id and job.get("kind") == UPLOAD and job["status"] not in pstatus.TERMINAL]


def stoppable(job: Dict[str, Any]) -> bool:
    return job.get("kind") == UPLOAD and not job.get("saving") and job["status"] not in pstatus.TERMINAL


def _require_stoppable(job: Dict[str, Any]) -> None:
    if job.get("kind") != UPLOAD:
        raise CannotStop("only uploads can be paused or cancelled")
    if job["status"] in pstatus.TERMINAL:
        raise CannotStop("this upload has already ended")
    if job.get("saving"):
        raise CannotStop("these documents are already being saved, so it's too late to stop. you can remove them from the documents list")


def pause(job_id: str) -> None:
    """Ask a job to stop at its next checkpoint and wait to be resumed. Raises KeyError or CannotStop."""
    with _guard:
        job = upload_progress[job_id]
        _require_stoppable(job)
        if job["status"] != pstatus.PAUSED and job.get("stopping") != CANCEL:
            job["stopping"] = PAUSE


def cancel(job_id: str) -> None:
    """Ask a job to stop at its next checkpoint and leave no trace. A paused one ends here. Raises KeyError or CannotStop."""
    with _guard:
        job = upload_progress[job_id]
        if job["status"] == pstatus.CANCELLED:
            return
        _require_stoppable(job)
        if job["status"] != pstatus.PAUSED:
            job["stopping"] = CANCEL
            return
        _mark_cancelled(job)
    _discard_pdfs(job["work"][0])


def resume(job_id: str) -> Optional[tuple]:
    """
    Let a paused job go on. Returns what to call process_documents_background with after the job's id, or None when it
    hadn't stopped yet and simply carries on. Raises KeyError or CannotStop.
    """
    with _guard:
        job = upload_progress[job_id]
        _require_stoppable(job)
        if job.get("stopping") == CANCEL:
            raise CannotStop("this upload is being cancelled")
        job["stopping"] = None
        if job["status"] != pstatus.PAUSED:
            return None
        job.update(status=pstatus.CONVERTING, message="resuming", current_file=None)
        return job["work"]


def _mark_cancelled(job: Dict[str, Any]) -> None:
    job.update(status=pstatus.CANCELLED, message="cancelled", current_file=None, stopping=None, done=None)
    pstatus.finish(job)


def _check(job_id: str) -> None:
    """Where a job finds out that it should stop: its chat was deleted, or the user asked."""
    job = upload_progress[job_id]
    if job.get("chat_id") in _deleted:
        raise ChatDeleted("the chat was deleted")
    if job.get("stopping") and not job.get("saving"):
        raise Stopped(job["stopping"])


def _start_saving(job_id: str) -> None:
    """The last moment a job can be stopped. From here on pause() and cancel() refuse."""
    with _guard:
        _check(job_id)
        upload_progress[job_id]["saving"] = True


def chat_deleted(chat_id: str) -> None:
    """Tell a running job that its chat is gone, so it stops instead of writing the folder back."""
    with _guard:
        for job_id in [i for i, job in upload_progress.items() if job.get("chat_id") == chat_id and job["status"] == pstatus.PAUSED]:
            del upload_progress[job_id]         # nothing is running, and its files went with the chat
    if chat_id in in_progress_upload_chat_ids():
        with _guard:
            _deleted.add(chat_id)


def _lock_for(chat_id: Optional[str]) -> threading.Lock:
    with _guard:
        return _locks.setdefault(chat_id or "", threading.Lock())


def _update(job_id: str, **changes) -> None:
    """Change what the browser sees of a job. Also a checkpoint, see _check."""
    _check(job_id)
    job = upload_progress[job_id]
    if "progress" in changes:       # a resumed job goes over what it had done, which isn't going backwards
        changes["progress"] = max(job.get("progress", 0), changes["progress"])
    job.update(changes)


def _end(job_id: str, **changes) -> None:
    job = upload_progress[job_id]
    job.update({"current_file": None, "stopping": None, "done": None, **changes})
    pstatus.finish(job)
    chat_id = job.get("chat_id")
    if chat_id in _deleted and chat_id not in in_progress_upload_chat_ids():
        with _guard:
            _deleted.discard(chat_id)
        # Anything written between the chat being deleted and this job noticing
        shutil.rmtree(chat_manager._chat_dir(chat_id), ignore_errors=True)


def settings_of_job(job_id: str) -> Dict[str, Any]:
    """The chat settings a job works under (the app's defaults for a job with no chat)."""
    chat_id = upload_progress.get(job_id, {}).get("chat_id")
    try:
        return chat_manager.get_config(chat_id) if chat_id else settings_schema.defaults()
    except ValueError:
        return settings_schema.defaults()


def indexing_options(settings: Dict[str, Any]) -> Dict[str, Any]:
    """index_documents' arguments for a chat's chunking settings."""
    return {"chunk_size": settings["chunk_size"], "chunk_overlap": settings["chunk_overlap"],
            "splitter": settings["chunk_splitter"], "summary_line": settings["chunk_summary_line"]}


def staging_folder(chat_id: str, job_id: str = "") -> str:
    """Where a batch's PDFs wait to be converted: a folder of its own, so two batches can hold the same file name."""
    return os.path.join(chat_manager._chat_dir(chat_id), "incoming", job_id)


def discard_leftover_pdfs() -> int:
    """At startup no job can be running, so PDFs still waiting belong to one that was cut short. Returns how many chats had some."""
    removed = 0
    for name in (os.listdir(chat_manager.CHATS_ROOT) if os.path.isdir(chat_manager.CHATS_ROOT) else []):
        folder = staging_folder(name)
        if os.path.isdir(folder):
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return removed


def _discard_pdfs(paths: List[str]) -> None:
    """The PDFs aren't kept once their text has been taken out of them (or they turned out to be unusable)."""
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as error:
            log.warning("could not delete %s: %s", os.path.basename(path), error)
    for folder in {os.path.dirname(path) for path in paths}:
        if os.path.basename(os.path.dirname(folder)) == "incoming":
            shutil.rmtree(folder, ignore_errors=True)


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _put_back(files_path: str, before: Dict[str, Optional[str]]) -> None:
    """Undo a failed batch's Markdown files, so what is on disk is still what the index was made from."""
    for name, text in before.items():
        path = os.path.join(files_path, name)
        try:
            if text is None:
                if os.path.exists(path):
                    os.remove(path)
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
        except OSError as error:
            log.warning("could not restore %s: %s", name, error)


def process_documents_background(upload_id: str, file_paths: List[str], chroma_db_path: str, files_path: str) -> None:
    """
    Convert a batch of PDFs and add them to the chat's index, replacing any document of the same name. Returns when that
    is done, has failed, or was stopped by pause() or cancel().
    """
    job = upload_progress[upload_id]
    job["work"] = (file_paths, chroma_db_path, files_path)
    if not job.get("done"):
        job["done"] = _Done()
    while _process(upload_id, file_paths, chroma_db_path, files_path):
        pass            # resumed before it had finished stopping


def _wait_for_turn(job_id: str, turn: threading.Lock) -> None:
    """Wait until the chat's other jobs are through, which mustn't keep this one from being stopped."""
    while not turn.acquire(timeout=0.2):
        _check(job_id)


def _process(upload_id: str, file_paths: List[str], chroma_db_path: str, files_path: str) -> bool:
    """One go at a batch. Returns True if it was stopped, but is wanted again already."""
    job = upload_progress[upload_id]
    done: _Done = job["done"]
    turn = _lock_for(job.get("chat_id"))
    stage = pstatus.CONVERTING
    total = len(file_paths)
    names = [markdown_name(path) for path in file_paths]
    before: Dict[str, Optional[str]] = {}
    ours = False
    try:
        _wait_for_turn(upload_id, turn)
        ours = True
        _update(upload_id, status=pstatus.CONVERTING, progress=10, message="converting PDFs to markdown",
                current_file=None, processed_files=0)
        for i, pdf_path in enumerate(file_paths):
            _update(upload_id, current_file=os.path.basename(pdf_path), processed_files=i,
                    progress=10 + int((i / total) * 40))
            output = os.path.join(files_path, names[i])
            before.setdefault(names[i], _read(output))
            if pdf_path in done.markdown:
                with open(output, "w", encoding="utf-8") as f:
                    f.write(done.markdown[pdf_path])
                continue
            pdf_to_markdown(pdf_path, output_dir=files_path, checkpoint=lambda: _check(upload_id),
                            described=done.images.setdefault(pdf_path, {}))
            text = _read(output)
            if text is not None:
                done.markdown[pdf_path] = text

        stage = pstatus.INDEXING
        _update(upload_id, status=pstatus.INDEXING, progress=50, message="building vector database",
                current_file=None, processed_files=total)
        settings = settings_of_job(upload_id)
        doing = "summarizing" if settings["chunk_summary_line"] else "reading"

        def indexing_progress(current_chunk, total_chunks, file_name):
            _update(upload_id, progress=50 + (int((current_chunk / total_chunks) * 30) if total_chunks else 0),
                    message=f"{doing} chunk {current_chunk}/{total_chunks}", current_file=file_name)

        def embedding_progress(current_chunk, total_chunks):
            _update(upload_id, progress=80 + int((current_chunk / total_chunks) * 10),
                    message=f"indexing chunk {current_chunk}/{total_chunks}", current_file=None)

        index_documents(files_path, chroma_db_path, progress_callback=indexing_progress, replace=names,
                        ask=done.remembering(utility_llm(settings)), vectors=done.vectors,
                        embedding_progress=embedding_progress, before_saving=lambda: _start_saving(upload_id),
                        **indexing_options(settings))
        before.clear()          # indexed: from here on the new text is the right text
        with _guard:
            job.update(saving=True, stopping=None)      # nothing needed saving, but it's done all the same
        index_state.record(chroma_db_path, names, settings)

        stage = pstatus.CLEANUP
        _update(upload_id, status=pstatus.CLEANUP, progress=90, message="cleaning up temporary files", current_file=None)
        _discard_pdfs(file_paths)
        _end(upload_id, status=pstatus.COMPLETED, progress=100, message=f"successfully processed {total} files")
        log.info("processed %d file(s) for chat %s", total, job.get("chat_id"))
    except ChatDeleted as gone:
        _discard_pdfs(file_paths)
        _end(upload_id, status=pstatus.ERROR, message=str(gone))
    except Stopped:
        _put_back(files_path, before)
        with _guard:
            wanted = job.get("stopping")            # may have changed since: paused then cancelled, or resumed
            if wanted == PAUSE:
                job.update(status=pstatus.PAUSED, message="paused", current_file=None, stopping=None)
            elif wanted == CANCEL:
                _mark_cancelled(job)
        if wanted == CANCEL:
            _discard_pdfs(file_paths)
        return wanted is None
    except Exception as error:
        log.exception("processing failed while %s", pstatus.STAGE_LABELS.get(stage, stage))
        _put_back(files_path, before)
        _discard_pdfs(file_paths)
        # Keep how far it got, and say which stage failed
        _end(upload_id, status=pstatus.ERROR, message=pstatus.failure_message(stage, error))
    finally:
        if ours:
            turn.release()
    return False


def reindex_background(upload_id: str, chroma_db_path: str, files_path: str, settings: Dict[str, Any]) -> None:
    """
    Rebuild a chat's index from its stored Markdown files under its current chunking settings. The new index is built
    beside the old one and swapped in only once it is complete, so a failure (or a closed laptop) leaves the old
    index exactly as it was.
    """
    building, retired = chroma_db_path + ".new", chroma_db_path + ".old"
    with _lock_for(upload_progress[upload_id].get("chat_id")):
        try:
            for leftover in (building, retired):
                shutil.rmtree(leftover, ignore_errors=True)
            _update(upload_id, status=pstatus.INDEXING, progress=5, message="rebuilding the index", current_file=None,
                    processed_files=upload_progress[upload_id]["total_files"])

            def progress(current_chunk, total_chunks, file_name):
                _update(upload_id, progress=5 + (int((current_chunk / total_chunks) * 85) if total_chunks else 0),
                        message=f"chunk {current_chunk}/{total_chunks}", current_file=file_name)

            index_documents(files_path, building, progress_callback=progress, ask=utility_llm(settings),
                            **indexing_options(settings))
            _update(upload_id, status=pstatus.CLEANUP, progress=95, message="switching to the new index")
            clear_vectorstore_cache()
            if os.path.exists(chroma_db_path):
                os.rename(chroma_db_path, retired)
            os.rename(building, chroma_db_path)
            clear_vectorstore_cache()
            shutil.rmtree(retired, ignore_errors=True)
            index_state.record(chroma_db_path, [f for f in os.listdir(files_path) if f.endswith(".md")], settings)
            _end(upload_id, status=pstatus.COMPLETED, progress=100, message="the index was rebuilt")
        except ChatDeleted as gone:
            _end(upload_id, status=pstatus.ERROR, message=str(gone))
        except Exception as error:
            log.exception("rebuilding the index failed")
            shutil.rmtree(building, ignore_errors=True)
            if not os.path.exists(chroma_db_path) and os.path.exists(retired):
                os.rename(retired, chroma_db_path)          # the swap itself failed half way: put the old one back
                clear_vectorstore_cache()
            _end(upload_id, status=pstatus.ERROR,
                 message=pstatus.failure_message(pstatus.INDEXING, error) + " (the old index is unchanged)")
