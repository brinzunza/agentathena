"""Pausing, resuming and cancelling the processing of an upload, while the job is really running on its thread."""

import os
import threading
import time

import pymupdf
import pytest
from fastapi.testclient import TestClient

import chat_manager
import document_jobs
import main
import pdf_converter
import processing_status as pstatus

CHUNKS = 6


class Work:
    """Stands in for the slow parts. `gate` holds the job inside a model call until the test lets it go."""

    def __init__(self):
        self.asked, self.converted, self.saved = [], [], 0
        self.reached, self.gate = threading.Event(), threading.Event()
        self.hold_at = 3

    def convert(self, pdf_path, output_dir, checkpoint=None, described=None):
        self.converted.append(os.path.basename(pdf_path))
        checkpoint()
        with open(os.path.join(output_dir, document_jobs.markdown_name(pdf_path)), "w") as f:
            f.write("new text")

    def answer(self, prompt):
        self.asked.append(prompt)
        if len(self.asked) == self.hold_at:
            self.reached.set()
            assert self.gate.wait(10)
        return f"summary of {prompt}"

    def index(self, files, chroma, progress_callback=None, ask=None, before_saving=None, **_):
        for n in range(CHUNKS):
            ask(f"chunk {n}")
            progress_callback(n + 1, CHUNKS, "a.md")
        before_saving()
        self.saved += 1


@pytest.fixture
def work(monkeypatch):
    main.upload_progress.clear()
    fake = Work()
    monkeypatch.setattr(document_jobs, "pdf_to_markdown", fake.convert)
    monkeypatch.setattr(document_jobs, "index_documents", fake.index)
    monkeypatch.setattr(document_jobs, "utility_llm", lambda settings: fake.answer)
    yield fake
    fake.gate.set()
    main.upload_progress.clear()
    document_jobs._deleted.clear()


@pytest.fixture
def client():
    return TestClient(main.app)


def start(chat_id, name="a.pdf"):
    """A job for one staged PDF, running on a thread. Returns (its id, the thread, the PDF)."""
    job_id = document_jobs.new_job(chat_id, pstatus.CONVERTING, 1)
    folder = document_jobs.staging_folder(chat_id, job_id)
    os.makedirs(folder)
    pdf = os.path.join(folder, name)
    with open(pdf, "wb") as f:
        f.write(b"%PDF-1.4")
    return job_id, run(job_id, [pdf], *chat_manager.get_chat_paths(chat_id)), pdf


def run(job_id, *work):
    thread = threading.Thread(target=document_jobs.process_documents_background, args=(job_id, *work), daemon=True)
    thread.start()
    return thread


def files_of(chat_id):
    return chat_manager.get_chat_paths(chat_id)[1]


def paused_job(chat_id, work):
    job_id, thread, pdf = start(chat_id)
    assert work.reached.wait(10)
    document_jobs.pause(job_id)
    work.gate.set()
    thread.join(10)
    assert main.upload_progress[job_id]["status"] == pstatus.PAUSED
    return job_id, pdf


def test_pausing_puts_the_chat_back_and_resuming_repeats_nothing_slow(client, chat_id, work):
    with open(os.path.join(files_of(chat_id), "a.md"), "w") as f:
        f.write("old text")
    job_id, pdf = paused_job(chat_id, work)
    assert open(os.path.join(files_of(chat_id), "a.md")).read() == "old text"
    assert os.path.exists(pdf) and work.saved == 0 and len(work.asked) == 3
    assert chat_id not in document_jobs.in_progress_upload_chat_ids()       # the chat isn't held up meanwhile

    reached = main.upload_progress[job_id]["progress"]
    reply = client.post(f"/documents/upload/{job_id}/resume")               # runs the rest before it returns
    assert reply.status_code == 200
    job = main.upload_progress[job_id]
    assert job["status"] == pstatus.COMPLETED and job["progress"] == 100 > reached
    assert work.converted == ["a.pdf"] and work.asked == [f"chunk {n}" for n in range(CHUNKS)]
    assert open(os.path.join(files_of(chat_id), "a.md")).read() == "new text"
    assert work.saved == 1 and not os.path.exists(pdf) and job["done"] is None


def test_cancelling_leaves_no_trace(client, chat_id, work):
    job_id, thread, pdf = start(chat_id)
    assert work.reached.wait(10)
    reply = client.post(f"/documents/upload/{job_id}/cancel").json()
    assert reply["stopping"] == "cancel" and reply["status"] == pstatus.INDEXING     # the model is still answering
    work.gate.set()
    thread.join(10)
    assert main.upload_progress[job_id]["status"] == pstatus.CANCELLED
    assert os.listdir(files_of(chat_id)) == [] and not os.path.exists(pdf) and work.saved == 0
    assert client.post(f"/documents/upload/{job_id}/cancel").status_code == 200      # asked for twice is still cancelled
    assert client.post(f"/documents/upload/{job_id}/resume").status_code == 409


def test_a_paused_upload_can_be_cancelled(client, chat_id, work):
    job_id, pdf = paused_job(chat_id, work)
    assert client.post(f"/documents/upload/{job_id}/cancel").json()["status"] == pstatus.CANCELLED
    assert not os.path.exists(os.path.dirname(pdf)) and main.upload_progress[job_id]["done"] is None


def test_resuming_before_it_got_to_stop_just_carries_on(client, chat_id, work):
    job_id, thread, _ = start(chat_id)
    assert work.reached.wait(10)
    assert client.post(f"/documents/upload/{job_id}/pause").json()["stopping"] == "pause"
    assert client.post(f"/documents/upload/{job_id}/resume").json()["stopping"] is None
    work.gate.set()
    thread.join(10)
    assert main.upload_progress[job_id]["status"] == pstatus.COMPLETED and work.saved == 1 and work.converted == ["a.pdf"]


def test_resuming_while_it_is_stopping_is_not_lost(chat_id, work, monkeypatch):
    put_back, resumed = document_jobs._put_back, []

    def resume_meanwhile(*args):
        put_back(*args)
        if not resumed:
            resumed.append(document_jobs.resume(job_id))
    monkeypatch.setattr(document_jobs, "_put_back", resume_meanwhile)
    job_id, thread, _ = start(chat_id)
    assert work.reached.wait(10)
    document_jobs.pause(job_id)
    work.gate.set()
    thread.join(10)
    assert resumed == [None]            # nothing for the caller to start: the job itself goes round again
    assert main.upload_progress[job_id]["status"] == pstatus.COMPLETED and work.saved == 1


def test_a_pause_then_a_cancel_is_a_cancel_and_a_cancel_is_not_softened(chat_id, work):
    job_id, thread, _ = start(chat_id)
    assert work.reached.wait(10)
    document_jobs.pause(job_id)
    document_jobs.cancel(job_id)
    document_jobs.pause(job_id)
    with pytest.raises(document_jobs.CannotStop, match="being cancelled"):
        document_jobs.resume(job_id)
    work.gate.set()
    thread.join(10)
    assert main.upload_progress[job_id]["status"] == pstatus.CANCELLED


def test_once_the_index_is_being_changed_it_is_too_late(client, chat_id, work, monkeypatch):
    replies = []

    def index(files, chroma, before_saving=None, **_):
        before_saving()
        replies.extend(client.post(f"/documents/upload/{job_id}/{action}") for action in ("pause", "cancel"))
        replies.append(client.get(f"/documents/upload/status/{job_id}"))
    monkeypatch.setattr(document_jobs, "index_documents", index)
    job_id = document_jobs.new_job(chat_id, pstatus.CONVERTING, 1)
    document_jobs.process_documents_background(job_id, ["a.pdf"], *chat_manager.get_chat_paths(chat_id))
    assert [reply.status_code for reply in replies] == [409, 409, 200]
    assert "too late" in replies[0].json()["detail"] and replies[2].json()["stoppable"] is False
    assert main.upload_progress[job_id]["status"] == pstatus.COMPLETED


def test_an_upload_waiting_for_another_can_be_stopped_and_does_not_disturb_it(chat_id, work):
    first, first_thread, _ = start(chat_id)
    assert work.reached.wait(10)
    second, second_thread, _ = start(chat_id, "b.pdf")
    document_jobs.cancel(second)
    second_thread.join(5)
    assert main.upload_progress[second]["status"] == pstatus.CANCELLED and work.converted == ["a.pdf"]
    work.gate.set()
    first_thread.join(10)
    assert main.upload_progress[first]["status"] == pstatus.COMPLETED


def test_another_upload_goes_ahead_while_one_is_paused(chat_id, work):
    paused, _ = paused_job(chat_id, work)
    other, thread, _ = start(chat_id, "b.pdf")
    thread.join(10)
    assert main.upload_progress[other]["status"] == pstatus.COMPLETED
    assert main.upload_progress[paused]["status"] == pstatus.PAUSED


def test_a_reloaded_page_can_find_uploads_again(client, chat_id, work):
    job_id, _ = paused_job(chat_id, work)
    document_jobs.new_job(chat_id, pstatus.INDEXING, 1, kind=document_jobs.REBUILD)
    document_jobs.new_job("another-chat", pstatus.INDEXING, 1)
    jobs = client.get(f"/chats/{chat_id}/documents/processing").json()["jobs"]
    assert [(job["upload_id"], job["status"], job["stoppable"]) for job in jobs] == [(job_id, pstatus.PAUSED, True)]
    assert client.get("/chats/nope/documents/processing").status_code == 404


def test_deleting_the_chat_forgets_its_paused_upload(client, chat_id, work):
    job_id, _ = paused_job(chat_id, work)
    assert client.delete(f"/chats/{chat_id}").status_code == 200
    assert client.post(f"/documents/upload/{job_id}/resume").status_code == 404
    assert not os.path.exists(os.path.join(chat_manager.CHATS_ROOT, chat_id)) and document_jobs._deleted == set()


def test_a_rebuild_and_an_unknown_job_cannot_be_paused(client, chat_id):
    rebuild = document_jobs.new_job(chat_id, pstatus.INDEXING, 1, kind=document_jobs.REBUILD)
    try:
        assert client.post(f"/documents/upload/{rebuild}/pause").status_code == 409
        assert client.post("/documents/upload/nope/pause").status_code == 404
        assert client.post(f"/documents/upload/{rebuild}/explode").status_code == 422
    finally:
        main.upload_progress.clear()


def test_a_conversion_stops_between_pages_and_keeps_its_image_descriptions(tmp_path, monkeypatch):
    pdf = str(tmp_path / "pictures.pdf")
    with pymupdf.open() as doc:
        for shade in (10, 200):
            pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 8, 8))
            pixmap.clear_with(shade)
            doc.new_page().insert_image((50, 50, 150, 150), pixmap=pixmap)
        doc.save(pdf)
    asked, described, checks = [], {}, []
    monkeypatch.setattr(pdf_converter, "_describe_image", lambda image, *_: asked.append(1) or f"picture {len(asked)}")

    def stop_on_page_two():
        checks.append(1)
        if len(checks) == 3:            # page one, its image, page two
            raise document_jobs.Stopped("pause")

    with pytest.raises(document_jobs.Stopped):
        pdf_converter.pdf_to_markdown(pdf, str(tmp_path), stop_on_page_two, described)
    assert described == {1: "picture 1"} and not os.path.exists(tmp_path / "pictures.md")
    text = open(pdf_converter.pdf_to_markdown(pdf, str(tmp_path), None, described)).read()
    assert len(asked) == 2 and "picture 1" in text and "picture 2" in text


def test_stopping_is_noticed_quickly_while_waiting(chat_id, work):
    turn = document_jobs._lock_for(chat_id)
    with turn:
        job_id, thread, _ = start(chat_id)
        began = time.time()
        document_jobs.pause(job_id)
        thread.join(5)
        assert main.upload_progress[job_id]["status"] == pstatus.PAUSED and time.time() - began < 2
