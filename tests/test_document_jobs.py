"""Background work on documents: one job per chat at a time, replacing files, and chats deleted under a running job."""

import os
import threading

import pytest
from fastapi.testclient import TestClient

import chat_manager
import document_jobs
import document_processor
import main
import processing_status as pstatus
import research


@pytest.fixture(autouse=True)
def clean():
    main.upload_progress.clear()
    yield
    main.upload_progress.clear()
    document_jobs._deleted.clear()


@pytest.fixture
def client():
    return TestClient(main.app)


def job(chat_id, status=pstatus.CONVERTING):
    return document_jobs.new_job(chat_id, status, 1)


def staged_pdf(chat_id, job_id, name="a.pdf"):
    folder = document_jobs.staging_folder(chat_id, job_id)
    os.makedirs(folder)
    path = os.path.join(folder, name)
    with open(path, "wb") as f:
        f.write(b"%PDF-1.4")
    return path


def writes(text):
    """A converter that writes `text` as the document's Markdown."""
    def convert(pdf_path, output_dir, **_):
        with open(os.path.join(output_dir, document_jobs.markdown_name(pdf_path)), "w") as f:
            f.write(text)
    return convert


class Store:
    """Enough of a Chroma collection to index into."""

    def __init__(self, files=()):
        self.rows = {f"old-{n}": {"file_name": name} for n, name in enumerate(files)}
        self.fail_after = None

    def get(self, include=None):
        return {"ids": list(self.rows), "metadatas": list(self.rows.values())}

    def add_documents(self, docs):
        if self.fail_after is not None:
            if not self.fail_after:
                raise RuntimeError("the disk is full")
            self.fail_after -= 1
        ids = [f"new-{len(self.rows) + n}" for n in range(len(docs))]
        self.rows.update({id_: doc.metadata for id_, doc in zip(ids, docs)})
        return ids

    def delete(self, ids):
        for id_ in ids:
            del self.rows[id_]


@pytest.fixture
def store(monkeypatch):
    fake = Store(["elsewhere/files/a.md", "elsewhere/files/b.md"])
    monkeypatch.setattr(document_processor, "_get_vectorstore", lambda path: fake)
    return fake


def test_a_file_whose_text_changed_is_indexed_again_and_its_old_chunks_go(tmp_path, store):
    (tmp_path / "a.md").write_text("the new text")
    (tmp_path / "b.md").write_text("untouched")
    document_processor.index_documents(str(tmp_path), "db", summary_line=False, replace=["a.md"])
    assert "old-0" not in store.rows and "old-1" in store.rows
    assert [os.path.basename(m["file_name"]) for id_, m in store.rows.items() if id_.startswith("new")] == ["a.md"]


def test_indexing_that_fails_half_way_leaves_no_new_chunks_and_keeps_the_old(tmp_path, store, monkeypatch):
    (tmp_path / "a.md").write_text("word " * 200)
    monkeypatch.setattr(document_processor, "_ADD_BATCH", 1)
    store.fail_after = 2
    with pytest.raises(RuntimeError):
        document_processor.index_documents(str(tmp_path), "db", 100, 0, summary_line=False, replace=["a.md"])
    assert sorted(store.rows) == ["old-0", "old-1"]


def test_a_summary_only_sees_neighbours_from_its_own_file_without_their_summaries(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.md").write_text(f"{name}first " * 12 + "\n\n" + f"{name}second " * 12)
    prompts = []
    document_processor._process_markdown_files([str(tmp_path / "a.md"), str(tmp_path / "b.md")], 120, 0,
                                               ask=lambda prompt: prompts.append(prompt) or "SUMMARY")
    assert len(prompts) >= 4
    assert not any("SUMMARY" in p or ("afirst" in p and "bfirst" in p) or ("asecond" in p and "bfirst" in p) for p in prompts)


def test_a_chat_without_documents_gets_no_index_folder(chat_id):
    chroma, files = chat_manager.get_chat_paths(chat_id)
    assert document_processor.has_documents(chroma) is False
    assert document_processor.list_documents(chroma, files) == []
    assert document_processor.delete_document("x", chroma, files) is False
    assert not os.path.exists(chroma)


def test_a_failed_batch_puts_the_text_back_and_discards_the_pdfs(chat_id, monkeypatch):
    chroma, files = chat_manager.get_chat_paths(chat_id)
    with open(os.path.join(files, "a.md"), "w") as f:
        f.write("what the index was made from")
    monkeypatch.setattr(document_jobs, "pdf_to_markdown", writes("new"))
    monkeypatch.setattr(document_jobs, "index_documents", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no model")))
    job_id = job(chat_id)
    pdfs = [staged_pdf(chat_id, job_id), os.path.join(document_jobs.staging_folder(chat_id, job_id), "b.pdf")]
    open(pdfs[1], "wb").close()
    document_jobs.process_documents_background(job_id, pdfs, chroma, files)
    assert main.upload_progress[job_id]["status"] == pstatus.ERROR
    assert os.listdir(files) == ["a.md"] and open(os.path.join(files, "a.md")).read() == "what the index was made from"
    assert not os.path.exists(document_jobs.staging_folder(chat_id, job_id))


def test_an_uploaded_file_is_named_as_one_to_replace(chat_id, monkeypatch):
    chroma, files = chat_manager.get_chat_paths(chat_id)
    seen = {}
    monkeypatch.setattr(document_jobs, "pdf_to_markdown", writes("text"))
    monkeypatch.setattr(document_jobs, "index_documents", lambda *a, **k: seen.update(k))
    job_id = job(chat_id)
    document_jobs.process_documents_background(job_id, [staged_pdf(chat_id, job_id, "my.pdf notes.pdf")], chroma, files)
    assert list(seen["replace"]) == ["my.pdf notes.md"]        # only the ending is the extension


def test_two_jobs_for_one_chat_take_turns(chat_id, monkeypatch):
    chroma, files = chat_manager.get_chat_paths(chat_id)
    inside, most, release = [], [], threading.Event()

    def convert(*a, **k):
        inside.append(1)
        most.append(len(inside))
        release.wait(0.2)
        inside.pop()

    monkeypatch.setattr(document_jobs, "pdf_to_markdown", convert)
    monkeypatch.setattr(document_jobs, "index_documents", lambda *a, **k: None)
    jobs = [job(chat_id), job(chat_id)]
    threads = [threading.Thread(target=document_jobs.process_documents_background,
                                args=(j, [staged_pdf(chat_id, j)], chroma, files)) for j in jobs]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert most == [1, 1]
    assert {main.upload_progress[j]["status"] for j in jobs} == {pstatus.COMPLETED}


def test_deleting_a_chat_stops_its_job_and_leaves_no_folder(client, chat_id, monkeypatch):
    chroma, files = chat_manager.get_chat_paths(chat_id)

    def convert(pdf_path, output_dir, **_):
        assert client.delete(f"/chats/{chat_id}").status_code == 200
        os.makedirs(output_dir, exist_ok=True)
        writes("late")(pdf_path, output_dir)

    monkeypatch.setattr(document_jobs, "pdf_to_markdown", convert)
    monkeypatch.setattr(document_jobs, "index_documents", lambda *a, **k: pytest.fail("went on after the chat was deleted"))
    job_id = job(chat_id)
    document_jobs.process_documents_background(job_id, [staged_pdf(chat_id, job_id)], chroma, files)
    assert main.upload_progress[job_id]["status"] == pstatus.ERROR
    assert not os.path.exists(os.path.join(chat_manager.CHATS_ROOT, chat_id))
    assert document_jobs._deleted == set()


@pytest.mark.parametrize("method, path", [("delete", "documents/a"), ("post", "database/reset"), ("post", "index/rebuild")])
def test_documents_cannot_be_changed_while_they_are_processed(client, chat_id, method, path):
    job(chat_id)
    assert getattr(client, method)(f"/chats/{chat_id}/{path}").status_code == 409


def test_pdfs_left_by_a_crash_are_cleared_at_startup(chat_id):
    path = staged_pdf(chat_id, "gone")
    main.tidy_up()
    assert not os.path.exists(path) and chat_manager.chat_exists(chat_id)


def test_research_does_not_bring_a_deleted_chat_back(client, chat_id, monkeypatch):
    monkeypatch.setattr(research, "_run", lambda *a: None)
    started = research.start_research(chat_id, "heat pumps", None)
    flag = research._active[started["id"]]
    assert client.delete(f"/chats/{chat_id}").status_code == 200
    assert flag.is_set()
    research._save(chat_id, started)
    assert not os.path.exists(os.path.join(chat_manager.CHATS_ROOT, chat_id))
