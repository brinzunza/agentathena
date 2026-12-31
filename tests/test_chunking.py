"""Chunking settings: what indexing does with them, how a chat remembers what it indexed with, and rebuilding."""

import os

import pytest
from fastapi.testclient import TestClient

import chat_manager
import document_processor as dp
import index_state
import document_jobs
import main
import processing_status as pstatus
import settings_schema as schema


# --- the index remembers how each document was built ---

def test_what_was_recorded_is_read_back(tmp_path):
    chroma = str(tmp_path / "chroma_db")
    assert index_state.read(chroma) == {}
    index_state.record(chroma, ["a.md", "b.md"], {"chunk_size": 800, "chunk_overlap": 50, "chunk_splitter": "markdown", "chunk_summary_line": False})
    assert index_state.read(chroma)["a.md"] == {"chunk_size": 800, "chunk_overlap": 50, "chunk_splitter": "markdown", "chunk_summary_line": False}
    index_state.record(chroma, ["c.md"], {"chunk_size": 500})                 # whatever isn't given is the original
    assert index_state.read(chroma)["c.md"] == {**index_state.ORIGINAL, "chunk_size": 500}
    assert set(index_state.read(chroma)) == {"a.md", "b.md", "c.md"}
    index_state.forget(chroma, "a.md")
    index_state.forget(chroma, "never-there.md")
    assert set(index_state.read(chroma)) == {"b.md", "c.md"}
    index_state.clear(chroma)
    index_state.clear(chroma)
    assert index_state.read(chroma) == {}


@pytest.mark.parametrize("content", ["", "{broken", "[]", '{"files": []}', '{"files": {"a.md": 3}}', "null"])
def test_a_damaged_record_reads_as_nothing(tmp_path, content):
    chroma = str(tmp_path / "chroma_db")
    with open(index_state.path_for(chroma), "w") as f:
        f.write(content)
    assert index_state.read(chroma) == {}


def test_documents_with_no_record_were_built_the_original_way(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    (files / "old.md").write_text("x" * 5000)
    chroma = str(tmp_path / "chroma_db")
    same = index_state.status(chroma, str(files), schema.defaults(), ["old"])
    assert same["stale"] == [] and same["built"][0]["recorded"] is False and same["built"][0]["chunk_size"] == 1200
    changed = index_state.status(chroma, str(files), {**schema.defaults(), "chunk_size": 600}, ["old"])
    assert changed["stale"] == [{"name": "old", "differs": ["chunk_size"]}]


def test_only_the_documents_built_differently_are_stale(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    for name in ("a", "b"):
        (files / f"{name}.md").write_text("x" * 3000)
    chroma = str(tmp_path / "chroma_db")
    index_state.record(chroma, ["a.md"], {**schema.defaults(), "chunk_size": 600, "chunk_overlap": 0})
    now = {**schema.defaults(), "chunk_size": 600, "chunk_overlap": 0, "chunk_splitter": "markdown"}
    report = index_state.status(chroma, str(files), now, ["a", "b"])
    assert {s["name"]: s["differs"] for s in report["stale"]} == {"a": ["chunk_splitter"], "b": ["chunk_size", "chunk_overlap", "chunk_splitter"]}


def test_the_estimate_says_how_much_work_a_rebuild_is(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    (files / "a.md").write_text("x" * 10_000)
    (files / "b.md").write_text("x" * 100)
    (files / "notes.txt").write_text("ignored")
    settings = {**schema.defaults(), "chunk_size": 1000, "chunk_overlap": 0}
    assert index_state.estimate(str(files), settings) == {"chunks": 11, "model_calls": 11}
    assert index_state.estimate(str(files), settings, ["b.md"]) == {"chunks": 1, "model_calls": 1}
    assert index_state.estimate(str(files), {**settings, "chunk_summary_line": False})["model_calls"] == 0
    assert index_state.estimate(str(tmp_path / "missing"), settings) == {"chunks": 0, "model_calls": 0}


def test_copying_a_chat_copies_how_its_documents_were_indexed(chat_id):
    chroma, _ = chat_manager.get_chat_paths(chat_id)
    index_state.record(chroma, ["a.md"], {**schema.defaults(), "chunk_size": 700})
    copy = chat_manager.create_chat("copy", copy_from=chat_id)["id"]
    assert index_state.read(chat_manager.get_chat_paths(copy)[0])["a.md"]["chunk_size"] == 700


# --- what indexing does with the settings ---

TEXT = ("# One\n\n" + "alpha beta gamma. " * 60 + "\n\n# Two\n\n" + "delta epsilon zeta. " * 60 + "\n\n# Three\n\n" + "eta theta iota. " * 60)


@pytest.fixture
def md_files(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text(TEXT, encoding="utf-8")
    return [str(path)]


@pytest.fixture
def summaries(monkeypatch):
    asked = []
    monkeypatch.setattr(dp, "_summarize_chunk", lambda chunk, around, name, ask=None: asked.append(chunk) or "SUMMARY")
    return asked


def test_chunk_size_and_overlap_are_used(md_files, summaries):
    small = dp._process_markdown_files(md_files, 300, 0)
    large = dp._process_markdown_files(md_files, 1500, 100)
    assert len(small) > len(large) > 1
    assert all(m.metadata["chunk_length"] <= 300 for m in small)
    assert all(m.metadata["chunk_length"] <= 1500 for m in large)
    starts = [m.metadata["start_index"] for m in large]
    assert starts == sorted(starts)
    overlaps = [(large[i].metadata["start_index"] + large[i].metadata["chunk_length"]) - large[i + 1].metadata["start_index"] for i in range(len(large) - 1)]
    assert max(overlaps) > 0


def test_no_summary_line_means_no_model_calls(md_files, summaries):
    chunks = dp._process_markdown_files(md_files, 500, 50, summary_line=False)
    assert summaries == []
    for chunk in chunks:
        start, length = chunk.metadata["start_index"], chunk.metadata["chunk_length"]
        assert chunk.page_content == TEXT[start:start + length]           # exactly the text, nothing in front


def test_a_summary_line_goes_in_front_of_the_chunk(md_files, summaries):
    chunks = dp._process_markdown_files(md_files, 500, 50)
    assert len(summaries) == len(chunks)
    assert all(c.page_content.startswith("SUMMARY\n") for c in chunks)
    seen = []
    dp._process_markdown_files(md_files, 500, 50, progress_callback=lambda *args: seen.append(args), summary_line=False)
    assert seen[-1][0] == seen[-1][1] and len(seen) == len(chunks)         # progress still reports every chunk


def test_a_chunk_without_a_summary_still_widens_to_its_section(md_files, summaries, tmp_path):
    chunks = dp._process_markdown_files(md_files, 500, 50, summary_line=False)
    files = str(tmp_path)
    middle = chunks[len(chunks) // 2]
    middle.metadata["file_name"] = "elsewhere/doc.md"
    [found] = dp.expand_to_parents([middle], files)
    assert found.expanded and middle.page_content in found.text


def test_the_markdown_splitter_breaks_at_headings(md_files, summaries):
    plain = dp._process_markdown_files(md_files, 1100, 0, splitter="recursive", summary_line=False)
    by_heading = dp._process_markdown_files(md_files, 1100, 0, splitter="markdown", summary_line=False)
    starts_with_heading = lambda chunks: sum(c.page_content.lstrip().startswith("#") for c in chunks)
    assert starts_with_heading(by_heading) >= starts_with_heading(plain)
    assert starts_with_heading(by_heading) >= 2
    for chunk in by_heading:
        start, length = chunk.metadata["start_index"], chunk.metadata["chunk_length"]
        assert TEXT[start:start + length] == chunk.page_content


def test_indexing_passes_the_options_down(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(dp, "_get_vectorstore", lambda path: type("S", (), {
        "get": lambda self, include=None: {"ids": [], "metadatas": []}, "add_documents": lambda self, docs: seen.setdefault("added", len(docs)) and ["id"]})())
    monkeypatch.setattr(dp, "_process_markdown_files", lambda files, size, overlap, cb, splitter, summary, ask=None: seen.update(
        size=size, overlap=overlap, splitter=splitter, summary=summary) or [object()])
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "a.md").write_text("x")
    dp.index_documents(str(folder), str(tmp_path / "c"), chunk_size=700, chunk_overlap=70, splitter="markdown", summary_line=False)
    assert seen == {"size": 700, "overlap": 70, "splitter": "markdown", "summary": False, "added": 1}


# --- uploads use the chat's settings ---

@pytest.fixture(autouse=True)
def no_leftover_jobs():
    main.upload_progress.clear()
    yield
    main.upload_progress.clear()


class TestUploadsFollowTheChatsSettings:
    def test_indexing_gets_the_chunking_and_the_record_is_kept(self, chat_id, monkeypatch, tmp_path):
        chat_manager.save_config(chat_id, {**schema.defaults(), "chunk_size": 640, "chunk_overlap": 40, "chunk_summary_line": False})
        main.upload_progress["u1"] = {"chat_id": chat_id, "status": pstatus.CONVERTING, "progress": 0, "message": "",
                                      "current_file": None, "total_files": 1, "processed_files": 0}
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        seen = {}
        monkeypatch.setattr(document_jobs, "pdf_to_markdown", lambda *a, **k: None)
        monkeypatch.setattr(document_jobs, "index_documents", lambda *a, **k: seen.update(k))
        chroma = str(tmp_path / "chats" / "x" / "chroma_db")
        os.makedirs(os.path.dirname(chroma))
        main.process_documents_background("u1", [str(pdf)], chroma, str(tmp_path))
        assert seen["chunk_size"] == 640 and seen["chunk_overlap"] == 40 and seen["summary_line"] is False and seen["splitter"] == "recursive"
        assert index_state.read(chroma)["paper.md"]["chunk_size"] == 640

    def test_a_job_with_no_chat_uses_the_defaults(self):
        assert document_jobs.settings_of_job("nobody") == schema.defaults()
        main.upload_progress["gone"] = {"chat_id": "deleted-chat"}
        assert document_jobs.settings_of_job("gone") == schema.defaults()


# --- the report and the rebuild ---

@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def indexed_chat(client, monkeypatch):
    """A chat with one document that is 'indexed' (the search index itself is faked)."""
    chat = client.post("/chats", json={"name": "chunky"}).json()["id"]
    chroma, files = chat_manager.get_chat_paths(chat)
    os.makedirs(chroma, exist_ok=True)
    with open(os.path.join(files, "paper.md"), "w") as f:
        f.write("word " * 2000)
    state = {"docs": [{"name": "paper", "chunk_count": 9, "uploaded_at": ""}]}
    monkeypatch.setattr(main, "has_documents", lambda path: bool(state["docs"]))
    monkeypatch.setattr(main, "list_documents", lambda chroma_path, files_path: list(state["docs"]))
    monkeypatch.setattr(main, "clear_vectorstore_cache", lambda: None)
    return chat, chroma, files, state


def test_the_report_compares_the_index_with_the_settings(client, indexed_chat):
    chat, chroma, files, _ = indexed_chat
    report = client.get(f"/chats/{chat}/index").json()
    assert report["stale"] == [] and report["chunks"] == 9 and report["rebuilding"] is False
    assert report["built"] == [{"name": "paper", "chunk_size": 1200, "chunk_overlap": 200, "chunk_splitter": "recursive",
                                "chunk_summary_line": True, "recorded": False}]
    client.put(f"/chats/{chat}/config", json={"chunk_size": 500, "chunk_overlap": 50})
    changed = client.get(f"/chats/{chat}/index").json()
    assert changed["stale"] == [{"name": "paper", "differs": ["chunk_size", "chunk_overlap"]}]
    assert changed["estimate"]["chunks"] > 9 and changed["estimate"]["model_calls"] == changed["estimate"]["chunks"]
    assert changed["wanted"]["chunk_size"] == 500


def test_the_report_for_an_empty_chat(client):
    chat = client.post("/chats", json={"name": "empty"}).json()["id"]
    report = client.get(f"/chats/{chat}/index").json()
    assert report["built"] == [] and report["stale"] == [] and report["chunks"] == 0
    assert client.get("/chats/nope/index").status_code == 404


def run_rebuild(client, chat):
    """Post the rebuild and return its job (TestClient runs background tasks before it returns)."""
    response = client.post(f"/chats/{chat}/index/rebuild")
    return response, main.upload_progress.get(response.json().get("upload_id")) if response.status_code == 200 else None


def fake_indexer(monkeypatch, fail=None, seen=None):
    def index(files_path, chroma_path, progress_callback=None, **options):
        (seen if seen is not None else {}).update(options, path=chroma_path)
        os.makedirs(chroma_path, exist_ok=True)
        with open(os.path.join(chroma_path, "built-by-rebuild"), "w") as f:
            f.write("new")
        progress_callback(1, 2, "paper.md")
        if fail:
            raise fail
        progress_callback(2, 2, "paper.md")
    monkeypatch.setattr(document_jobs, "index_documents", index)


def test_a_rebuild_swaps_in_the_new_index_and_records_it(client, indexed_chat, monkeypatch):
    chat, chroma, files, _ = indexed_chat
    with open(os.path.join(chroma, "old-index"), "w") as f:
        f.write("old")
    client.put(f"/chats/{chat}/config", json={"chunk_size": 500, "chunk_overlap": 50, "chunk_splitter": "markdown", "chunk_summary_line": False})
    seen = {}
    fake_indexer(monkeypatch, seen=seen)
    response, job = run_rebuild(client, chat)
    assert response.status_code == 200 and response.json()["status"] == "processing"
    assert job["status"] == pstatus.COMPLETED and job["progress"] == 100 and "finished_at" in job
    assert callable(seen.pop("ask"))                    # summaries are written by the chat's own model
    assert seen == {"chunk_size": 500, "chunk_overlap": 50, "splitter": "markdown", "summary_line": False, "path": chroma + ".new"}
    assert os.listdir(chroma) == ["built-by-rebuild"]                                  # the new index is the index
    assert not os.path.exists(chroma + ".new") and not os.path.exists(chroma + ".old")
    assert index_state.read(chroma)["paper.md"]["chunk_size"] == 500
    assert client.get(f"/chats/{chat}/index").json()["stale"] == []                  # no longer out of date


def test_a_failed_rebuild_leaves_the_old_index_alone(client, indexed_chat, monkeypatch):
    chat, chroma, files, _ = indexed_chat
    with open(os.path.join(chroma, "old-index"), "w") as f:
        f.write("old")
    client.put(f"/chats/{chat}/config", json={"chunk_size": 500})
    fake_indexer(monkeypatch, fail=RuntimeError("embedding model not found"))
    _, job = run_rebuild(client, chat)
    assert job["status"] == pstatus.ERROR and "embedding model not found" in job["message"] and "old index is unchanged" in job["message"]
    assert os.listdir(chroma) == ["old-index"] and not os.path.exists(chroma + ".new")
    assert index_state.read(chroma) == {}
    assert client.get(f"/chats/{chat}/index").json()["stale"]                        # still out of date, honestly


def test_leftovers_from_an_interrupted_rebuild_are_cleared(client, indexed_chat, monkeypatch):
    chat, chroma, files, _ = indexed_chat
    os.makedirs(chroma + ".new")
    with open(os.path.join(chroma + ".new", "half-built"), "w") as f:
        f.write("x")
    os.makedirs(chroma + ".old")
    fake_indexer(monkeypatch)
    _, job = run_rebuild(client, chat)
    assert job["status"] == pstatus.COMPLETED and os.listdir(chroma) == ["built-by-rebuild"]
    assert not os.path.exists(chroma + ".old")


def test_progress_is_reported_while_rebuilding(client, indexed_chat, monkeypatch):
    chat, *_ = indexed_chat
    steps = []

    def index(files_path, chroma_path, progress_callback=None, **options):
        os.makedirs(chroma_path, exist_ok=True)
        progress_callback(1, 4, "paper.md")
        steps.append(dict(main.upload_progress[next(iter(main.upload_progress))]))
    monkeypatch.setattr(document_jobs, "index_documents", index)
    run_rebuild(client, chat)
    assert steps[0]["status"] == pstatus.INDEXING and steps[0]["message"] == "chunk 1/4" and 5 < steps[0]["progress"] < 95
    assert steps[0]["current_file"] == "paper.md"


def test_a_rebuild_is_refused_while_documents_are_being_processed(client, indexed_chat, monkeypatch):
    chat, *_ = indexed_chat
    main.upload_progress["busy"] = {"chat_id": chat, "status": pstatus.INDEXING, "progress": 50, "message": "",
                                    "current_file": None, "total_files": 1, "processed_files": 1}
    fake_indexer(monkeypatch)
    response = client.post(f"/chats/{chat}/index/rebuild")
    assert response.status_code == 409
    assert client.get(f"/chats/{chat}/index").json()["rebuilding"] is True
    main.upload_progress.clear()


def test_nothing_to_rebuild(client, monkeypatch):
    chat = client.post("/chats", json={"name": "empty"}).json()["id"]
    monkeypatch.setattr(main, "has_documents", lambda path: False)
    assert client.post(f"/chats/{chat}/index/rebuild").status_code == 400
    assert client.post("/chats/nope/index/rebuild").status_code == 404


def test_a_document_whose_text_is_gone_cannot_be_rebuilt(client, indexed_chat, monkeypatch):
    chat, chroma, files, _ = indexed_chat
    os.remove(os.path.join(files, "paper.md"))
    fake_indexer(monkeypatch)
    response = client.post(f"/chats/{chat}/index/rebuild")
    assert response.status_code == 409 and "paper" in response.json()["detail"]


def test_deleting_or_resetting_forgets_the_record(client, indexed_chat, monkeypatch):
    chat, chroma, files, state = indexed_chat
    index_state.record(chroma, ["paper.md", "other.md"], schema.defaults())
    monkeypatch.setattr(main, "delete_document", lambda name, c, f: True)
    assert client.delete(f"/chats/{chat}/documents/paper").status_code == 200
    assert set(index_state.read(chroma)) == {"other.md"}
    assert client.post(f"/chats/{chat}/database/reset").status_code == 200
    assert index_state.read(chroma) == {}
