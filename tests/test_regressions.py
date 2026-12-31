"""One test per bug that was found by reading the code rather than by a failing feature."""

import json
import os
import socket

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import agent_tools
import approvals
import branches
import chat_manager
import file_changes
import llm_config
import main
import research
import retrieval
import turns
import uploads


@pytest.fixture
def client():
    return TestClient(main.app)


# --- chats ---

def test_one_damaged_chat_does_not_hide_the_others(client, chat_id):
    for name, text in (("broken", "{not json"), ("empty", "{}")):
        os.makedirs(os.path.join(chat_manager.CHATS_ROOT, name))
        with open(os.path.join(chat_manager.CHATS_ROOT, name, "meta.json"), "w") as f:
            f.write(text)
    assert [c["id"] for c in client.get("/chats").json()] == [chat_id]
    assert client.delete(f"/chats/{chat_id}").status_code == 200


def test_an_unreadable_index_does_not_take_every_chat_off_the_screen(client, chat_id, monkeypatch):
    monkeypatch.setattr(chat_manager, "list_documents", lambda *a: (_ for _ in ()).throw(RuntimeError("corrupt")))
    assert client.get("/chats").json()[0]["document_count"] == 0


def test_a_copy_that_fails_leaves_nothing_behind(chat_id, monkeypatch):
    monkeypatch.setattr(chat_manager.shutil, "copytree", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        chat_manager.create_chat("copy", copy_from=chat_id)
    assert os.listdir(chat_manager.CHATS_ROOT) == [chat_id]


def test_every_route_says_404_for_a_chat_that_does_not_exist(client):
    for method, path, body in (("get", "messages", None), ("put", "messages", {"messages": []}), ("get", "documents", None),
                               ("get", "config", None), ("post", "branch", {}), ("delete", "", None)):
        response = client.request(method, f"/chats/nope/{path}".rstrip("/"), json=body)
        assert response.status_code == 404, path
    assert client.patch("/chats/nope", json={"name": "x"}).status_code == 404


def test_failed_atomic_writes_leave_the_old_file_and_no_temporary_one(tmp_path):
    folder = tmp_path / "here"
    folder.mkdir()
    path = folder / "a.json"
    chat_manager._write_json_atomic(str(path), {"a": 1})
    with pytest.raises(TypeError):
        chat_manager._write_json_atomic(str(path), {"a": object()})
    assert os.listdir(folder) == ["a.json"] and json.loads(path.read_text()) == {"a": 1}


# --- turns ---

def test_a_stopped_reply_does_not_write_over_the_one_that_replaced_it(chat_id):
    first = turns.TurnRecorder(chat_id, "q")
    first.begin()
    first.apply({"type": "chunk", "content": "old"})
    chat_manager.save_messages(chat_id, [])             # stopped, and the exchange was taken back to ask again
    second = turns.TurnRecorder(chat_id, "q")
    second.begin()
    first.interrupted()
    second.apply({"type": "chunk", "content": "new"})
    second.apply({"type": "complete", "response_time": 1})
    question, reply = chat_manager.get_messages(chat_id)
    assert reply["content"] == "new" and "streaming" not in reply and "turn" not in reply


def test_a_reply_to_a_deleted_chat_just_stops(chat_id):
    recorder = turns.TurnRecorder(chat_id, "q")
    recorder.begin()
    chat_manager.delete_chat(chat_id)
    recorder.apply({"type": "notice", "message": "x"})
    recorder.interrupted()
    assert not chat_manager.chat_exists(chat_id)


def test_a_branch_made_while_a_reply_is_written_is_not_left_streaming(chat_id):
    recorder = turns.TurnRecorder(chat_id, "q")
    recorder.begin()
    recorder.apply({"type": "step", "id": 1, "tool": "web_search"})
    copied = chat_manager.get_messages(branches.create_branch(chat_id)["id"])[-1]
    assert "streaming" not in copied and copied["steps"][0]["status"] == "stopped"
    assert chat_manager.get_messages(chat_id)[-1]["streaming"] is True


# --- retrieval ---

def test_list_markers_are_removed_but_numbers_are_kept():
    assert retrieval._clean_lines('1. first\n2) second\n- third\n3.5 GHz limits\n"quoted"', 9) == [
        "first", "second", "third", "3.5 GHz limits", "quoted"]
    assert research._parse_plan("1. **What is the limit?**\n2.4 GHz band rules in the EU") == [
        "What is the limit?", "2.4 GHz band rules in the EU"]


def test_mmr_picks_the_same_order_as_its_definition():
    rng = np.random.default_rng(3)
    question = rng.random(6)
    cands = [retrieval.Candidate(str(i), Document(page_content=str(i)), embedding=rng.random(6)) for i in range(25)]
    for cand in cands:
        cand.vector = retrieval._cosine(question, cand.embedding)
    left, picked = list(cands), []
    while left:
        def value(c):
            near = max((retrieval._cosine(c.embedding, p.embedding) for p in picked), default=0.0)
            return 0.5 * c.vector - 0.5 * near, c.vector
        picked.append(max(left, key=value))
        left.remove(picked[-1])
    assert retrieval._mmr_order(cands, 0.5) == [c.id for c in picked]


# --- tools ---

@pytest.mark.parametrize("expression, expected", [
    ("max(5,100)", "100"), ("min(1,234)", "1"), ("1,234 * 2", "2468"), ("sqrt(1,024)", "32"), ("max(3, (1,000 + 1))", "1001"),
    ("2^10", "1024"),
])
def test_commas_separate_arguments_and_thousands(expression, expected):
    assert agent_tools.evaluate_expression(expression) == expected


@pytest.mark.parametrize("expression", ["9**999**999", "((9**999)**999)**999", "(-8)**0.5", "10**999*10**999*10**999*10**999*10**999",
                                        "(" * 5000 + "1" + ")" * 5000, "-" * 5000 + "1"])
def test_expressions_that_cannot_be_answered_say_so_at_once(expression):
    assert agent_tools.evaluate_expression(expression).startswith("error:")


@pytest.mark.parametrize("url", ["http://example.com:99999/", "http://[bad/", "http://" + "a" * 70 + ".com/", "http://100.64.0.1/",
                                 "http://[::ffff:127.0.0.1]/", "http://169.254.169.254/"])
def test_addresses_that_must_not_be_fetched_are_refused_not_crashed_on(url, monkeypatch):
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: real(host, *a, flags=socket.AI_NUMERICHOST)
                        if host[0].isdigit() or ":" in host else "x".encode("idna") and host.encode("idna") and [])
    assert agent_tools.check_public_url(url)


def test_a_page_in_an_unknown_encoding_is_still_read(monkeypatch):
    monkeypatch.setattr(agent_tools, "check_public_url", lambda url: None)
    client = httpx.Client
    transport = httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "text/plain; charset=nonsense-9"}, content=b"hello"))
    monkeypatch.setattr(agent_tools.httpx, "Client", lambda **k: client(transport=transport))
    assert agent_tools.fetch_page("http://example.com") == "hello"


def test_code_runs_in_a_folder_with_a_broken_link(tmp_path):
    os.symlink(tmp_path / "missing", tmp_path / "link")
    out = agent_tools.run_python_code("open('made.txt','w').write('x'); print('ran')", str(tmp_path))
    assert out.startswith("ran") and "made.txt" in out and "_athena" not in out and "link" not in out


@pytest.mark.parametrize("target", ["/", "~", "~/", "~/*", "/*", '"$HOME"', "$HOME/", '"$HOME"/*', "${HOME}", "/Users/me", "/Users/me/"])
def test_deleting_everything_is_refused(target):
    assert approvals.hard_block(f"os.system('rm -rf {target}')") or approvals.hard_block(f"rm -rf {target}")


@pytest.mark.parametrize("command", ["rm -rf build", "rm -rf *", "rm -rf ./x", "rm -rf ~/Desktop/old", "rm -rf /tmp/x", "rm -rf /Users/me/app/build", "rm notes.txt"])
def test_deleting_one_thing_is_a_question_not_a_refusal(command):
    assert approvals.hard_block(command) is None


def test_files_past_the_limit_are_not_reported_as_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(file_changes, "MAX_SNAPSHOT_FILES", 3)
    for n in range(6):
        (tmp_path / f"f{n}.txt").write_text("x")
    before = file_changes.snapshot_workspace(str(tmp_path))
    (tmp_path / "a_new.txt").write_text("hello")
    changes = file_changes.FileChanges()
    changes.record_workspace(str(tmp_path), "", before, file_changes.snapshot_workspace(str(tmp_path)))
    assert [(c["path"], c["status"]) for c in changes.summary()] == [("a_new.txt", "created")]


# --- uploads and settings ---

def test_the_same_upload_named_twice_is_one_file(chat_id, tmp_path):
    data = b"%PDF-1.4"
    session = uploads.create_session(chat_id, "a.pdf", len(data))["upload_id"]
    uploads.append_chunk(chat_id, session, 0, data)
    assert len(uploads.finalize(chat_id, [session, session], str(tmp_path / "out"))) == 1


def test_names_that_differ_only_in_case_do_not_overwrite_each_other():
    assert uploads._unique_name("A.pdf", {"a.pdf"}) == "A (2).pdf"


def test_a_long_name_in_a_wide_alphabet_fits_the_file_system():
    assert len(uploads.sanitize_filename("報" * 150 + ".pdf").encode()) <= 255


@pytest.mark.parametrize("line", ["OLLAMA_MODEL=old", "export OLLAMA_MODEL=old", "OLLAMA_MODEL = old", "OLLAMA_MODEL=a\nOLLAMA_MODEL=b"])
def test_a_setting_is_replaced_however_it_was_written(env_file, monkeypatch, line):
    env_file.write_text(f"# mine\n{line}\nOTHER=1")
    monkeypatch.setenv("OLLAMA_MODEL", "old")
    llm_config._write_env_value("OLLAMA_MODEL", "new")
    assert env_file.read_text() == "# mine\nOLLAMA_MODEL=new\nOTHER=1\n"
    llm_config._remove_env_value("OLLAMA_MODEL")
    assert env_file.read_text() == "# mine\nOTHER=1\n"


def test_a_value_cannot_add_a_line_of_its_own(client, env_file):
    response = client.post("/settings/api-key", json={"provider": "openai", "api_key": "x\nLLM_PROVIDER=ollama"})
    assert response.status_code == 400 and env_file.read_text() == ""


# ------------------------------------------------------------------ names, workspaces and jobs in the background

def test_a_new_chats_name_is_limited_like_a_renamed_ones(chat_id):
    with pytest.raises(ValueError, match="at most 80"):
        chat_manager.create_chat("x" * 81)
    with pytest.raises(ValueError, match="at most 80"):
        chat_manager.rename_chat(chat_id, "x" * 81)
    assert chat_manager.create_chat("x" * 80)["name"] == "x" * 80


def test_the_browser_allows_names_as_long_as_the_server_does():
    path = os.path.join(os.path.dirname(__file__), "..", "frontend", "src", "branches.js")
    with open(path, encoding="utf-8") as f:
        assert f"MAX_CHAT_NAME = {chat_manager.MAX_CHAT_NAME_CHARS};" in f.read()


def test_code_run_for_a_deleted_chat_leaves_no_folder_behind(chat_id):
    chat_manager.delete_chat(chat_id)
    with pytest.raises(chat_manager.ChatNotFound):
        chat_manager.get_workspace_path(chat_id)
    assert not os.path.exists(os.path.join(chat_manager.CHATS_ROOT, chat_id))


def test_the_index_report_names_the_job_working_on_it(chat_id):
    import document_jobs
    import main
    import processing_status
    assert main.index_report(chat_id)["job"] is None
    job = document_jobs.new_job(chat_id, processing_status.INDEXING, 1)
    try:
        report = main.index_report(chat_id)
        assert report["job"] == job and report["rebuilding"] is True
    finally:
        del document_jobs.upload_progress[job]
