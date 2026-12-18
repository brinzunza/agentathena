"""The turn trace and the developer endpoints that explain a reply: its prompt, and a search tried on its own."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

import agent
import agent_tools
import chat_manager
import main
import turn_trace
import turns
from fakes import ScriptedLLM, call, retrieving, text


@pytest.fixture(autouse=True)
def no_documents(monkeypatch):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: False)


def run(chat_id, monkeypatch, llm, question="what is 2+2?", **config):
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    full = {**chat_manager.get_config(chat_id), **config}
    return list(agent.run_agent(chat_id, question, [], full))


def trace_of(events):
    [event] = [e for e in events if e["type"] == "trace"]
    return event["trace"]


# --- what is collected ---

def test_a_reply_ends_with_its_trace_just_before_complete(chat_id, monkeypatch):
    events = run(chat_id, monkeypatch, ScriptedLLM(text("hi")), question="tell me a joke")
    assert [e["type"] for e in events][-2:] == ["trace", "complete"]
    trace = trace_of(events)
    assert trace["version"] == turn_trace.VERSION and trace["steps"] == 0
    assert len(trace["model_calls"]) == 1 and trace["model_calls"][0]["tools"] is True
    assert trace["tools"] == [] and trace["retrievals"] == [] and trace["events"] == []
    json.dumps(trace)                                          # it has to be sendable


def test_tool_calls_are_timed_and_sized(chat_id, monkeypatch):
    trace = trace_of(run(chat_id, monkeypatch, ScriptedLLM(call("calculator", {"expression": "2+2"}), text("4"))))
    [tool] = trace["tools"]
    assert tool["tool"] == "calculator" and tool["status"] == "ok" and tool["chars"] == 1 and tool["step"] == 1
    assert isinstance(tool["ms"], int) and tool["ms"] >= 0
    assert len(trace["model_calls"]) == 2


def test_a_call_that_never_ran_has_no_duration(chat_id, monkeypatch):
    trace = trace_of(run(chat_id, monkeypatch, ScriptedLLM(call("delete_everything", {}), text("sorry"))))
    assert trace["tools"][0]["status"] == "error" and trace["tools"][0]["ms"] is None


def test_token_counts_are_added_up_where_the_provider_reports_them(chat_id, monkeypatch):
    reply = AIMessageChunk(content="hello", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
                           response_metadata={"finish_reason": "stop"})
    trace = trace_of(run(chat_id, monkeypatch, ScriptedLLM([reply]), question="tell me a joke"))
    assert trace["model_calls"][0]["input_tokens"] == 120 and trace["model_calls"][0]["stop"] == "stop"
    assert trace["tokens"] == {"input": 120, "output": 30}


def test_no_token_totals_when_the_provider_gives_none(chat_id, monkeypatch):
    assert "tokens" not in trace_of(run(chat_id, monkeypatch, ScriptedLLM(text("hi")), question="tell me a joke"))


def test_a_continued_reply_says_so(chat_id, monkeypatch):
    cut = AIMessageChunk(content="part one", response_metadata={"done_reason": "length"})
    trace = trace_of(run(chat_id, monkeypatch, ScriptedLLM([cut], text(" and the rest")), question="tell me a long story"))
    assert any("continuation 1" in note for note in trace["events"])
    assert len(trace["model_calls"]) == 2


def test_searches_are_part_of_the_trace(chat_id, monkeypatch):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: True)
    monkeypatch.setattr(agent_tools, "list_documents", lambda *a, **k: [{"name": "policy", "chunk_count": 1}])
    from langchain_core.documents import Document
    child = Document(page_content="Refunds within thirty days.", metadata={"file_name": "policy.md", "start_index": 0, "chunk_length": 26})
    monkeypatch.setattr(agent_tools, "retrieve", retrieving([child], trace={"query": "refunds", "kept": 1, "candidates": [{"rank": 1, "preview": "x"}]}))
    monkeypatch.setattr(agent_tools, "assemble", lambda children, *a, **k: [])
    llm = ScriptedLLM(call("search_documents", {"query": "refunds"}), text("thirty days"))
    trace = trace_of(run(chat_id, monkeypatch, llm, question="what does the policy say about refunds?"))
    assert trace["retrievals"][0]["query"] == "refunds" and trace["tools"][0]["tool"] == "search_documents"


# --- what it says about settings ---

def test_the_trace_names_the_settings_that_differ_and_what_was_sent(chat_id, monkeypatch):
    trace = trace_of(run(chat_id, monkeypatch, ScriptedLLM(text("hi")), question="tell me a joke",
                         llm_provider="ollama", llm_model="qwen3:8b", llm_temperature=0.7, llm_top_p=0.9, llm_seed=7,
                         retrieval_top_k=8))
    assert trace["changed"] == {"llm_provider": "ollama", "llm_model": "qwen3:8b", "llm_temperature": 0.7,
                                "llm_top_p": 0.9, "llm_seed": 7, "retrieval_top_k": 8}
    assert trace["model"]["provider"] == "ollama" and trace["model"]["model"] == "qwen3:8b"
    assert trace["model"]["params"]["temperature"] == 0.7 and trace["model"]["params"]["top_p"] == 0.9
    assert trace["model"]["params"]["seed"] == 7


def test_a_provider_the_chat_chose_shows_its_own_default_model(chat_id):
    model = turn_trace.effective_model({**chat_manager.get_config(chat_id), "llm_provider": "openai"})
    assert model["provider"] == "openai" and model["model"]            # not blank, and not the active provider's model
    named = turn_trace.effective_model({**chat_manager.get_config(chat_id), "llm_provider": "openai", "llm_model": "gpt-x"})
    assert named["model"] == "gpt-x"


def test_claude_is_not_shown_sampling_it_was_not_sent(chat_id):
    model = turn_trace.effective_model({**chat_manager.get_config(chat_id), "llm_provider": "anthropic", "llm_temperature": 0.7, "llm_top_p": 0.5})
    assert model["provider"] == "anthropic" and "temperature" not in model["params"] and "top_p" not in model["params"]


def test_a_long_prompt_addendum_is_shown_by_its_length_not_its_words(chat_id):
    changed = turn_trace.changed_settings({**chat_manager.get_config(chat_id), "llm_system_prompt": "secret instructions " * 20})
    assert changed == {"llm_system_prompt": "400 characters"}
    assert turn_trace.changed_settings({**chat_manager.get_config(chat_id), "llm_system_prompt": "be brief"}) == {"llm_system_prompt": "be brief"}


def test_the_defaults_have_nothing_to_report(chat_id):
    assert turn_trace.changed_settings(chat_manager.get_config(chat_id)) == {}


# --- bounds ---

def test_a_huge_trace_is_cut_down():
    rows = [{"rank": i, "file": "f.md", "preview": "x" * 500} for i in range(60)]
    data = {"retrievals": [{"candidates": [dict(r) for r in rows]} for _ in range(6)]}
    small = turn_trace.shrink(data, limit=60_000)
    assert all("preview" not in row for r in small["retrievals"] for row in r["candidates"])
    data = {"retrievals": [{"candidates": [dict(r, preview="") for r in rows]} for _ in range(6)]}
    smaller = turn_trace.shrink(data, limit=3_000)
    assert all(len(r["candidates"]) == 10 and r["candidates_cut"] == 50 for r in smaller["retrievals"])


def test_the_lists_have_ceilings():
    trace = turn_trace.Trace()
    for i in range(100):
        trace.tool_call(i, "calculator", "ok", 1, 1)
        trace.model_call(1)
        trace.note("x")
    assert len(trace.tools) == turn_trace.MAX_TOOLS and len(trace.model_calls) == turn_trace.MAX_MODEL_CALLS
    assert len(trace.events) == turn_trace.MAX_EVENTS
    assert len(turn_trace.finish(trace, {}, [{"q": i} for i in range(20)], 0)["retrievals"]) == turn_trace.MAX_RETRIEVALS


# --- saved with the reply ---

def test_the_saved_reply_keeps_its_trace(chat_id):
    recorder = turns.TurnRecorder(chat_id, "hello")
    recorder.begin()
    recorder.apply({"type": "chunk", "content": "hi"})
    recorder.apply({"type": "trace", "trace": {"version": 1, "total_ms": 5}})
    recorder.apply({"type": "complete", "response_time": 1.0})
    assert chat_manager.get_messages(chat_id)[-1]["trace"] == {"version": 1, "total_ms": 5}


# --- the prompt view ---

@pytest.fixture
def client():
    return TestClient(main.app)


def test_the_prompt_view_shows_the_system_prompt_and_tools(client, chat_id):
    body = client.get(f"/chats/{chat_id}/prompt").json()
    assert "calculator" in body["system_prompt"] and body["chars"] >= len(body["system_prompt"]) - 50
    assert {t["name"] for t in body["tools"]} >= {"calculator", "current_datetime"}
    assert all(t["description"] for t in body["tools"])


def test_the_prompt_view_follows_the_settings(client, chat_id):
    client.put(f"/chats/{chat_id}/config", json={"tools_disabled": ["calculator"], "llm_system_prompt": "Answer in haiku."})
    body = client.get(f"/chats/{chat_id}/prompt").json()
    assert "Answer in haiku." in body["system_prompt"] and "- calculator:" not in body["system_prompt"]
    assert "calculator" not in {t["name"] for t in body["tools"]}
    assert client.get("/chats/nope/prompt").status_code == 404


# --- trying a search ---

@pytest.fixture
def previews(monkeypatch):
    monkeypatch.setattr(main, "has_documents", lambda path: True)
    seen = []

    def fake(chroma, files, query, config, llm=None):
        seen.append(dict(config))
        return {"query": query, "trace": {"mode": config["retrieval_mode"], "kept": config["retrieval_top_k"]},
                "context": "text", "chars": 4, "pieces": []}
    monkeypatch.setattr(main, "preview_retrieval", fake)
    return seen


def test_a_draft_is_tried_without_being_saved(client, chat_id, previews):
    body = client.post(f"/chats/{chat_id}/retrieval/preview", json={"query": "refunds", "settings": {"retrieval_mode": "mmr", "retrieval_top_k": 9}}).json()
    assert body["draft"]["trace"] == {"mode": "mmr", "kept": 9} and "saved" not in body
    assert body["changed"] == ["retrieval_mode", "retrieval_top_k"]
    assert chat_manager.get_config(chat_id)["retrieval_mode"] == "similarity"


def test_compare_runs_the_saved_settings_too(client, chat_id, previews):
    client.put(f"/chats/{chat_id}/config", json={"retrieval_top_k": 2})
    body = client.post(f"/chats/{chat_id}/retrieval/preview", json={"query": "q", "settings": {"retrieval_mode": "hybrid"}, "compare": True}).json()
    assert body["draft"]["trace"]["mode"] == "hybrid" and body["saved"]["trace"]["mode"] == "similarity"
    assert body["saved"]["trace"]["kept"] == 2 and body["changed"] == ["retrieval_mode"]


def test_an_empty_draft_tries_the_chats_own_settings(client, chat_id, previews):
    body = client.post(f"/chats/{chat_id}/retrieval/preview", json={"query": "q"}).json()
    assert body["changed"] == [] and previews[0]["retrieval_top_k"] == 4


@pytest.mark.parametrize("request_body, field", [
    ({"query": "  "}, "query"),
    ({"query": "x" * 2001}, "query"),
    ({"query": "q", "settings": {"retrieval_top_k": 0}}, "retrieval_top_k"),
    ({"query": "q", "settings": {"retrieval_mode": "vibes"}}, "retrieval_mode"),
])
def test_bad_input_names_the_field(client, chat_id, previews, request_body, field):
    response = client.post(f"/chats/{chat_id}/retrieval/preview", json=request_body)
    assert response.status_code == 422 and response.json()["detail"][0]["field"] == field
    assert previews == []


def test_nothing_to_search(client, chat_id, monkeypatch):
    monkeypatch.setattr(main, "has_documents", lambda path: False)
    assert client.post(f"/chats/{chat_id}/retrieval/preview", json={"query": "q"}).status_code == 400
    assert client.post("/chats/nope/retrieval/preview", json={"query": "q"}).status_code == 404


def test_a_failing_search_is_reported(client, chat_id, monkeypatch):
    monkeypatch.setattr(main, "has_documents", lambda path: True)

    def boom(*a, **k):
        raise RuntimeError("embedding model not found")
    monkeypatch.setattr(main, "preview_retrieval", boom)
    response = client.post(f"/chats/{chat_id}/retrieval/preview", json={"query": "q"})
    assert response.status_code == 500 and "the search failed" in response.json()["detail"]
