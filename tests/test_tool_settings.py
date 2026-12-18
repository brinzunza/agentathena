"""The tool settings: which tools are offered, who decides whether they ask, and the limits on each."""

import os
import time

import pytest

import agent
import agent_tools as tools
import approvals
import chat_manager
import settings_schema as schema
from fakes import ScriptedLLM, call, text


def box(chat_id, monkeypatch, documents=False, **config):
    monkeypatch.setattr(tools, "has_documents", lambda path: documents)
    return tools.ToolBox(chat_id, {**chat_manager.get_config(chat_id), **config})


def names(toolbox, **kwargs):
    return {tool.name for tool in toolbox.tools(**kwargs)}


# --- which tools are offered ---

def test_everything_is_offered_by_default(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch, permission_mode="bypass")
    toolbox.context_tools_allowed = set(schema.TOOL_NAMES)
    assert names(toolbox) == set(schema.TOOL_NAMES)


@pytest.mark.parametrize("off", [["calculator"], ["search_documents", "read_document"], ["web_search"], ["run_python", "save_code"]])
def test_a_tool_can_be_switched_off(chat_id, monkeypatch, off):
    toolbox = box(chat_id, monkeypatch, permission_mode="bypass", tools_disabled=off)
    assert not names(toolbox) & set(off)
    assert names(toolbox) >= set(schema.TOOL_NAMES) - set(off) - {"compact_context", "keep_only_context", "forget_context", "remember"}


def test_the_old_web_switch_still_works(chat_id, monkeypatch):
    assert not names(box(chat_id, monkeypatch, web_search_enabled=False)) & {"web_search", "fetch_url"}
    assert {"web_search", "fetch_url"} <= names(box(chat_id, monkeypatch, web_search_enabled=True))


def test_context_tools_can_be_switched_off_too(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch, tools_disabled=["remember"])
    toolbox.context_tools_allowed = {"remember", "forget_context"}
    assert names(toolbox) >= {"forget_context"} and "remember" not in names(toolbox)


def test_safe_mode_still_means_no_code_whatever_the_overrides_say(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch, permission_mode="safe", tools_permissions={"run_python": "allow", "save_code": "allow"})
    assert not names(toolbox) & {"run_python", "save_code"}


def test_deny_removes_a_tool(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch, permission_mode="bypass", tools_permissions={"run_python": "deny"})
    assert "run_python" not in names(toolbox) and "save_code" in names(toolbox)


def test_the_model_cannot_call_a_tool_that_is_off(chat_id, monkeypatch):
    monkeypatch.setattr(tools, "has_documents", lambda path: False)
    llm = ScriptedLLM(call("calculator", {"expression": "2+2"}), text("sorry"))
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    config = {**chat_manager.get_config(chat_id), "tools_disabled": ["calculator"]}
    events = list(agent.run_agent(chat_id, "what is 2+2?", [], config))
    result = next(e for e in events if e["type"] == "step_result")
    assert result["status"] == "error" and "no tool called" in result["result"]
    assert "calculator" not in llm.bound_names


def test_the_prompt_lists_only_the_tools_that_are_on(chat_id, monkeypatch):
    monkeypatch.setattr(tools, "has_documents", lambda path: False)
    llm = ScriptedLLM(text("4"))
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    config = {**chat_manager.get_config(chat_id), "tools_disabled": ["calculator"]}
    list(agent.run_agent(chat_id, "what is 2+2?", [], config))
    system = llm.calls[0][0].content
    assert "calculator" not in system and "current_datetime" in system


# --- documents with their tools off ---

def test_documents_nobody_can_read_are_said_so(chat_id, monkeypatch):
    monkeypatch.setattr(tools, "has_documents", lambda path: True)
    monkeypatch.setattr(tools, "list_documents", lambda *a, **k: [{"name": "policy", "chunk_count": 3}])
    llm = ScriptedLLM(text("I can't read them"))
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    config = {**chat_manager.get_config(chat_id), "tools_disabled": ["search_documents", "read_document", "list_documents"]}
    list(agent.run_agent(chat_id, "what does the policy say?", [], config))
    system = llm.calls[0][0].content
    assert "switched off in this chat" in system and "Search them" not in system


def test_the_web_is_not_held_back_for_documents_that_cannot_be_searched(chat_id, monkeypatch):
    monkeypatch.setattr(tools, "has_documents", lambda path: True)
    monkeypatch.setattr(tools, "list_documents", lambda *a, **k: [{"name": "policy", "chunk_count": 3}])
    monkeypatch.setattr(tools, "search_web", lambda query, **kw: ([{"title": "T", "href": "", "body": "b"}], ""))
    llm = ScriptedLLM(call("web_search", {"query": "news"}), text("done"))
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    config = {**chat_manager.get_config(chat_id), "tools_disabled": ["search_documents", "read_document", "list_documents"]}
    events = list(agent.run_agent(chat_id, "what is the news today?", [], config))
    assert next(e for e in events if e["type"] == "step_result")["status"] == "ok"


def test_small_documents_are_not_read_ahead_when_their_tools_are_off(chat_id, monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "has_documents", lambda path: True)
    monkeypatch.setattr(tools, "list_documents", lambda *a, **k: [{"name": "memo", "chunk_count": 1}])
    llm = ScriptedLLM(text("ok"))
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    called = []
    monkeypatch.setattr(tools.ToolBox, "small_documents", lambda self, limit=None: called.append(1) or [("memo", "text")])
    config = {**chat_manager.get_config(chat_id), "tools_disabled": ["search_documents", "read_document", "list_documents"]}
    list(agent.run_agent(chat_id, "summarize this document", [], config))
    assert called == []


# --- who decides whether a tool asks ---

def test_how_a_call_proceeds_by_override():
    mode, chat = "ask", "c1"
    assert approvals.how_it_proceeds(mode, chat, approvals.KIND_CODE, []) is None
    assert approvals.how_it_proceeds(mode, chat, approvals.KIND_CODE, [], "allow") == approvals.TOOL
    assert approvals.how_it_proceeds("bypass", chat, approvals.KIND_CODE, [], "ask") is None       # asks even in bypass
    assert approvals.how_it_proceeds("bypass", chat, approvals.KIND_CODE, [], "inherit") == approvals.BYPASS
    assert approvals.how_it_proceeds(mode, chat, approvals.KIND_CODE, ["it deletes whole folders"], "allow") is None
    approvals.allow_for_chat(chat, approvals.KIND_CODE)
    assert approvals.how_it_proceeds(mode, chat, approvals.KIND_CODE, [], "ask") is None            # even if allowed for the chat
    approvals.forget_chat(chat)


def test_a_tool_set_to_allow_runs_without_asking(chat_id, monkeypatch):
    monkeypatch.setattr(tools, "run_python_code", lambda code, workspace: "1")
    toolbox = box(chat_id, monkeypatch, permission_mode="ask", tools_permissions={"run_python": "allow"})
    assert toolbox.permission_prompt("run_python", {"code": "print(1)"}) is None
    assert toolbox.unasked_basis("run_python", {"code": "print(1)"}) == approvals.TOOL
    assert box(chat_id, monkeypatch, permission_mode="ask").permission_prompt("run_python", {"code": "print(1)"}) is not None


def test_risky_code_is_still_asked_about_when_a_tool_is_set_to_allow(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch, permission_mode="ask", tools_permissions={"run_python": "allow"})
    assert toolbox.permission_prompt("run_python", {"code": "import shutil; shutil.rmtree('data')"}) is not None


def say_code(chat_id):
    chat_manager.save_messages(chat_id, [{"role": "user", "content": "write it"},
                                         {"role": "assistant", "content": "```python\nx = 1\n```"}])


def test_a_tool_set_to_ask_asks_even_in_bypass_mode(chat_id, monkeypatch, tmp_path):
    say_code(chat_id)
    target = {"path": os.path.join(chat_manager.get_workspace_path(chat_id), "x.py")}
    toolbox = box(chat_id, monkeypatch, permission_mode="bypass", tools_permissions={"save_code": "ask"})
    kind, _ = toolbox.permission_prompt("save_code", target)
    assert kind == approvals.KIND_SAVE
    assert box(chat_id, monkeypatch, permission_mode="bypass").permission_prompt("save_code", target) is None


def test_the_override_is_per_tool(chat_id, monkeypatch, tmp_path):
    say_code(chat_id)
    toolbox = box(chat_id, monkeypatch, permission_mode="ask", tools_permissions={"run_python": "allow"})
    assert toolbox.permission_override("run_python") == "allow" and toolbox.permission_override("save_code") == "inherit"
    assert toolbox.permission_prompt("save_code", {"path": os.path.join(chat_manager.get_workspace_path(chat_id), "x.py")}) is not None


# --- limits ---

def test_the_default_limits_are_the_old_ones(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch)
    assert toolbox.setting("tools_page_chars") == tools.MAX_TOOL_OUTPUT_CHARS
    assert toolbox.setting("tools_code_output_chars") == tools.MAX_PYTHON_OUTPUT_CHARS
    assert toolbox.setting("tools_web_excerpt_chars") == tools.PAGE_EXCERPT_CHARS
    assert toolbox.setting("tools_code_timeout") == tools.PYTHON_TIMEOUT_SECONDS
    assert toolbox.setting("tools_preread_chars") == tools.MAX_AUTO_READ_CHARS
    assert toolbox.setting("tools_web_pages") == tools.PAGES_TO_READ and toolbox.setting("tools_web_results") == 5


def test_the_plain_call_stays_plain(chat_id, monkeypatch):
    seen = []
    monkeypatch.setattr(tools, "run_python_code", lambda *a, **k: seen.append((a, k)) or "1")
    box(chat_id, monkeypatch, permission_mode="bypass").run_python("print(1)")
    box(chat_id, monkeypatch, permission_mode="bypass", tools_code_timeout=5, tools_code_output_chars=1000).run_python("print(1)")
    assert seen[0][1] == {} and seen[1][1] == {"timeout": 5, "max_output": 1000}


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "workspace"
    folder.mkdir()
    return str(folder)


def test_code_stops_at_the_chosen_time(workspace):
    started = time.time()
    result = tools.run_python_code("while True: pass", workspace, timeout=2)
    assert "stopped: ran longer than 2 seconds" in result and time.time() - started < 10


def test_code_output_is_cut_where_asked(workspace):
    result = tools.run_python_code("print('x' * 5000)", workspace, max_output=1000)
    assert len(result) < 1200 and "truncated" in result
    assert "truncated" not in tools.run_python_code("print('x' * 5000)", workspace)


def test_the_page_limit_applies_to_fetch_url(chat_id, monkeypatch):
    got = []
    monkeypatch.setattr(tools, "fetch_page", lambda url, limit=None: got.append(limit) or "page")
    box(chat_id, monkeypatch, tools_page_chars=1500).fetch_url("https://example.test/")
    assert got == [1500]


def test_web_search_follows_its_settings(chat_id, monkeypatch):
    asked = {}
    hits = [{"title": f"T{i}", "href": f"https://example.test/{i}", "body": f"snippet {i}"} for i in range(1, 6)]
    monkeypatch.setattr(tools, "search_web", lambda query, **kw: asked.update(kw) or (hits, ""))
    monkeypatch.setattr(tools, "fetch_page", lambda url, limit=None: f"[limit {limit}] " + "word " * 1000)
    result = box(chat_id, monkeypatch, tools_web_results=3, tools_web_pages=1, tools_web_excerpt_chars=300, tools_page_chars=2000).web_search("q")
    assert asked == {"max_results": 3}
    assert result.count("[https://example.test/") == 1                 # one page read
    assert "[limit 2000]" in result and "truncated" in result            # the page is cut to the excerpt size
    snippets_only = box(chat_id, monkeypatch, tools_web_pages=0).web_search("q")
    assert "text from the top pages" not in snippets_only


def test_read_document_pages_are_as_long_as_asked(chat_id, monkeypatch, tmp_path):
    toolbox = box(chat_id, monkeypatch, documents=True, tools_read_chars=500)
    monkeypatch.setattr(tools, "list_documents", lambda *a, **k: [{"name": "doc", "chunk_count": 1}])
    toolbox.files_path = str(tmp_path)
    (tmp_path / "doc.md").write_text("x" * 2000)
    first = toolbox.read_document("doc")
    assert first.startswith("x" * 500 + "\n[characters 0-500 of 2000; call again with offset=500")
    assert "x" * 501 not in first


def test_the_tool_description_says_the_page_size(chat_id, monkeypatch):
    toolbox = box(chat_id, monkeypatch, tools_read_chars=1500)
    described = {t.name: t.description for t in toolbox.tools()}
    assert "1500 characters at a time" in described["read_document"]
    assert "4000 characters at a time" in {t.name: t.description for t in box(chat_id, monkeypatch).tools()}["read_document"]


def test_small_documents_use_the_chosen_size(chat_id, monkeypatch, tmp_path):
    toolbox = box(chat_id, monkeypatch, documents=True, tools_preread_chars=500)
    monkeypatch.setattr(tools, "list_documents", lambda *a, **k: [{"name": "doc", "chunk_count": 1}])
    toolbox.files_path = str(tmp_path)
    (tmp_path / "doc.md").write_text("y" * 400)
    assert toolbox.small_documents() == [("doc", "y" * 400)]
    toolbox.config = {**toolbox.config, "tools_preread_chars": 300}
    assert toolbox.small_documents() == []
    toolbox.config = {**toolbox.config, "tools_preread_chars": 0}
    assert toolbox.small_documents(limit=None) == []                    # 0: always search
    assert toolbox.small_documents(limit=1000) == [("doc", "y" * 400)]   # an explicit limit still wins
