"""The settings schema, how it is stored and what the endpoints do with it."""

import json
import os

import pytest
from fastapi.testclient import TestClient

import chat_manager
import main
import settings_schema as schema


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def api_chat(client):
    return client.post("/chats", json={"name": "settings test"}).json()["id"]


# --- the schema itself ---

def test_every_field_is_well_formed():
    seen = set()
    for spec in schema.FIELDS:
        assert spec["key"] not in seen, spec["key"]
        seen.add(spec["key"])
        assert spec["group"] in {g["key"] for g in schema.GROUPS}, spec["key"]
        assert spec["label"] and spec["help"], spec["key"]
        # a default has to pass its own check, or a fresh chat would fail to save
        assert schema._check(spec, spec["default"]) == spec["default"], spec["key"]
        for needed, values in spec.get("requires", {}).items():
            assert needed in schema.FIELDS_BY_KEY, (spec["key"], needed)
            allowed = [c["value"] for c in schema.FIELDS_BY_KEY[needed].get("choices", [])] or [True, False]
            assert set(values) <= set(allowed), (spec["key"], needed)


def test_defaults_are_independent_copies():
    a, b = schema.defaults(), schema.defaults()
    a["llm_stop"].append("x")
    a["tools_permissions"]["run_python"] = "deny"
    assert b["llm_stop"] == [] and b["tools_permissions"] == {}
    assert schema.defaults()["llm_stop"] == []


def test_defaults_are_valid_as_a_whole():
    config, errors = schema.validate(schema.defaults())
    assert errors == []
    assert config == schema.defaults()


def test_tool_names_match_the_tools_the_agent_offers(chat_id):
    import agent_tools
    toolbox = agent_tools.ToolBox(chat_id, {**schema.defaults(), "permission_mode": "bypass"}, interactive=False)
    toolbox.context_tools_allowed = set(schema.TOOL_NAMES)
    assert {t.name for t in toolbox.tools()} == set(schema.TOOL_NAMES)


def test_old_settings_keep_their_meaning():
    defaults = schema.defaults()
    assert defaults["max_agent_steps"] == 8 and defaults["permission_mode"] == "ask"
    assert defaults["context_enabled"] is True and defaults["web_search_enabled"] is True
    # the knobs added since must default to what the app did before they existed
    assert defaults["llm_temperature"] == 0.0 and defaults["retrieval_mode"] == "similarity"
    assert defaults["chunk_size"] == 1200 and defaults["chunk_overlap"] == 200
    assert defaults["retrieval_parent_size"] == 3000 and defaults["retrieval_parent_max_chars"] == 4000
    assert defaults["retrieval_total_chars"] == 9000 and defaults["tools_page_chars"] == 6000 and defaults["tools_code_output_chars"] == 8000


# --- validation ---

@pytest.mark.parametrize("key,value", [
    ("llm_temperature", 2.5), ("llm_temperature", -0.1), ("llm_temperature", "hot"), ("llm_temperature", True),
    ("llm_top_p", 1.5), ("retrieval_top_k", 0), ("retrieval_top_k", 31), ("retrieval_top_k", 2.5),
    ("retrieval_mode", "vibes"), ("llm_provider", "bing"), ("llm_model", "x" * 500), ("llm_stop", ["a", "b", "c", "d", "e"]),
    ("llm_stop", "stop"), ("tools_disabled", ["rm_rf"]), ("tools_permissions", {"calculator": "deny"}), ("tools_permissions", {"web_search": "ask"}),
    ("tools_permissions", {"run_python": "maybe"}), ("chunk_size", 100), ("agent_enabled", "yes"),
    ("retrieval_files", [3]), ("llm_temperature", float("nan")),
])
def test_bad_values_are_named(key, value):
    _, errors = schema.validate({key: value})
    assert [e["field"] for e in errors] == [key]
    assert errors[0]["message"]


def test_good_values_are_cleaned():
    config, errors = schema.validate({
        "llm_temperature": 1, "retrieval_top_k": 6.0, "llm_model": "  gpt-4o  ", "llm_stop": [" END ", "END", "", "STOP"],
        "tools_disabled": ["web_search", "calculator", "web_search"], "tools_permissions": {"run_python": "inherit", "save_code": "deny"},
    })
    assert errors == []
    assert config["llm_temperature"] == 1.0 and config["retrieval_top_k"] == 6 and isinstance(config["retrieval_top_k"], int)
    assert config["llm_model"] == "gpt-4o"
    assert config["llm_stop"] == ["END", "STOP"]
    assert config["tools_disabled"] == ["calculator", "web_search"]            # stable order, no repeats
    assert config["tools_permissions"] == {"save_code": "deny"}               # "inherit" is just absent


def test_unknown_keys_are_ignored():
    config, errors = schema.validate({"from_the_future": 1, "max_agent_steps": 3})
    assert errors == [] and "from_the_future" not in config and config["max_agent_steps"] == 3


def test_changes_are_laid_over_what_is_there():
    base = {**schema.defaults(), "retrieval_top_k": 9}
    config, _ = schema.validate({"llm_temperature": 0.5}, base)
    assert config["retrieval_top_k"] == 9 and config["llm_temperature"] == 0.5


def test_settings_that_depend_on_each_other():
    _, errors = schema.validate({"chunk_size": 500, "chunk_overlap": 500})
    assert [e["field"] for e in errors] == ["chunk_overlap"]
    _, errors = schema.validate({"retrieval_top_k": 8, "retrieval_candidates": 5})
    assert [e["field"] for e in errors] == ["retrieval_candidates"]
    assert schema.validate({"retrieval_top_k": 8, "retrieval_candidates": 0})[1] == []
    assert schema.validate({"retrieval_top_k": 8, "retrieval_candidates": 8})[1] == []


# --- reading is lenient ---

def test_sanitize_clamps_and_defaults():
    config = schema.sanitize({
        "retrieval_top_k": 500, "llm_temperature": -4, "retrieval_mode": "vibes", "llm_stop": "nope",
        "max_agent_steps": "lots", "chunk_size": 1000, "chunk_overlap": 5000, "mystery": 1,
    })
    assert config["retrieval_top_k"] == 30
    assert config["llm_temperature"] == 0.0
    assert config["retrieval_mode"] == "similarity"
    assert config["llm_stop"] == []
    assert config["max_agent_steps"] == 8
    assert config["chunk_overlap"] < config["chunk_size"]
    assert "mystery" not in config
    assert schema.validate(config)[1] == []                    # what comes out of sanitize always passes validate


@pytest.mark.parametrize("junk", [None, [], "text", 3, {"a": {"b": 1}}])
def test_sanitize_never_raises(junk):
    assert schema.sanitize(junk) == schema.defaults()


def test_helpers():
    config = schema.defaults()
    assert schema.differs_from_default(config) == []
    config.update(retrieval_top_k=6, llm_stop=["x"])
    assert set(schema.differs_from_default(config)) == {"retrieval_top_k", "llm_stop"}
    assert "web_search" in schema.enabled_tools(config)
    config.update(web_search_enabled=False, tools_disabled=["calculator"])
    names = schema.enabled_tools(config)
    assert "web_search" not in names and "fetch_url" not in names and "calculator" not in names and "run_python" in names


# --- how a chat stores them ---

def test_a_chat_with_an_old_config_file_still_loads(chat_id):
    old = {"context_enabled": False, "max_context_entries": 2, "max_context_tokens": 1000, "auto_compact": True,
           "agent_enabled": False, "permission_mode": "safe", "max_agent_steps": 5, "web_search_enabled": False}
    with open(chat_manager._config_path(chat_id), "w") as f:
        json.dump(old, f)
    config = chat_manager.get_config(chat_id)
    assert {k: config[k] for k in old} == old
    assert config["retrieval_top_k"] == 4 and config["llm_temperature"] == 0.0


@pytest.mark.parametrize("content", ["", "{not json", "[1, 2]", '"text"', "null"])
def test_a_damaged_config_file_is_just_the_defaults(chat_id, content):
    with open(chat_manager._config_path(chat_id), "w") as f:
        f.write(content)
    assert chat_manager.get_config(chat_id) == schema.defaults()


def test_save_keeps_only_known_settings(chat_id):
    saved = chat_manager.save_config(chat_id, {"retrieval_top_k": 7, "junk": 1})
    assert saved["retrieval_top_k"] == 7 and "junk" not in saved
    assert "junk" not in json.load(open(chat_manager._config_path(chat_id)))


def test_new_chats_start_from_saved_defaults(client):
    first = client.post("/chats", json={"name": "before"}).json()["id"]
    saved = client.put("/settings/defaults", json={"retrieval_top_k": 9, "llm_temperature": 0.7}).json()
    assert saved["saved"] and saved["settings"]["retrieval_top_k"] == 9

    second = client.post("/chats", json={"name": "after"}).json()["id"]
    assert client.get(f"/chats/{second}/config").json()["retrieval_top_k"] == 9
    assert client.get(f"/chats/{second}/config").json()["llm_temperature"] == 0.7
    assert client.get(f"/chats/{first}/config").json()["retrieval_top_k"] == 4         # existing chats are left alone

    assert client.delete("/settings/defaults").json()["saved"] is False
    third = client.post("/chats", json={"name": "later"}).json()["id"]
    assert client.get(f"/chats/{third}/config").json()["retrieval_top_k"] == 4


def test_saved_defaults_are_validated(client):
    response = client.put("/settings/defaults", json={"retrieval_top_k": 0})
    assert response.status_code == 422 and response.json()["detail"][0]["field"] == "retrieval_top_k"
    assert client.get("/settings/defaults").json()["saved"] is False


def test_a_branch_keeps_the_settings(client, api_chat):
    import branches
    client.put(f"/chats/{api_chat}/config", json={"retrieval_mode": "hybrid", "llm_temperature": 0.4})
    chat_manager.save_messages(api_chat, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    meta = branches.create_branch(api_chat, None, 1)
    config = client.get(f"/chats/{meta['id']}/config").json()
    assert config["retrieval_mode"] == "hybrid" and config["llm_temperature"] == 0.4


# --- endpoints ---

def test_schema_endpoint(client):
    body = client.get("/settings/schema").json()
    assert {g["key"] for g in body["groups"]} == {"model", "retrieval", "chunking", "tools", "context", "agent"}
    assert {f["key"] for f in body["fields"]} == set(schema.FIELDS_BY_KEY)
    assert body["tools"] == list(schema.TOOL_NAMES)


def test_partial_updates(client, api_chat):
    before = client.get(f"/chats/{api_chat}/config").json()
    after = client.put(f"/chats/{api_chat}/config", json={"retrieval_top_k": 8}).json()
    assert after == {**before, "retrieval_top_k": 8}
    assert client.get(f"/chats/{api_chat}/config").json() == after


def test_errors_say_which_setting_and_why(client, api_chat):
    response = client.put(f"/chats/{api_chat}/config", json={"llm_temperature": 9, "chunk_size": 100, "retrieval_mode": "x"})
    assert response.status_code == 422
    assert {e["field"] for e in response.json()["detail"]} == {"llm_temperature", "chunk_size", "retrieval_mode"}
    assert client.get(f"/chats/{api_chat}/config").json() == schema.defaults()           # nothing was half-applied
    assert client.put(f"/chats/{api_chat}/config", json=[1]).status_code == 422


def test_reset_one_setting_or_all(client, api_chat):
    client.put(f"/chats/{api_chat}/config", json={"retrieval_top_k": 9, "llm_temperature": 1.2})
    one = client.post(f"/chats/{api_chat}/config/reset", json={"keys": ["retrieval_top_k"]}).json()
    assert one["retrieval_top_k"] == 4 and one["llm_temperature"] == 1.2
    assert client.post(f"/chats/{api_chat}/config/reset", json={"keys": ["nope"]}).status_code == 422
    everything = client.post(f"/chats/{api_chat}/config/reset").json()
    assert everything == schema.defaults()


def test_reset_goes_to_the_saved_defaults(client, api_chat):
    client.put("/settings/defaults", json={"retrieval_top_k": 7})
    client.put(f"/chats/{api_chat}/config", json={"retrieval_top_k": 2})
    assert client.post(f"/chats/{api_chat}/config/reset", json={"keys": ["retrieval_top_k"]}).json()["retrieval_top_k"] == 7


def test_export_can_be_imported_into_another_chat(client, api_chat):
    client.put(f"/chats/{api_chat}/config", json={"retrieval_mode": "keyword", "llm_stop": ["END"]})
    exported = client.get(f"/chats/{api_chat}/config/export")
    assert "attachment" in exported.headers["content-disposition"]
    other = client.post("/chats", json={"name": "other"}).json()["id"]
    imported = client.put(f"/chats/{other}/config", json=exported.json()["settings"]).json()
    assert imported["retrieval_mode"] == "keyword" and imported["llm_stop"] == ["END"]


def test_changing_the_permission_mode_forgets_remembered_approvals(client, api_chat, monkeypatch):
    forgotten = []
    monkeypatch.setattr(main.approvals, "forget_chat", forgotten.append)
    client.put(f"/chats/{api_chat}/config", json={"retrieval_top_k": 5})
    assert forgotten == []
    client.put(f"/chats/{api_chat}/config", json={"permission_mode": "bypass"})
    assert forgotten == [api_chat]
