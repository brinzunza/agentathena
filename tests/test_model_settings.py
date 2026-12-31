"""How a chat's model settings reach the model: which parameters each provider gets, and where."""

import pytest
from langchain_core.messages import HumanMessage

import agent
import agent_tools
import chat_manager
import llm_config
import llm_prompts
import settings_schema
from fakes import ScriptedLLM, text


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")


def payload(llm):
    return llm._get_request_payload([HumanMessage("hi")])


# --- get_llm: each provider gets only what it accepts ---

def test_openai_gets_every_sampling_setting(keys):
    llm = llm_config.get_llm(temperature=0.7, provider="openai", model="gpt-x", top_p=0.8, seed=5, stop=["END"], max_tokens=300,
                             num_predict=4096, num_ctx=8192)
    body = payload(llm)
    assert body["model"] == "gpt-x" and body["temperature"] == 0.7 and body["top_p"] == 0.8 and body["seed"] == 5
    assert body["stop"] == ["END"]
    assert llm.max_tokens == 300


def test_openai_keeps_its_own_default_cap_unless_asked(keys):
    llm = llm_config.get_llm(provider="openai", num_predict=4096)
    assert llm.max_tokens is None and llm.top_p is None and llm.seed is None


def test_claude_is_sent_only_a_model_and_a_cap(keys):
    llm = llm_config.get_llm(temperature=1.2, provider="anthropic", model="claude-x", top_p=0.5, seed=3, stop=["END"], max_tokens=700)
    body = payload(llm)
    assert body["model"] == "claude-x" and body["max_tokens"] == 700
    for rejected in ("temperature", "top_p", "seed", "stop", "stop_sequences", "top_k"):
        assert rejected not in body


def test_ollama_gets_context_cap_and_sampling(monkeypatch):
    llm = llm_config.get_llm(temperature=0.3, provider="ollama", model="qwen:7b", top_p=0.9, seed=7, stop=["###"],
                             num_predict=1000, num_ctx=16384)
    assert (llm.model, llm.temperature, llm.top_p, llm.seed, llm.stop, llm.num_predict, llm.num_ctx) == \
        ("qwen:7b", 0.3, 0.9, 7, ["###"], 1000, 16384)
    # an explicit cap beats the app's default
    assert llm_config.get_llm(provider="ollama", num_predict=4096, max_tokens=200).num_predict == 200


def test_top_p_of_one_is_not_sent(keys):
    assert llm_config.get_llm(provider="openai", top_p=1.0).top_p is None
    assert llm_config.get_llm(provider="ollama", top_p=1.0).top_p is None


def test_the_environment_model_is_still_the_default(keys, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-from-env")
    assert llm_config.get_llm(provider="openai").model_name == "gpt-from-env"
    assert llm_config.get_llm(provider="openai", model="").model_name == "gpt-from-env"


# --- llm_options ---

def cfg(**changes):
    return {**settings_schema.defaults(), **changes}


def test_nothing_changed_means_the_plain_call(monkeypatch):
    seen = []
    monkeypatch.setattr(llm_prompts, "get_llm", lambda **kw: seen.append(kw) or "llm")
    llm_prompts._chat_llm()
    llm_prompts._chat_llm(config=cfg())
    llm_prompts._chat_llm(boost=1, provider="openai", config=cfg())
    assert seen[0] == seen[1] == {"temperature": 0, "streaming": True, "provider": None, "num_predict": 4096, "num_ctx": 8192}
    assert seen[2] == {"temperature": 0, "streaming": True, "provider": "openai", "num_predict": 8192, "num_ctx": 16384}
    assert llm_prompts.chain_args(cfg()) == {} and llm_prompts.chain_args(None) == {}
    assert llm_prompts.chain_args(cfg(llm_temperature=0.5)) == {"config": cfg(llm_temperature=0.5)}


def test_answer_options():
    options = llm_prompts.llm_options(cfg(
        llm_provider="openai", llm_model="gpt-x", llm_utility_model="mini", llm_temperature=0.8, llm_top_p=0.9,
        llm_max_output_tokens=1000, llm_num_ctx=32768, llm_seed=11, llm_stop=["END"]))
    assert options == {"provider": "openai", "model": "gpt-x", "temperature": 0.8, "top_p": 0.9, "max_tokens": 1000,
                       "num_predict": 1000, "num_ctx": 32768, "seed": 11, "stop": ["END"]}


def test_a_longer_retry_scales_what_the_chat_chose():
    options = llm_prompts.llm_options(cfg(llm_max_output_tokens=1000, llm_num_ctx=4096), boost=2)
    assert options["num_predict"] == options["max_tokens"] == 4000 and options["num_ctx"] == 16384


def test_utility_calls_are_deterministic_and_unstopped():
    config = cfg(llm_model="big", llm_utility_model="small", llm_temperature=1.5, llm_top_p=0.5, llm_seed=3,
                 llm_stop=["END"], llm_max_output_tokens=50, llm_num_ctx=4096)
    options = llm_prompts.llm_options(config, role="utility")
    assert options["model"] == "small" and options["temperature"] == 0
    for kept_out in ("top_p", "seed", "stop", "max_tokens"):
        assert kept_out not in options
    assert options["num_predict"] == 4096 and options["num_ctx"] == 4096       # a title isn't capped at 50 tokens


def test_utility_falls_back_to_the_answer_model():
    assert llm_prompts.llm_options(cfg(llm_model="big"), role="utility")["model"] == "big"
    assert "model" not in llm_prompts.llm_options(cfg(llm_temperature=0.4), role="utility")


def test_a_fallback_provider_does_not_get_the_chats_model_name():
    config = cfg(llm_provider="openai", llm_model="gpt-x")
    assert llm_prompts.llm_options(config)["model"] == "gpt-x"
    takeover = llm_prompts.llm_options(config, provider="anthropic")
    assert takeover["provider"] == "anthropic" and "model" not in takeover
    assert llm_prompts.llm_options(cfg(llm_model="x"), provider="anthropic").get("model") is None


def test_default_chat_builds_the_same_model_as_before(keys, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    plain = llm_prompts._chat_llm()
    same = llm_prompts._chat_llm(config=cfg())
    assert (plain.model_name, plain.temperature, plain.max_tokens) == (same.model_name, same.temperature, same.max_tokens)


def test_a_chat_can_pick_its_own_provider(keys, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    llm = llm_prompts._chat_llm(config=cfg(llm_provider="anthropic", llm_model="claude-pick"))
    assert type(llm).__name__ == "ChatAnthropic" and llm.model == "claude-pick"


# --- extra instructions ---

def test_extra_instructions_go_with_the_rules_not_with_the_changing_part():
    plain = llm_prompts.build_agent_system_prompt("TOOLS", "2026-01-01", "KNOW")
    custom = llm_prompts.build_agent_system_prompt("TOOLS", "2026-01-01", "KNOW", instructions="Answer in Spanish.")
    assert llm_prompts.build_agent_system_prompt("TOOLS", "2026-01-01", "KNOW", instructions="") == plain
    assert "Answer in Spanish." in custom
    assert custom.index("Answer in Spanish.") < custom.index("Today's date is 2026-01-01")
    # what comes first is identical, so a model that reuses the start of the prompt still can
    assert custom.startswith(plain[:plain.index("Right now:")])


def test_instructions_cannot_smuggle_in_placeholders():
    prompt = llm_prompts.build_agent_system_prompt("TOOLS", "2026-01-01", "KNOW", instructions="{today} {tools} {knowledge}")
    assert "{today} {tools} {knowledge}" in prompt


# --- the agent uses them ---

def test_the_agent_builds_its_model_from_the_chats_settings(chat_id, monkeypatch):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: False)
    built = []
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: built.append(kw) or ScriptedLLM(text("hi")))
    config = {**chat_manager.get_config(chat_id), "llm_temperature": 0.6, "llm_model": "m1",
              "llm_system_prompt": "Be brief."}
    events = list(agent.run_agent(chat_id, "what is 2+2?", [], config))
    assert built and built[0]["config"]["llm_temperature"] == 0.6
    assert any(e["type"] == "chunk" for e in events)


def test_untouched_settings_call_the_model_builder_as_before(chat_id, monkeypatch):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: False)
    built = []
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: built.append(kw) or ScriptedLLM(text("hi")))
    list(agent.run_agent(chat_id, "what is 2+2?", [], chat_manager.get_config(chat_id)))
    assert built == [{}]


def test_the_system_prompt_carries_the_chats_instructions(chat_id, monkeypatch):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: False)
    llm = ScriptedLLM(text("hi"))
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: llm)
    config = {**chat_manager.get_config(chat_id), "llm_system_prompt": "Always answer in haiku."}
    list(agent.run_agent(chat_id, "what is 2+2?", [], config))
    first_call = llm.calls[0] if hasattr(llm, "calls") else None
    assert first_call is not None
    assert "Always answer in haiku." in first_call[0].content


def test_a_fallback_equal_to_the_chats_own_provider_is_not_used(chat_id, monkeypatch, keys):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: False)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_FALLBACK", "anthropic")

    class Failing(ScriptedLLM):
        def stream(self, messages, **kw):
            raise RuntimeError("insufficient_quota")

    built = []
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: built.append(kw) or Failing())
    config = {**chat_manager.get_config(chat_id), "llm_provider": "anthropic"}
    with pytest.raises(RuntimeError, match="insufficient_quota"):
        list(agent.run_agent(chat_id, "what is 2+2?", [], config))
    assert len(built) == 1          # it didn't "fall back" to the provider that just failed
