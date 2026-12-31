"""The agent runtime: evaluation sets and grading, pricing, one headless run, experiments, tuning and the monitor."""

import json
import threading

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

import agent
import agent_tools
import chat_manager
import eval_sets
import main
import model_prices
import agent_runtime
from fakes import ScriptedLLM, call, text


@pytest.fixture(autouse=True)
def no_documents(monkeypatch):
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: False)


# ------------------------------------------------------------------ evaluation sets

def test_a_case_needs_a_question_and_keeps_only_usable_checks():
    case = eval_sets.clean_case({"question": "  when? ", "checks": {"contains": ["Morning", "morning", ""], "regex": "a+", "max_steps": 3,
                                                               "bogus": 1}, "rubric": "mentions the carrier"})
    assert case["question"] == "when?" and case["checks"] == {"contains": ["Morning"], "regex": "a+", "max_steps": 3}
    assert case["rubric"] == "mentions the carrier" and len(case["id"]) == 8
    for bad in ({}, {"question": "  "}, {"question": "x" * 3000}, {"question": "q", "checks": {"regex": "("}}, "text"):
        with pytest.raises(ValueError):
            eval_sets.clean_case(bad)


def test_a_set_is_saved_per_chat_and_ids_stay_unique(chat_id):
    saved = eval_sets.save(chat_id, [{"id": "a", "question": "one"}, {"id": "a", "question": "two"}, {"question": "three"}])
    assert len({c["id"] for c in saved}) == 3 and saved[0]["id"] == "a"
    assert [c["question"] for c in eval_sets.load(chat_id)] == ["one", "two", "three"]
    other = chat_manager.create_chat("other")["id"]
    assert eval_sets.load(other) == []
    with pytest.raises(ValueError, match="case 2"):
        eval_sets.save(chat_id, [{"question": "fine"}, {"question": ""}])
    assert len(eval_sets.load(chat_id)) == 3                       # a rejected save changed nothing


def test_a_damaged_file_means_no_cases_not_a_crash(chat_id):
    with open(eval_sets._path(chat_id), "w") as f:
        f.write("{not json")
    assert eval_sets.load(chat_id) == []


def run_of(answer="", sources=(), tools=(), steps=0, error=None):
    return {"answer": answer, "sources": list(sources), "tools": list(tools), "steps": steps, "error": error}


def test_rules_decide_the_same_way_every_time():
    case = eval_sets.clean_case({"question": "q", "checks": {
        "contains": ["each morning"], "not_contains": ["tomorrow"], "contains_any": ["email", "sms"], "regex": r"\d+ days",
        "cites": ["guide"], "tools_used": ["search_documents"], "tools_avoided": ["web_search"], "max_steps": 2}})
    good = run_of("Parcels leave Each Morning, tracked by email. Takes 3 days.", ["guide"], ["search_documents"], 1)
    verdict = eval_sets.grade(case, good)
    assert verdict["passed"] and verdict["score"] == 1.0 and verdict["judged"] is None
    bad = eval_sets.grade(case, run_of("They leave tomorrow.", [], ["web_search", "search_documents", "x"], 3))
    failed = {c["name"] for c in bad["checks"] if not c["ok"]}
    assert not bad["passed"] and 0 < bad["score"] < 1
    assert {"contains “each morning”", "doesn't contain “tomorrow”", "cites guide", "doesn't call web_search", "at most 2 steps"} <= failed


def test_an_errored_or_empty_run_fails_whatever_the_rules():
    assert not eval_sets.grade({"question": "q", "checks": {}}, run_of("", error="no credits"))["passed"]
    assert not eval_sets.grade({"question": "q", "checks": {}}, run_of("   "))["passed"]
    assert eval_sets.grade({"question": "q", "checks": {}}, run_of("an answer"))["passed"]          # no rules: only has to be answered


def test_a_rubric_is_graded_by_a_judge_and_kept_apart_when_there_is_none():
    case = eval_sets.clean_case({"question": "q", "checks": {"contains": ["x"]}, "rubric": "explains why"})
    run = run_of("x because y")
    assert eval_sets.grade(case, run)["judged"] == "skipped: no judge" and eval_sets.grade(case, run)["passed"]
    low = eval_sets.grade(case, run, judge=lambda q, a, r: (0.4, "thin"))
    assert not low["passed"] and low["judged"] == "judged" and low["checks"][-1]["detail"] == "0.40: thin"
    assert eval_sets.grade(case, run, judge=lambda q, a, r: (0.9, "good"))["passed"]
    broken = eval_sets.grade(case, run, judge=lambda q, a, r: 1 / 0)
    assert broken["judged"] == "judge failed" and not broken["passed"]


def test_judge_replies_are_read_leniently():
    assert eval_sets.parse_judgement('Sure: {"score": 0.8, "reason": "ok"}') == (0.8, "ok")
    assert eval_sets.parse_judgement('{"score": 7}')[0] == 1.0 and eval_sets.parse_judgement('{"score": -1}')[0] == 0.0
    for text_ in ("no json", '{"score": "high"}', '{"reason": "x"}'):
        with pytest.raises(ValueError):
            eval_sets.parse_judgement(text_)

    class Reply:
        content = '{"score": 0.5, "reason": "half"}'

    class LLM:
        def invoke(self, messages):
            self.seen = messages[0].content
            return Reply()
    llm = LLM()
    assert eval_sets.judge_with(llm)("why?", "because", "must explain") == (0.5, "half")
    assert "must explain" in llm.seen and "because" in llm.seen


# ------------------------------------------------------------------ pricing

def test_prices_come_from_the_table_the_user_or_nowhere():
    assert model_prices.price_of("anthropic", "claude-haiku-5-5") == (0.10, 0.50)
    assert model_prices.price_of("anthropic", "claude-haiku-5-5-20261101") == (0.10, 0.50)        # a dated name is the same model
    assert model_prices.price_of("ollama", "anything:8b") == (0.0, 0.0)
    assert model_prices.price_of("anthropic", "claude-mystery-9") is None and model_prices.price_of("openai", "") is None
    assert model_prices.cost_of(1_000_000, 1_000_000, (0.10, 0.50)) == pytest.approx(0.60)
    assert model_prices.cost_of(10, 10, None) is None
    model_prices.save_overrides({"claude-mystery-9": {"input": 1, "output": 2}, "gpt-4o": {"input": 3, "output": 4}})
    assert model_prices.price_of("anthropic", "claude-mystery-9") == (1.0, 2.0) and model_prices.price_of("openai", "gpt-4o") == (3.0, 4.0)
    assert model_prices.table()["yours"]["gpt-4o"] == {"input": 3.0, "output": 4.0}
    for bad in ({"m": {"input": 1}}, {"m": {"input": -1, "output": 1}}, {"m": {"input": "x", "output": 1}}):
        with pytest.raises(ValueError):
            model_prices.save_overrides(bad)


# ------------------------------------------------------------------ one run

def llm_reply(content, tokens_in=1000, tokens_out=200):
    return [AIMessageChunk(content=content, usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out,
                                                            "total_tokens": tokens_in + tokens_out})]


def test_a_run_is_graded_priced_and_leaves_the_chat_alone(chat_id, monkeypatch):
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: ScriptedLLM(llm_reply("Four.")))
    config = agent_runtime.effective_config(chat_manager.get_config(chat_id), {}, {"llm_provider": "anthropic", "llm_model": "claude-haiku-5-5"})
    case = eval_sets.clean_case({"question": "what is 2+2? answer in a word", "checks": {"contains": ["four"]}})
    run = agent_runtime.run_case(chat_id, case, config)
    assert run["answer"] == "Four." and run["grade"]["passed"] and run["error"] is None
    assert (run["tokens_in"], run["tokens_out"], run["model_calls"]) == (1000, 200, 1)
    assert run["cost"] == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)
    assert run["model"] == {"provider": "anthropic", "model": "claude-haiku-5-5"} and run["latency_s"] >= 0
    assert chat_manager.get_context(chat_id) == []              # nothing was remembered
    assert chat_manager.get_messages(chat_id) == []


def test_a_run_counts_tool_calls_and_their_failures(chat_id, monkeypatch):
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: ScriptedLLM(
        call("calculator", {"expression": "2+2"}, "c1"), call("not_a_tool", {}, "c2"), text("4")))
    case = eval_sets.clean_case({"question": "calculate 2+2", "checks": {"tools_used": ["calculator"]}})
    run = agent_runtime.run_case(chat_id, case, agent_runtime.effective_config(chat_manager.get_config(chat_id), {}, {}))
    assert run["tools"] == ["calculator", "not_a_tool"] and run["tool_calls"] == 2 and run["tool_errors"] == 1
    assert run["grade"]["passed"] and run["steps"] == 2
    assert {r["tool"] for r in run["tool_rows"]} == {"calculator", "not_a_tool"}


def test_a_provider_failure_is_a_failed_run_not_an_exception(chat_id, monkeypatch):
    monkeypatch.setattr(agent, "_chat_llm", lambda **kw: ScriptedLLM(stream_error=RuntimeError("boom")))
    monkeypatch.setattr(agent, "_wait", lambda s: None)
    case = eval_sets.clean_case({"question": "hello there"})
    config = agent_runtime.effective_config(chat_manager.get_config(chat_id), {}, {"llm_provider": "anthropic", "llm_model": "claude-haiku-5-5"})
    run = agent_runtime.run_case(chat_id, case, config)
    assert run["error"] and not run["grade"]["passed"] and run["grade"]["score"] == 0.0
    assert run["cost"] is None                                  # no tokens were reported, so there is nothing to price


def test_evaluation_never_runs_code_and_applies_the_variant_over_the_chat():
    config = agent_runtime.effective_config({"permission_mode": "bypass", "retrieval_top_k": 4}, {"web_search_enabled": False},
                                      {"retrieval_top_k": 9, "permission_mode": "bypass"})
    assert config["permission_mode"] == "safe" and config["retrieval_top_k"] == 9 and config["web_search_enabled"] is False


# ------------------------------------------------------------------ the numbers

def fake_run(case_id, repeat=0, score=1.0, cost=0.001, latency=2.0, passed=None, tools=()):
    return {"case_id": case_id, "repeat": repeat, "answer": "a", "error": None, "latency_s": latency, "cost": cost,
            "tokens_in": 100, "tokens_out": 20, "tool_calls": len(tools), "tool_errors": sum(1 for t in tools if t[1] != "ok"),
            "tool_rows": [{"tool": t[0], "status": t[1], "ms": t[2]} for t in tools],
            "grade": {"passed": score >= 1.0 if passed is None else passed, "score": score, "checks": [], "judged": None}}


def test_metrics_report_quality_cost_speed_and_tools():
    runs = [fake_run("a", 0, 1.0, 0.002, 2.0, tools=[("search_documents", "ok", 50)]),
            fake_run("b", 0, 0.0, 0.004, 4.0, tools=[("search_documents", "error", 70), ("calculator", "ok", 1)])]
    m = agent_runtime.metrics_of(runs, lam=10, mu=0.01)
    assert m["runs"] == 2 and m["passed"] == 1 and m["success_rate"] == 0.5 and m["score"] == 0.5
    assert m["cost_mean"] == pytest.approx(0.003) and m["cost_total"] == pytest.approx(0.006) and m["cost_per_success"] == pytest.approx(0.006)
    assert m["latency_mean"] == 3.0 and m["tool_calls"] == 1.5 and m["tool_error_rate"] == pytest.approx(1 / 3)
    assert m["tools"]["search_documents"] == {"calls": 2, "errors": 1, "ms_mean": 60}
    assert m["objective"] == pytest.approx(0.5 - 10 * 0.003 - 0.01 * 3.0)
    assert agent_runtime.metrics_of([], 1, 1) == {"runs": 0}


def test_an_unpriced_run_leaves_cost_unknown_instead_of_zero():
    m = agent_runtime.metrics_of([fake_run("a"), fake_run("b", cost=None)], 10, 0)
    assert m["priced"] is False and m["cost_mean"] is None and m["cost_per_success"] is None
    assert m["objective"] == pytest.approx(1.0)               # unknown cost isn't charged


def test_a_difference_counts_only_when_it_is_more_than_noise():
    lam = mu = 0
    base = [fake_run(f"c{i}", 0, 1.0 if i % 2 else 0.0) for i in range(8)]
    same = [fake_run(f"c{i}", 0, 1.0 if i % 2 else 0.0) for i in range(8)]
    assert agent_runtime.compare(same, base, lam, mu)["verdict"] == "same"
    better = [fake_run(f"c{i}", 0, 1.0) for i in range(8)]
    result = agent_runtime.compare(better, base, lam, mu)
    assert result["verdict"] == "better" and result["delta"] == pytest.approx(0.5) and result["pairs"] == 8
    worse = [fake_run(f"c{i}", 0, 0.0) for i in range(8)]
    assert agent_runtime.compare(worse, base, lam, mu)["verdict"] == "worse"
    noisy = [fake_run(f"c{i}", 0, 1.0 if i == 1 else 0.0 if i % 2 else 1.0) for i in range(8)]       # one flip each way
    assert agent_runtime.compare(noisy, base, lam, mu)["verdict"] == "within noise"
    assert agent_runtime.compare(better[:2], base[:2], lam, mu)["verdict"] == "not enough runs"
    assert agent_runtime.compare(better, [], lam, mu)["pairs"] == 0


def test_cost_and_time_weigh_against_a_better_score():
    cheap = [fake_run(f"c{i}", 0, 0.8, cost=0.001, latency=1.0) for i in range(4)]
    dear = [fake_run(f"c{i}", 0, 1.0, cost=0.05, latency=20.0) for i in range(4)]
    assert agent_runtime.metrics_of(cheap, 10, 0.01)["objective"] > agent_runtime.metrics_of(dear, 10, 0.01)["objective"]
    assert agent_runtime.metrics_of(cheap, 0, 0)["objective"] < agent_runtime.metrics_of(dear, 0, 0)["objective"]      # free, the better score wins


# ------------------------------------------------------------------ experiments

def make_cases(chat_id, n=4):
    return eval_sets.save(chat_id, [{"question": f"question {i}", "checks": {"contains": ["x"]}} for i in range(n)])


def runner_by(table, calls=None):
    """A stand-in for run_case: the settings decide the result, so each test states the world it is in."""
    def run(chat_id, case, config, judge):
        if calls is not None:
            calls.append((case["id"], dict(config)))
        score, cost, latency = table(config, case)
        return fake_run(case["id"], 0, score, cost, latency)
    return run


def finish(chat_id, spec, runner, **kw):
    started = agent_runtime.start(chat_id, spec, runner=runner, **kw)
    agent_runtime.wait(started["id"], 20)
    return agent_runtime.load(chat_id, started["id"])


def test_a_comparison_runs_every_variant_on_every_question_repeat_and_names_the_winner(chat_id):
    make_cases(chat_id, 4)
    calls = []
    world = lambda config, case: (1.0 if config["retrieval_mode"] == "hybrid" else 0.5, 0.001, 2.0)
    experiment = finish(chat_id, {"name": "modes", "repeats": 2, "dimensions": [{"key": "retrieval_mode", "values": ["similarity", "hybrid", "mmr"]}]},
                        runner_by(world, calls))
    assert experiment["status"] == "done" and experiment["progress"]["done"] == 4 * 3 * 2 == len(calls)
    names = [v["name"] for v in experiment["variants"]]
    assert names == ["current", "retrieval_mode=hybrid", "retrieval_mode=mmr"]            # the baseline's own value isn't repeated
    summary = experiment["summary"]
    assert summary["best"] == "retrieval_mode=hybrid" and summary["recommended"] == "retrieval_mode=hybrid"
    hybrid = summary["variants"][1]
    assert hybrid["vs_baseline"]["verdict"] == "better" and hybrid["efficient"] and not summary["variants"][0]["efficient"]
    assert all(c[1]["permission_mode"] == "safe" and c[1]["web_search_enabled"] is False for c in calls)
    assert experiment["spent"]["runs"] == 24 and experiment["spent"]["cost"] == pytest.approx(0.024)


def test_a_variant_that_is_only_noise_is_not_recommended(chat_id):
    make_cases(chat_id, 6)
    cases = {c["question"]: i for i, c in enumerate(eval_sets.load(chat_id))}
    baseline, variant = [1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1]          # the same mean, different questions right

    def run(chat, case, config, judge):
        scores = variant if config["retrieval_top_k"] == 7 else baseline
        return fake_run(case["id"], 0, float(scores[cases[case["question"]]]), 0.0, 1.0)
    experiment = finish(chat_id, {"variants": [{"name": "k=7", "overrides": {"retrieval_top_k": 7}}], "objective": {"lambda": 0, "mu": 0}}, run)
    row = experiment["summary"]["variants"][1]
    assert row["score"] == experiment["summary"]["variants"][0]["score"] == 0.5
    assert row["vs_baseline"]["verdict"] == "within noise" and experiment["summary"]["recommended"] == "current"


def test_the_dollar_budget_stops_it_with_a_reason_and_keeps_what_it_has(chat_id):
    make_cases(chat_id, 5)
    model_prices.save_overrides({})
    experiment = finish(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 8}}], "budget": {"max_cost": 0.0035}},
                        runner_by(lambda config, case: (1.0, 0.001, 1.0)))
    assert experiment["status"] == "stopped" and "$0.00" in experiment["stop_reason"]
    assert experiment["spent"]["runs"] == 4                                              # 0.004 passed the 0.0035 cap
    runs = [len(v["runs"]) for v in experiment["variants"]]
    assert abs(runs[0] - runs[1]) <= 1                                                   # interleaved: the comparison stays fair


def test_the_run_budget_stops_it(chat_id):
    make_cases(chat_id, 5)
    experiment = finish(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 8}}], "budget": {"max_runs": 3}},
                        runner_by(lambda config, case: (1.0, 0, 1.0)))
    assert experiment["status"] == "stopped" and experiment["spent"]["runs"] == 3 and "run budget" in experiment["stop_reason"]


def test_an_experiment_can_be_stopped_between_runs(chat_id):
    make_cases(chat_id, 5)
    gate, release = threading.Event(), threading.Event()

    def slow(chat, case, config, judge):
        gate.set()
        release.wait(5)
        return fake_run(case["id"])
    started = agent_runtime.start(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 8}}]}, runner=slow)
    assert gate.wait(5) and agent_runtime.stop(started["id"]) is True
    with pytest.raises(ValueError, match="another experiment is running"):
        agent_runtime.start(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 9}}]}, runner=slow)
    with pytest.raises(ValueError, match="still running"):
        agent_runtime.delete(chat_id, started["id"])
    release.set()
    agent_runtime.wait(started["id"], 10)
    done = agent_runtime.load(chat_id, started["id"])
    assert done["status"] == "cancelled" and done["spent"]["runs"] == 1
    assert agent_runtime.stop(started["id"]) is False
    agent_runtime.delete(chat_id, started["id"])
    assert agent_runtime.listing(chat_id) == []


def test_a_crashing_runner_ends_the_experiment_with_an_error_not_a_hang(chat_id):
    make_cases(chat_id, 2)
    experiment = finish(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 8}}]}, lambda *a: 1 / 0)
    assert experiment["status"] == "error" and "ZeroDivisionError" in experiment["stop_reason"]


def test_an_experiment_found_running_after_a_restart_is_marked_interrupted(chat_id):
    make_cases(chat_id, 2)
    experiment = finish(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 8}}]}, runner_by(lambda c, k: (1.0, 0, 1.0)))
    path = agent_runtime._path(chat_id, experiment["id"])
    stored = json.load(open(path))
    stored["status"] = "running"
    agent_runtime._threads.pop(experiment["id"], None)
    json.dump(stored, open(path, "w"))
    assert agent_runtime.load(chat_id, experiment["id"])["status"] == "interrupted"


def test_bad_experiments_are_refused_with_the_reason(chat_id):
    with pytest.raises(ValueError, match="no questions"):
        agent_runtime.start(chat_id, {"variants": [{"overrides": {"retrieval_top_k": 8}}]})
    make_cases(chat_id, 2)
    cases = [c["id"] for c in eval_sets.load(chat_id)]
    config = chat_manager.get_config(chat_id)
    bad = [({}, "needs a variant"),
           ({"variants": [{"overrides": {"nope": 1}}]}, "isn't a setting"),
           ({"variants": [{"overrides": {"chunk_size": 500}}]}, "rebuilding the index"),
           ({"variants": [{"overrides": {"permission_mode": "bypass"}}]}, "fixed during evaluation"),
           ({"variants": [{"overrides": {"retrieval_top_k": 999}}]}, "retrieval_top_k"),
           ({"variants": [{"overrides": {}}]}, "changes nothing"),
           ({"variants": [{"overrides": {"retrieval_top_k": 5}}], "repeats": 0}, "repeats"),
           ({"variants": [{"overrides": {"retrieval_top_k": 5}}], "objective": {"lambda": -1}}, "weight"),
           ({"variants": [{"overrides": {"retrieval_top_k": 5}}], "budget": {"max_cost": -1}}, "budget"),
           ({"variants": [{"overrides": {"retrieval_top_k": 5}}], "cases": ["zzz"]}, "no case zzz"),
           ({"mode": "tune"}, "at least one dimension"),
           ({"mode": "sideways", "variants": [{"overrides": {"retrieval_top_k": 5}}]}, "mode"),
           ({"dimensions": [{"key": "retrieval_mode", "values": []}]}, "needs values"),
           ({"dimensions": [{"key": "retrieval_mode", "values": ["psychic"]}]}, "retrieval_mode")]
    for raw, needle in bad:
        with pytest.raises(ValueError, match=needle):
            agent_runtime.clean_spec(raw, config, cases)


def test_a_plan_says_what_will_run_and_what_it_may_cost(chat_id):
    make_cases(chat_id, 3)
    cases = [c["id"] for c in eval_sets.load(chat_id)]
    config = chat_manager.get_config(chat_id) | {"llm_provider": "anthropic", "llm_model": "claude-haiku-5-5"}
    spec = agent_runtime.clean_spec({"repeats": 2, "variants": [{"name": "big", "overrides": {"llm_model": "claude-mystery-9"}},
                                                         {"name": "local", "overrides": {"llm_provider": "ollama", "llm_model": "llama3.2:latest"}}],
                               "budget": {"max_runs": 5}}, config, cases)
    plan = agent_runtime.plan(chat_id, spec, config)
    assert plan["runs"] == 3 * 3 * 2 == 18 and plan["cases"] == 3 and plan["sends_to_cloud"] is True
    by_model = {m["model"]: m for m in plan["models"]}
    assert by_model["claude-haiku-5-5"]["priced"] and not by_model["claude-mystery-9"]["priced"] and by_model["llama3.2:latest"]["local"]
    assert any("no price for claude-mystery-9" in w for w in plan["warnings"]) and any("run budget" in w for w in plan["warnings"])


def test_a_local_only_plan_sends_nothing_to_the_cloud(chat_id):
    make_cases(chat_id, 2)
    cases = [c["id"] for c in eval_sets.load(chat_id)]
    config = chat_manager.get_config(chat_id) | {"llm_provider": "ollama", "llm_model": "llama3.2:latest"}
    spec = agent_runtime.clean_spec({"variants": [{"overrides": {"retrieval_top_k": 8}}]}, config, cases)
    plan = agent_runtime.plan(chat_id, spec, config)
    assert plan["sends_to_cloud"] is False and plan["warnings"] == []


# ------------------------------------------------------------------ tuning

def test_tuning_adopts_a_measured_win_dimension_by_dimension_and_ignores_the_rest(chat_id):
    make_cases(chat_id, 6)
    # hybrid helps a lot; top_k does nothing; bigger steps cost more but don't help
    def world(config, case):
        score = 1.0 if config["retrieval_mode"] == "hybrid" else 0.4
        return score, 0.001, 1.0 + 0.1 * config["max_agent_steps"]
    experiment = finish(chat_id, {"mode": "tune", "repeats": 2, "dimensions": [
        {"key": "retrieval_mode", "values": ["similarity", "hybrid", "keyword"]},
        {"key": "retrieval_top_k", "values": [4, 8]},
        {"key": "max_agent_steps", "values": [8, 12]}]}, runner_by(world))
    assert experiment["status"] == "done"
    assert experiment["incumbent"] == "retrieval_mode=hybrid"
    assert [a["variant"] for a in experiment["adopted"]] == ["retrieval_mode=hybrid"]
    assert experiment["summary"]["recommended"] == "retrieval_mode=hybrid"
    names = [v["name"] for v in experiment["variants"]]
    assert names[:3] == ["current", "retrieval_mode=hybrid", "retrieval_mode=keyword"]       # similarity is the baseline's own value
    assert "retrieval_mode=hybrid + retrieval_top_k=8" in names and "retrieval_mode=hybrid + max_agent_steps=12" in names
    # the incumbent is reused, not re-run, in later stages
    assert len([v for v in experiment["variants"] if v["name"] == "retrieval_mode=hybrid"]) == 1
    assert experiment["spent"]["runs"] == len(names) * 6 * 2


def test_tuning_keeps_the_baseline_when_nothing_is_a_clear_win(chat_id):
    make_cases(chat_id, 6)
    experiment = finish(chat_id, {"mode": "tune", "dimensions": [{"key": "retrieval_mode", "values": ["hybrid", "mmr"]}]},
                        runner_by(lambda config, case: (0.7, 0.001, 1.0)))
    assert experiment["incumbent"] == "current" and experiment["adopted"] == [] and experiment["summary"]["recommended"] == "current"


def test_tuning_counts_what_a_win_costs(chat_id):
    make_cases(chat_id, 6)
    # a better score, but each question costs ten cents more: not worth it at 10 points per dollar... it is: +0.3 vs -1.0
    experiment = finish(chat_id, {"mode": "tune", "objective": {"lambda": 10, "mu": 0}, "dimensions": [{"key": "retrieval_mode", "values": ["hybrid"]}]},
                        runner_by(lambda config, case: (1.0, 0.11, 1.0) if config["retrieval_mode"] == "hybrid" else (0.7, 0.01, 1.0)))
    assert experiment["incumbent"] == "current"


# ------------------------------------------------------------------ applying a result

def test_applying_a_variant_changes_the_chats_settings_but_not_the_experiments_fixed_ones(chat_id):
    make_cases(chat_id, 3)
    experiment = finish(chat_id, {"variants": [{"name": "hy", "overrides": {"retrieval_mode": "hybrid", "retrieval_top_k": 6}}]},
                        runner_by(lambda config, case: (1.0 if config["retrieval_mode"] == "hybrid" else 0.0, 0, 1.0)))
    assert experiment["summary"]["recommended"] == "hy"
    result = agent_runtime.apply(chat_id, experiment["id"])
    assert result["variant"] == "hy" and result["changed"] == {"retrieval_mode": "hybrid", "retrieval_top_k": 6}
    config = chat_manager.get_config(chat_id)
    assert config["retrieval_mode"] == "hybrid" and config["retrieval_top_k"] == 6
    assert config["web_search_enabled"] is True and config["permission_mode"] == chat_manager.get_default_settings()["permission_mode"]
    assert agent_runtime.apply(chat_id, experiment["id"], "current")["changed"] == {}
    with pytest.raises(ValueError, match="no variant"):
        agent_runtime.apply(chat_id, experiment["id"], "nope")
    with pytest.raises(ValueError, match="no experiment"):
        agent_runtime.apply(chat_id, "missing")


def test_the_listing_shows_experiments_newest_first_without_their_runs(chat_id):
    make_cases(chat_id, 2)
    first = finish(chat_id, {"name": "first", "variants": [{"overrides": {"retrieval_top_k": 8}}]}, runner_by(lambda c, k: (1.0, 0, 1.0)))
    second = finish(chat_id, {"name": "second", "variants": [{"overrides": {"retrieval_top_k": 9}}]}, runner_by(lambda c, k: (1.0, 0, 1.0)))
    entries = agent_runtime.listing(chat_id)
    assert {e["name"] for e in entries} == {"first", "second"} and all("variants" not in e for e in entries)
    assert entries[0]["created"] >= entries[1]["created"] and entries[0]["status"] == "done"
    assert second["id"] in {e["id"] for e in entries} and first["id"] in {e["id"] for e in entries}


# ------------------------------------------------------------------ presets and the monitor

def test_presets_list_the_settings_worth_trying(chat_id):
    config = chat_manager.get_config(chat_id)
    keys = [d["key"] for d in agent_runtime.preset_dimensions("retrieval", config)]
    assert keys == ["retrieval_mode", "retrieval_top_k", "retrieval_expand"]
    assert agent_runtime.preset_dimensions("models", config | {"llm_provider": "anthropic"})[0]["values"][0] == "claude-haiku-5-5"
    assert agent_runtime.preset_dimensions("models", config | {"llm_provider": "openai"})[0]["values"] == ["gpt-4o-mini", "gpt-4o"]
    assert agent_runtime.preset_dimensions("nothing", config) == []
    for dim in agent_runtime.preset_dimensions("retrieval", config) + agent_runtime.preset_dimensions("retrieval_extras", config) + agent_runtime.preset_dimensions("agent", config):
        for value in dim["values"]:
            agent_runtime._check_overrides({dim["key"]: value}, "preset")        # every suggestion is a legal value


def trace_of(model, ms, tokens=(100, 20), tools=(), events=()):
    return {"version": 1, "total_ms": ms, "steps": len(tools), "model": {"provider": "anthropic", "model": model, "params": {}},
            "tokens": {"input": tokens[0], "output": tokens[1]}, "model_calls": [{"ms": 1}] * 2,
            "tools": [{"step": i, "tool": t[0], "status": t[1], "ms": t[2], "chars": 10} for i, t in enumerate(tools, 1)],
            "retrievals": [{"query": "q", "total_ms": 30, "candidates": [{}, {}]}], "events": list(events)}


def test_the_monitor_reads_ordinary_use_from_saved_traces(chat_id):
    chat_manager.save_messages(chat_id, [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "a", "trace": trace_of("claude-haiku-5-5", 1000, (1000, 100), [("search_documents", "ok", 40)])},
        {"role": "assistant", "content": "b", "trace": trace_of("claude-haiku-5-5", 3000, (3000, 300), [("search_documents", "error", 60), ("calculator", "ok", 2)], ["retried"])},
        {"role": "assistant", "content": "old reply without a trace"}])
    stats = agent_runtime.live_stats(chat_id)
    assert stats["replies"] == 2 and stats["replies_with_events"] == 1
    [model] = stats["models"]
    assert model["replies"] == 2 and model["ms_mean"] == 2000 and model["tokens_in"] == 4000 and model["tokens_out"] == 400
    assert model["cost"] == pytest.approx((4000 * 0.10 + 400 * 0.50) / 1e6) and model["cost_per_reply"] == pytest.approx(model["cost"] / 2)
    tools = {t["tool"]: t for t in stats["tools"]}
    assert tools["search_documents"]["calls"] == 2 and tools["search_documents"]["error_rate"] == 0.5 and tools["search_documents"]["ms_mean"] == 50
    assert stats["searches"]["count"] == 2 and stats["searches"]["ms_mean"] == 30
    assert agent_runtime.live_stats(chat_manager.create_chat("empty")["id"])["replies"] == 0


# ------------------------------------------------------------------ the endpoints


client = TestClient(main.app)


def test_evaluation_sets_round_trip_over_the_api(chat_id):
    assert client.get(f"/chats/{chat_id}/evals").json() == {"cases": []}
    saved = client.put(f"/chats/{chat_id}/evals", json={"cases": [{"question": "when?", "checks": {"contains": ["morning"]}}]})
    assert saved.status_code == 200 and saved.json()["cases"][0]["checks"] == {"contains": ["morning"]}
    assert client.get(f"/chats/{chat_id}/evals").json() == saved.json()
    bad = client.put(f"/chats/{chat_id}/evals", json={"cases": [{"question": ""}]})
    assert bad.status_code == 422 and "case 1" in bad.json()["detail"]
    assert client.get("/chats/nope/evals").status_code == 404


def test_a_set_can_start_from_the_questions_a_chat_was_asked(chat_id):
    chat_manager.save_messages(chat_id, [
        {"role": "user", "content": "first question"}, {"role": "assistant", "content": "a"},
        {"role": "user", "content": "/compact"}, {"role": "user", "content": "second question"},
        {"role": "user", "content": "First Question"}])
    result = client.post(f"/chats/{chat_id}/evals/from-history", json={}).json()
    assert result["added"] == 2 and [c["question"] for c in result["cases"]] == ["first question", "second question"]
    assert client.post(f"/chats/{chat_id}/evals/from-history", json={}).json()["added"] == 0          # nothing new the second time


def test_planning_then_confirming_starts_an_experiment_and_applying_changes_the_chat(chat_id, monkeypatch):
    eval_sets.save(chat_id, [{"question": f"q{i}"} for i in range(3)])
    spec = {"name": "try hybrid", "variants": [{"name": "hy", "overrides": {"retrieval_mode": "hybrid"}}]}
    planned = client.post(f"/chats/{chat_id}/experiments/plan", json=spec)
    assert planned.status_code == 200 and planned.json()["runs"] == 6
    assert client.post(f"/chats/{chat_id}/experiments", json={"spec": spec}).status_code == 400           # not confirmed
    monkeypatch.setattr(agent_runtime, "run_case", runner_by(lambda config, case: (1.0 if config["retrieval_mode"] == "hybrid" else 0.2, 0, 1.0)))
    started = client.post(f"/chats/{chat_id}/experiments", json={"spec": spec, "confirm": True})
    assert started.status_code == 200
    experiment_id = started.json()["id"]
    agent_runtime.wait(experiment_id, 20)
    full = client.get(f"/chats/{chat_id}/experiments/{experiment_id}").json()
    assert full["status"] == "done" and full["summary"]["recommended"] == "hy"
    assert client.get(f"/chats/{chat_id}/experiments").json()["experiments"][0]["id"] == experiment_id
    applied = client.post(f"/chats/{chat_id}/experiments/{experiment_id}/apply", json={})
    assert applied.json()["changed"] == {"retrieval_mode": "hybrid"} and chat_manager.get_config(chat_id)["retrieval_mode"] == "hybrid"
    assert client.post(f"/chats/{chat_id}/experiments/{experiment_id}/apply", json={"variant": "zzz"}).status_code == 404
    assert client.post(f"/chats/{chat_id}/experiments/{experiment_id}/stop").json() == {"stopping": False}
    assert client.delete(f"/chats/{chat_id}/experiments/{experiment_id}").status_code == 200
    assert client.get(f"/chats/{chat_id}/experiments/{experiment_id}").status_code == 404


def test_a_bad_experiment_is_a_422_with_the_reason(chat_id):
    response = client.post(f"/chats/{chat_id}/experiments/plan", json={"variants": [{"overrides": {"retrieval_top_k": 5}}]})
    assert response.status_code == 422 and "no questions" in response.json()["detail"]
    eval_sets.save(chat_id, [{"question": "q"}])
    response = client.post(f"/chats/{chat_id}/experiments/plan", json={"variants": [{"overrides": {"chunk_size": 400}}]})
    assert response.status_code == 422 and "rebuilding the index" in response.json()["detail"]


def test_presets_prices_and_the_monitor_are_served(chat_id):
    presets = client.get(f"/chats/{chat_id}/experiments/presets").json()
    assert {p["name"] for p in presets["presets"]} == {"retrieval", "retrieval_extras", "models", "agent"}
    assert presets["objective"] == {"lambda": agent_runtime.DEFAULT_LAMBDA, "mu": agent_runtime.DEFAULT_MU}
    assert client.get("/runtime/prices").json()["built_in"]["claude-haiku-5-5"] == {"input": 0.1, "output": 0.5}
    updated = client.put("/runtime/prices", json={"prices": {"my-model": {"input": 1.5, "output": 3}}})
    assert updated.json()["yours"] == {"my-model": {"input": 1.5, "output": 3.0}}
    assert client.put("/runtime/prices", json={"prices": {"m": {"input": -1, "output": 1}}}).status_code == 422
    assert client.get(f"/chats/{chat_id}/runtime/stats").json()["replies"] == 0
