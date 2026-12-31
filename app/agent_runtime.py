"""
The agent runtime: measure the agent, try other settings, and keep what scores best.

Without a number, "the agent got better" is a feeling. This module gives the agent a score and a cost, and lets a
developer (or the runtime itself) change settings and see what that did.

    one run       a question from the chat's evaluation set (eval_sets.py) is answered by the real agent, headless: nothing
                  is written to the chat, code never runs, and the web is off unless asked for. It is graded, and its
                  tokens, dollars, seconds and tool calls are read from the reply's trace.
    an experiment the same questions run under several settings (variants), `repeats` times each, interleaved so that
                  stopping early leaves a fair comparison. Two modes:
                    compare  baseline plus the variants you list (and, optionally, one change at a time from the baseline)
                    tune     coordinate descent: for each dimension in turn, try its values from the best settings so
                             far and keep a change only when it is a measurable win
    the objective score − λ·dollars − μ·seconds, averaged per question: the quantity to maximise, with λ and μ saying
                  what a dollar and a second are worth in points of success. Scores are 0 to 1, so λ = 10 means
                  an extra cent per question must buy at least a tenth of a point.
    the verdict   a variant only "beats" the baseline when the paired per-question difference is more than two standard
                  errors from zero over at least three pairs; otherwise it is within noise or there isn't enough data.
    the monitor   the same facts for ordinary use: model, tool and retrieval timings and costs, read from the traces saved
                  with replies, no extra model calls.

A run costs real money with a cloud provider, so an experiment states how many runs it will make, can be given a dollar
and run budget (it stops, with a note, when it is spent), and is started only after the plan was shown.
"""

import json
import logging
import math
import os
import statistics
import threading
import time
import uuid
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import chat_manager
import eval_sets
import llm_config
import llm_errors
import model_prices
import settings_schema
import turn_trace

log = logging.getLogger(__name__)

FORCED = {"permission_mode": "safe", "agent_enabled": True}     # evaluation never runs code and always uses the agent
DEFAULT_OFFLINE = {"web_search_enabled": False}                  # the web changes between runs, which would be noise
MAX_VARIANTS = 24
MAX_RUNS = 2000
MAX_REPEATS = 10
MIN_PAIRS = 3
ANSWER_KEPT = 3000
DEFAULT_LAMBDA = 10.0        # points of success one dollar per question is worth losing
DEFAULT_MU = 0.01            # points of success one second per question is worth losing
DEFAULT_MIN_GAIN = 0.01      # tune mode adopts a change only if the objective rises at least this much (and it is not noise)

EXPERIMENT_STATUSES = ("running", "done", "stopped", "cancelled", "error", "interrupted")


# ------------------------------------------------------------------ one run

def effective_config(chat_config: dict, base: dict, overrides: dict) -> dict:
    """The settings one run uses: the chat's, then the experiment's, then the variant's, then what evaluation forces."""
    return settings_schema.sanitize({**chat_config, **base, **overrides, **FORCED})


def run_case(chat_id: str, case: dict, config: dict, judge: Optional[Callable] = None) -> dict:
    """Answer one evaluation question headlessly with `config`, and grade it. Never raises."""
    import agent                      # not at import: it reads the provider settings
    began = time.monotonic()
    parts: List[str] = []
    tools: List[str] = []
    sources: List[str] = []
    trace: dict = {}
    error: Optional[str] = None
    try:
        for event in agent.run_agent(chat_id, case["question"], [], config, record=False):
            kind = event.get("type")
            if kind == "chunk":
                parts.append(event.get("content", ""))
            elif kind == "reset":
                parts = []
            elif kind == "step":
                tools.append(event.get("tool", ""))
            elif kind == "sources":
                sources = [s.get("name", "") for s in event.get("content") or []]
            elif kind == "trace":
                trace = event.get("trace") or {}
            elif kind == "fallback":
                error = "the model can't call tools"
            elif kind == "permission_request":
                error = "the agent asked for permission to run code, which evaluation doesn't allow"
                break
    except Exception as exc:
        try:
            error = llm_errors.classify(exc).message
        except Exception:
            error = str(exc) or exc.__class__.__name__
    latency = time.monotonic() - began
    answer = "".join(parts)
    model = trace.get("model") or turn_trace.effective_model(config)
    tokens = trace.get("tokens") or {}
    tokens_in, tokens_out = tokens.get("input"), tokens.get("output")
    price = model_prices.price_of(model.get("provider"), model.get("model"))
    cost = model_prices.cost_of(tokens_in or 0, tokens_out or 0, price) if (tokens or model.get("provider") == "ollama") else None
    tool_rows = trace.get("tools") or []
    run = {
        "case_id": case["id"], "answer": answer[:ANSWER_KEPT], "error": error, "latency_s": round(latency, 3),
        "steps": trace.get("steps", len(tools)), "tools": tools, "sources": sorted({s for s in sources if s}),
        "tool_calls": len(tool_rows) or len(tools), "tool_errors": sum(1 for t in tool_rows if t.get("status") != "ok"),
        "tool_rows": [{"tool": t.get("tool"), "status": t.get("status"), "ms": t.get("ms")} for t in tool_rows],
        "model_calls": len(trace.get("model_calls") or []), "tokens_in": tokens_in, "tokens_out": tokens_out,
        "model": {"provider": model.get("provider"), "model": model.get("model")}, "cost": cost,
        "events": list(trace.get("events") or []),
    }
    try:
        run["grade"] = eval_sets.grade(case, {**run, "answer": answer}, judge)
    except Exception as exc:                                         # a grading bug must not lose the run
        run["grade"] = {"passed": False, "score": 0.0, "checks": [{"name": "graded", "ok": False, "detail": str(exc)}], "judged": None}
    return run


# ------------------------------------------------------------------ numbers

def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _percentile(values: List[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(math.ceil(fraction * len(ordered))) - 1)]


def _stderr(values: List[float]) -> Optional[float]:
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) >= 2 else None


def objective_of(score: float, cost: Optional[float], latency: Optional[float], lam: float, mu: float) -> float:
    return score - lam * (cost or 0.0) - mu * (latency or 0.0)


def run_objective(run: dict, lam: float, mu: float) -> float:
    return objective_of(run["grade"]["score"], run.get("cost"), run.get("latency_s"), lam, mu)


def metrics_of(runs: List[dict], lam: float, mu: float) -> dict:
    """What a set of runs came to: quality, cost, speed, tool behaviour and the objective."""
    n = len(runs)
    if not n:
        return {"runs": 0}
    scores = [r["grade"]["score"] for r in runs]
    priced = all(r.get("cost") is not None for r in runs)
    costs = [r["cost"] for r in runs if r.get("cost") is not None]
    latencies = [r["latency_s"] for r in runs]
    passes = sum(1 for r in runs if r["grade"]["passed"])
    calls = sum(r.get("tool_calls", 0) for r in runs)
    per_tool: Dict[str, dict] = {}
    for run in runs:
        for row in run.get("tool_rows", []):
            entry = per_tool.setdefault(row.get("tool") or "?", {"calls": 0, "errors": 0, "ms": []})
            entry["calls"] += 1
            entry["errors"] += 0 if row.get("status") == "ok" else 1
            if isinstance(row.get("ms"), (int, float)):
                entry["ms"].append(row["ms"])
    cost_mean = _mean(costs) if priced else None
    total_cost = sum(costs) if priced else None
    return {
        "runs": n, "passed": passes, "success_rate": passes / n, "score": _mean(scores), "score_se": _stderr(scores),
        "errors": sum(1 for r in runs if r.get("error")), "priced": priced,
        "cost_mean": cost_mean, "cost_total": total_cost,
        "cost_per_success": (total_cost / passes) if priced and passes else None,
        "latency_mean": _mean(latencies), "latency_p95": _percentile(latencies, 0.95),
        "tokens_in": _mean([r["tokens_in"] for r in runs if r.get("tokens_in") is not None]),
        "tokens_out": _mean([r["tokens_out"] for r in runs if r.get("tokens_out") is not None]),
        "tool_calls": calls / n, "tool_error_rate": (sum(r.get("tool_errors", 0) for r in runs) / calls) if calls else 0.0,
        "tools": {name: {"calls": e["calls"], "errors": e["errors"], "ms_mean": _mean(e["ms"])} for name, e in sorted(per_tool.items())},
        "objective": objective_of(_mean(scores), cost_mean, _mean(latencies), lam, mu),
    }


def _pairs(a: List[dict], b: List[dict]) -> List[Tuple[dict, dict]]:
    """Runs of the same question and repeat in two variants."""
    index = {(r["case_id"], r.get("repeat", 0)): r for r in b}
    return [(r, index[(r["case_id"], r.get("repeat", 0))]) for r in a if (r["case_id"], r.get("repeat", 0)) in index]


def compare(runs: List[dict], baseline_runs: List[dict], lam: float, mu: float) -> dict:
    """The paired difference in objective (runs minus baseline) and whether it is more than noise."""
    pairs = _pairs(runs, baseline_runs)
    diffs = [run_objective(r, lam, mu) - run_objective(b, lam, mu) for r, b in pairs]
    if len(diffs) < MIN_PAIRS:
        return {"pairs": len(diffs), "delta": _mean(diffs), "se": None, "verdict": "not enough runs"}
    delta, se = _mean(diffs), _stderr(diffs) or 0.0
    if se == 0.0:
        verdict = "better" if delta > 0 else "worse" if delta < 0 else "same"
    else:
        verdict = "better" if delta > 2 * se else "worse" if delta < -2 * se else "within noise"
    return {"pairs": len(diffs), "delta": delta, "se": se, "verdict": verdict}


def _dominates(a: dict, b: dict) -> bool:
    """a is at least as good as b on score, cost and time, and better on one."""
    key = lambda m: (-(m["score"] or 0.0), m["cost_mean"] or 0.0, m["latency_mean"] or 0.0)
    ka, kb = key(a), key(b)
    return all(x <= y for x, y in zip(ka, kb)) and any(x < y for x, y in zip(ka, kb))


def summarize(experiment: dict) -> dict:
    """Per-variant metrics, the paired comparison to the baseline, the efficient frontier, and what to adopt."""
    spec = experiment["spec"]
    lam, mu = spec["objective"]["lambda"], spec["objective"]["mu"]
    variants = experiment["variants"]
    rows = []
    for variant in variants:
        rows.append({"name": variant["name"], "overrides": variant["overrides"], "stage": variant.get("stage", 0),
                     **metrics_of(variant["runs"], lam, mu)})
    baseline_runs = variants[0]["runs"] if variants else []
    for row, variant in zip(rows, variants):
        if row["runs"] and variant is not variants[0]:
            row["vs_baseline"] = compare(variant["runs"], baseline_runs, lam, mu)
    measured = [r for r in rows if r["runs"]]
    for row in measured:
        row["efficient"] = not any(_dominates(other, row) for other in measured if other is not row)
    best = max(measured, key=lambda r: r["objective"]) if measured else None
    recommended = rows[0]["name"] if rows else None
    if experiment.get("incumbent"):
        recommended = experiment["incumbent"]            # tuning already decided, one measured step at a time
    elif best is not None and best is not rows[0]:
        verdict = (best.get("vs_baseline") or {}).get("verdict")
        if verdict == "better":
            recommended = best["name"]
    return {"variants": rows, "best": best["name"] if best else None, "recommended": recommended,
            "objective": {"lambda": lam, "mu": mu}}


# ------------------------------------------------------------------ describing and planning an experiment

DIMENSION_PRESETS = {
    "retrieval": [("retrieval_mode", ["similarity", "hybrid", "mmr", "keyword"]), ("retrieval_top_k", [3, 6, 10]),
                  ("retrieval_expand", ["off", "section", "neighbors"])],
    "retrieval_extras": [("retrieval_rerank", ["none", "llm"]), ("retrieval_query_transform", ["none", "rewrite", "multi_query"]),
                         ("retrieval_dedupe", [False, True])],
    "agent": [("max_agent_steps", [3, 6, 10]), ("tools_preread_chars", [0, 9000])],
}
PRESETS = {                      # name: (title, what it tries)
    "retrieval": ("how passages are found", "method, how many, and how much the model reads around each"),
    "retrieval_extras": ("search extras", "reranking, query rewriting, dropping near-duplicates (each can add model calls)"),
    "models": ("which model answers", "the provider's usual models, to see what a bigger or smaller one is worth"),
    "agent": ("agent limits", "how many tool calls it may take, and whether small documents are read whole"),
}
MODEL_CHOICES = {"anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"], "openai": ["gpt-4o-mini", "gpt-4o"]}


def preset_dimensions(name: str, config: dict) -> List[dict]:
    """The dimensions of a preset, with values the chat already uses left to the baseline."""
    if name == "models":
        provider = config.get("llm_provider") or (llm_config.get_model_info()["provider_id"])
        if provider == "ollama":
            installed = llm_config.list_ollama_models() or []
            values = [m["name"] if isinstance(m, dict) else str(m) for m in installed][:4]
        else:
            values = MODEL_CHOICES.get(provider, [])
        return [{"key": "llm_model", "values": values}] if values else []
    return [{"key": key, "values": list(values)} for key, values in DIMENSION_PRESETS.get(name, [])]


def _label(key: str, value) -> str:
    return f"{key}={str(value).lower() if isinstance(value, bool) else value}"


def _check_overrides(overrides: dict, where: str) -> dict:
    """Validated settings for a variant. Raises ValueError saying which setting is wrong."""
    unknown = [k for k in overrides if k not in settings_schema.FIELDS_BY_KEY]
    if unknown:
        raise ValueError(f"{where}: {unknown[0]} isn't a setting")
    for key in overrides:
        if settings_schema.FIELDS_BY_KEY[key].get("reindex"):
            raise ValueError(f"{where}: {key} is set when documents are indexed, so it can't be compared without rebuilding the index")
        if key in FORCED:
            raise ValueError(f"{where}: {key} is fixed during evaluation")
    merged, errors = settings_schema.validate(overrides)
    if errors:
        raise ValueError(f"{where}: {errors[0]['field']} {errors[0]['message']}")
    return {key: merged[key] for key in overrides}


def clean_spec(raw: dict, chat_config: dict, case_ids: List[str]) -> dict:
    """A usable experiment spec from a request. Raises ValueError with the first thing wrong."""
    if not isinstance(raw, dict):
        raise ValueError("an experiment is an object")
    mode = raw.get("mode", "compare")
    if mode not in ("compare", "tune"):
        raise ValueError("mode is compare or tune")
    chosen = raw.get("cases")
    if chosen is not None:
        missing = [c for c in chosen if c not in case_ids]
        if missing:
            raise ValueError(f"there is no case {missing[0]}")
        case_ids = [c for c in case_ids if c in chosen]
    if not case_ids:
        raise ValueError("there are no questions to run. add some to the evaluation set first")
    repeats = raw.get("repeats", 1)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= MAX_REPEATS:
        raise ValueError(f"repeats is a whole number from 1 to {MAX_REPEATS}")
    objective_in = raw.get("objective") if isinstance(raw.get("objective"), dict) else {}
    objective = {}
    for key, default in (("lambda", DEFAULT_LAMBDA), ("mu", DEFAULT_MU)):
        value = objective_in.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"the weight {key} is a number of at least 0")
        objective[key] = float(value)
    budget_in = raw.get("budget") if isinstance(raw.get("budget"), dict) else {}
    budget = {}
    for key in ("max_cost", "max_runs"):
        value = budget_in.get(key)
        if value in (None, "", 0):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"the budget {key} is a positive number")
        budget[key] = float(value) if key == "max_cost" else int(value)
    base = _check_overrides(raw.get("base") if isinstance(raw.get("base"), dict) else DEFAULT_OFFLINE, "base")
    dimensions = []
    for number, dim in enumerate(raw.get("dimensions") or [], 1):
        key, values = (dim or {}).get("key"), (dim or {}).get("values")
        if not isinstance(values, list) or not values:
            raise ValueError(f"dimension {number} needs values to try")
        for value in values:
            _check_overrides({key: value}, f"dimension {number}")
        dimensions.append({"key": key, "values": values})
    variants = []
    for number, variant in enumerate(raw.get("variants") or [], 1):
        overrides = _check_overrides((variant or {}).get("overrides") or {}, f"variant {number}")
        if not overrides:
            raise ValueError(f"variant {number} changes nothing")
        name = str((variant or {}).get("name") or " + ".join(_label(k, v) for k, v in overrides.items()))[:80]
        variants.append({"name": name, "overrides": overrides})
    if mode == "tune" and not dimensions:
        raise ValueError("tuning needs at least one dimension to try")
    if mode == "compare" and not dimensions and not variants:
        raise ValueError("a comparison needs a variant or a dimension to try next to the baseline")
    spec = {"name": str(raw.get("name") or "experiment").strip()[:80] or "experiment", "mode": mode, "cases": case_ids,
            "repeats": repeats, "objective": objective, "budget": budget, "base": base, "dimensions": dimensions,
            "variants": variants, "judge": bool(raw.get("judge", True)),
            "min_gain": float(raw["min_gain"]) if isinstance(raw.get("min_gain"), (int, float)) and raw["min_gain"] >= 0 else DEFAULT_MIN_GAIN}
    if len(expand_compare(spec, chat_config)) > MAX_VARIANTS and mode == "compare":
        raise ValueError(f"at most {MAX_VARIANTS} variants in one comparison")
    return spec


def _effective_value(chat_config: dict, base: dict, overrides: dict, key: str):
    return effective_config(chat_config, base, overrides).get(key)


def expand_compare(spec: dict, chat_config: dict) -> List[dict]:
    """Baseline first, then the listed variants, then each dimension's values one at a time from the baseline."""
    variants = [{"name": "current", "overrides": {}, "stage": 0}]
    names = {"current"}

    def add(name, overrides):
        if name not in names:
            names.add(name)
            variants.append({"name": name, "overrides": overrides, "stage": 0})
    for variant in spec["variants"]:
        add(variant["name"], dict(variant["overrides"]))
    for dim in spec["dimensions"]:
        for value in dim["values"]:
            if _effective_value(chat_config, spec["base"], {}, dim["key"]) != value:
                add(_label(dim["key"], value), {dim["key"]: value})
    return variants


def plan(chat_id: str, spec: dict, chat_config: dict) -> dict:
    """What an experiment would do and cost, before anything runs."""
    cases = len(spec["cases"])
    if spec["mode"] == "compare":
        variants = expand_compare(spec, chat_config)
        runs = len(variants) * cases * spec["repeats"]
        shown = [{"name": v["name"], "overrides": v["overrides"]} for v in variants]
    else:
        candidates = sum(len(d["values"]) for d in spec["dimensions"])
        runs = (1 + candidates) * cases * spec["repeats"]       # an upper bound: values already in use and stages are skipped
        shown = [{"name": "current", "overrides": {}}] + [{"name": _label(d["key"], v), "overrides": {d["key"]: v}}
                                                          for d in spec["dimensions"] for v in d["values"]]
        variants = shown
    models, seen = [], set()
    for variant in variants:
        config = effective_config(chat_config, spec["base"], variant["overrides"])
        info = turn_trace.effective_model(config)
        key = (info["provider"], info["model"])
        if key not in seen:
            seen.add(key)
            models.append({"provider": info["provider"], "model": info["model"],
                           "priced": model_prices.price_of(info["provider"], info["model"]) is not None, "local": info["provider"] == "ollama"})
    warnings = []
    unpriced = [m for m in models if not m["priced"]]
    if unpriced and (spec["objective"]["lambda"] > 0 or "max_cost" in spec["budget"]):
        warnings.append("no price for " + ", ".join(f"{m['model'] or m['provider']}" for m in unpriced)
                        + ". set its price, or cost counts as zero in the score and the dollar budget can't be enforced for it.")
    if runs > MAX_RUNS:
        warnings.append(f"{runs} runs is more than the {MAX_RUNS} an experiment can make")
    if spec["budget"].get("max_runs") and runs > spec["budget"]["max_runs"]:
        warnings.append(f"the run budget ({spec['budget']['max_runs']}) is smaller than the {runs} runs planned, so it will stop early")
    remote = [m for m in models if not m["local"]]
    return {"mode": spec["mode"], "variants": shown, "cases": cases, "repeats": spec["repeats"], "runs": runs,
            "model_calls_estimate": runs * 2, "models": models, "warnings": warnings, "sends_to_cloud": bool(remote),
            "judge": spec["judge"] and any(c.get("rubric") for c in eval_sets.load(chat_id))}


# ------------------------------------------------------------------ storage

def _dir(chat_id: str) -> str:
    return os.path.join(chat_manager._chat_dir(chat_id), "experiments")


def _path(chat_id: str, experiment_id: str) -> str:
    safe = "".join(ch for ch in experiment_id if ch.isalnum() or ch in "-_")
    return os.path.join(_dir(chat_id), safe + ".json")


_write_lock = threading.Lock()


def _save(chat_id: str, experiment: dict) -> None:
    if not chat_manager.chat_exists(chat_id):
        return              # the chat was deleted: writing would bring its folder back
    with _write_lock:
        os.makedirs(_dir(chat_id), exist_ok=True)
        chat_manager._write_json_atomic(_path(chat_id, experiment["id"]), experiment)


_threads: Dict[str, threading.Thread] = {}
_cancels: Dict[str, threading.Event] = {}
_registry_lock = threading.Lock()
_start_lock = threading.Lock()          # so two requests at once can't both find that nothing is running


def _alive(experiment_id: str) -> bool:
    thread = _threads.get(experiment_id)
    return bool(thread and thread.is_alive())


def load(chat_id: str, experiment_id: str) -> dict:
    """An experiment as stored, with its summary. Raises ValueError if there isn't one."""
    try:
        with open(_path(chat_id, experiment_id), "r", encoding="utf-8") as f:
            experiment = json.load(f)
    except (OSError, ValueError):
        raise ValueError(f"no experiment {experiment_id}")
    if experiment.get("status") == "running" and not _alive(experiment["id"]):
        experiment["status"] = "interrupted"            # the backend stopped while it was running
        experiment["stop_reason"] = experiment.get("stop_reason") or "the backend stopped before it finished"
    experiment["summary"] = summarize(experiment)
    return experiment


def listing(chat_id: str) -> List[dict]:
    """Experiments of a chat, newest first, without their runs."""
    found = []
    try:
        names = os.listdir(_dir(chat_id))
    except OSError:
        return []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            experiment = load(chat_id, name[:-5])
        except ValueError:
            continue
        summary = experiment["summary"]
        best = next((v for v in summary["variants"] if v["name"] == summary["best"]), None)
        found.append({"id": experiment["id"], "name": experiment["spec"]["name"], "mode": experiment["spec"]["mode"],
                      "status": experiment["status"], "created": experiment["created"], "progress": experiment["progress"],
                      "spent": experiment["spent"], "best": summary["best"], "recommended": summary["recommended"],
                      "best_score": best.get("score") if best else None})
    return sorted(found, key=lambda e: e["created"], reverse=True)


def delete(chat_id: str, experiment_id: str) -> None:
    if _alive(experiment_id):
        raise ValueError("it is still running. stop it first")
    try:
        os.remove(_path(chat_id, experiment_id))
    except OSError:
        raise ValueError(f"no experiment {experiment_id}")


def running_in(chat_id: str) -> Optional[str]:
    for entry in listing(chat_id):
        if entry["status"] == "running":
            return entry["id"]
    return None


# ------------------------------------------------------------------ running

def _new_variant(name, overrides, stage):
    return {"name": name, "overrides": overrides, "stage": stage, "runs": []}


def _spend(experiment: dict) -> dict:
    runs = [r for v in experiment["variants"] for r in v["runs"]]
    return {"runs": len(runs), "cost": sum(r["cost"] for r in runs if r.get("cost") is not None),
            "unpriced_runs": sum(1 for r in runs if r.get("cost") is None),
            "seconds": round(sum(r["latency_s"] for r in runs), 1)}


class _Stop(Exception):
    def __init__(self, status: str, reason: str):
        self.status, self.reason = status, reason


def _run_stage(chat_id, experiment, cases, variants, chat_config, runner, judge, cancel):
    """Run every missing (case, repeat, variant) of a stage, interleaved so that stopping early stays balanced."""
    spec = experiment["spec"]
    tasks = []
    for repeat in range(spec["repeats"]):
        for case in cases:
            for variant in variants:
                if not any(r["case_id"] == case["id"] and r["repeat"] == repeat for r in variant["runs"]):
                    tasks.append((repeat, case, variant))
    experiment["progress"]["total"] += len(tasks)
    _save(chat_id, experiment)
    for repeat, case, variant in tasks:
        if cancel.is_set():
            raise _Stop("cancelled", "stopped by you")
        budget, spent = spec["budget"], experiment["spent"]
        if budget.get("max_runs") and spent["runs"] >= budget["max_runs"]:
            raise _Stop("stopped", f"the run budget of {budget['max_runs']} was reached")
        if budget.get("max_cost") and spent["cost"] >= budget["max_cost"]:
            raise _Stop("stopped", f"the cost budget of ${budget['max_cost']:.2f} was reached")
        experiment["progress"]["current"] = f"{variant['name']} · {case['question'][:60]}"
        run = runner(chat_id, case, effective_config(chat_config, spec["base"], variant["overrides"]), judge)
        run["repeat"] = repeat
        variant["runs"].append(run)
        experiment["progress"]["done"] += 1
        experiment["spent"] = _spend(experiment)
        _save(chat_id, experiment)


def _execute(chat_id: str, experiment: dict, cases: List[dict], chat_config: dict, runner, judge, cancel) -> None:
    spec = experiment["spec"]
    lam, mu = spec["objective"]["lambda"], spec["objective"]["mu"]
    try:
        if spec["mode"] == "compare":
            variants = [_new_variant(v["name"], v["overrides"], 0) for v in expand_compare(spec, chat_config)]
            experiment["variants"] = variants
            _run_stage(chat_id, experiment, cases, variants, chat_config, runner, judge, cancel)
        else:
            incumbent = _new_variant("current", {}, 0)
            experiment["variants"] = [incumbent]
            experiment["adopted"] = []
            _run_stage(chat_id, experiment, cases, [incumbent], chat_config, runner, judge, cancel)
            for number, dim in enumerate(spec["dimensions"], 1):
                challengers = []
                for value in dim["values"]:
                    if _effective_value(chat_config, spec["base"], incumbent["overrides"], dim["key"]) == value:
                        continue
                    name = _label(dim["key"], value) if not incumbent["overrides"] else f"{incumbent['name']} + {_label(dim['key'], value)}"
                    challenger = _new_variant(name, {**incumbent["overrides"], dim["key"]: value}, number)
                    challengers.append(challenger)
                    experiment["variants"].append(challenger)
                _run_stage(chat_id, experiment, cases, challengers, chat_config, runner, judge, cancel)
                best, best_gain = None, spec["min_gain"]
                for challenger in challengers:
                    result = compare(challenger["runs"], incumbent["runs"], lam, mu)
                    if result["verdict"] == "better" and result["delta"] >= best_gain:
                        best, best_gain = challenger, result["delta"]
                if best is not None:
                    experiment["adopted"].append({"stage": number, "variant": best["name"], "gain": round(best_gain, 4)})
                    incumbent = best
                # rerun nothing: the incumbent's runs carry over into the next stage as they are
            experiment["incumbent"] = incumbent["name"]
        experiment["status"], experiment["stop_reason"] = "done", None
    except _Stop as stop:
        experiment["status"], experiment["stop_reason"] = stop.status, stop.reason
    except Exception as exc:
        experiment["status"], experiment["stop_reason"] = "error", f"{exc.__class__.__name__}: {exc}"
    experiment["progress"]["current"] = None
    experiment["finished"] = datetime.now().isoformat(timespec="seconds")
    experiment["spent"] = _spend(experiment)
    _save(chat_id, experiment)


def start(chat_id: str, raw_spec: dict, runner: Optional[Callable] = None, judge: Optional[Callable] = None) -> dict:
    """
    Validate an experiment and begin it in the background. Returns it as stored (status "running").
    Raises ValueError for a bad spec, or when another experiment of this chat is still running.
    """
    runner = runner or run_case
    chat_config = chat_manager.get_config(chat_id)
    cases = eval_sets.load(chat_id)
    spec = clean_spec(raw_spec, chat_config, [c["id"] for c in cases])
    if running_in(chat_id):
        raise ValueError("another experiment is running in this chat. wait for it or stop it")
    if plan(chat_id, spec, chat_config)["runs"] > MAX_RUNS:
        raise ValueError(f"that is more than the {MAX_RUNS} runs an experiment can make. use fewer variants, questions or repeats")
    selected = [c for c in cases if c["id"] in spec["cases"]]
    if judge is None and spec["judge"] and any(c.get("rubric") for c in selected):
        try:
            import llm_prompts
            judge = eval_sets.judge_with(llm_prompts._chat_llm(config=chat_config, role="utility"))
        except Exception as exc:
            log.warning("no judge for the rubrics (%s)", exc)
    experiment = {"id": uuid.uuid4().hex[:10], "version": 1, "created": datetime.now().isoformat(timespec="seconds"),
                  "status": "running", "stop_reason": None, "spec": spec, "variants": [], "stage": 0,
                  "case_questions": {c["id"]: c["question"] for c in selected}, "chat_config_at_start": chat_config,
                  "progress": {"done": 0, "total": 0, "current": None}, "spent": {"runs": 0, "cost": 0.0, "unpriced_runs": 0, "seconds": 0.0}}
    cancel = threading.Event()
    thread = threading.Thread(target=_execute, args=(chat_id, experiment, selected, chat_config, runner, judge, cancel),
                              name=f"experiment-{experiment['id']}", daemon=True)
    with _start_lock:
        if running_in(chat_id):
            raise ValueError("another experiment is running in this chat. wait for it or stop it")
        _save(chat_id, experiment)
        with _registry_lock:
            _cancels[experiment["id"]] = cancel
            _threads[experiment["id"]] = thread
        thread.start()
    return experiment


def cancel_chat(chat_id: str) -> None:
    """Stop whatever experiment a chat has running (it is being deleted)."""
    running = running_in(chat_id)
    if running:
        stop(running)


def stop(experiment_id: str) -> bool:
    """Ask a running experiment to stop after the run it is in. False if it isn't running."""
    cancel = _cancels.get(experiment_id)
    if cancel is None or not _alive(experiment_id):
        return False
    cancel.set()
    return True


def wait(experiment_id: str, timeout: float = 30.0) -> None:
    thread = _threads.get(experiment_id)
    if thread:
        thread.join(timeout)


def apply(chat_id: str, experiment_id: str, variant_name: Optional[str] = None) -> dict:
    """
    Put a variant's settings on the chat (the recommended one unless named). The experiment's own fixed settings,
    such as the web being off, are not copied. Returns {config, changed, variant}. Raises ValueError.
    """
    experiment = load(chat_id, experiment_id)
    summary = experiment["summary"]
    name = variant_name or summary["recommended"]
    variant = next((v for v in experiment["variants"] if v["name"] == name), None)
    if variant is None:
        raise ValueError(f"no variant {name}")
    config = chat_manager.get_config(chat_id)
    merged, errors = settings_schema.validate(variant["overrides"], config)
    if errors:
        raise ValueError(f"{errors[0]['field']} {errors[0]['message']}")
    changed = {k: v for k, v in variant["overrides"].items() if config.get(k) != v}
    saved = chat_manager.save_config(chat_id, merged)
    return {"config": saved, "changed": changed, "variant": name}


# ------------------------------------------------------------------ the monitor

def live_stats(chat_id: str, limit: int = 200) -> dict:
    """
    How the agent has been doing in ordinary use, from the traces saved with its replies (the latest `limit`): per model
    the replies, time, tokens and cost; per tool the calls, failure rate and time; how often a reply needed a retry or a
    fallback. Nothing here asks a model anything.
    """
    traced = [m["trace"] for m in chat_manager.get_messages(chat_id)
              if m.get("role") == "assistant" and isinstance(m.get("trace"), dict)][-limit:]
    models: Dict[str, dict] = {}
    tools: Dict[str, dict] = {}
    searches = {"count": 0, "ms": [], "candidates": []}
    noted = 0
    for trace in traced:
        info = trace.get("model") or {}
        label = f"{info.get('provider') or '?'} · {info.get('model') or '?'}"
        entry = models.setdefault(label, {"provider": info.get("provider"), "model": info.get("model"), "replies": 0, "ms": [],
                                          "tokens_in": 0, "tokens_out": 0, "calls": 0, "steps": 0})
        entry["replies"] += 1
        entry["ms"].append(trace.get("total_ms") or 0)
        tokens = trace.get("tokens") or {}
        entry["tokens_in"] += tokens.get("input", 0)
        entry["tokens_out"] += tokens.get("output", 0)
        entry["calls"] += len(trace.get("model_calls") or [])
        entry["steps"] += trace.get("steps") or 0
        for row in trace.get("tools") or []:
            tool = tools.setdefault(row.get("tool") or "?", {"calls": 0, "errors": 0, "ms": [], "chars": []})
            tool["calls"] += 1
            tool["errors"] += 0 if row.get("status") == "ok" else 1
            if isinstance(row.get("ms"), (int, float)):
                tool["ms"].append(row["ms"])
            tool["chars"].append(row.get("chars") or 0)
        for retrieval in trace.get("retrievals") or []:
            searches["count"] += 1
            if isinstance(retrieval.get("total_ms"), (int, float)):
                searches["ms"].append(retrieval["total_ms"])
            searches["candidates"].append(len(retrieval.get("candidates") or []))
        noted += 1 if trace.get("events") else 0
    model_rows = []
    for label, e in models.items():
        price = model_prices.price_of(e["provider"], e["model"])
        cost = model_prices.cost_of(e["tokens_in"], e["tokens_out"], price)
        model_rows.append({"label": label, "provider": e["provider"], "model": e["model"], "replies": e["replies"],
                           "ms_mean": _mean(e["ms"]), "ms_p95": _percentile(e["ms"], 0.95), "tokens_in": e["tokens_in"],
                           "tokens_out": e["tokens_out"], "cost": cost, "cost_per_reply": (cost / e["replies"]) if cost is not None else None,
                           "model_calls_per_reply": e["calls"] / e["replies"], "steps_per_reply": e["steps"] / e["replies"]})
    tool_rows = [{"tool": name, "calls": t["calls"], "errors": t["errors"], "error_rate": t["errors"] / t["calls"],
                  "ms_mean": _mean(t["ms"]), "chars_mean": _mean(t["chars"])} for name, t in sorted(tools.items())]
    return {"replies": len(traced), "models": model_rows, "tools": tool_rows,
            "searches": {"count": searches["count"], "ms_mean": _mean(searches["ms"]), "candidates_mean": _mean(searches["candidates"])},
            "replies_with_events": noted,
            "note": "read from the traces saved with replies; replies from before traces were recorded aren't counted"}
