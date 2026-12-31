"""
What happened during one agent reply, as plain data a developer can read.

Settings change behaviour in ways the answer alone doesn't show: which model and parameters were actually sent, what
each search found and dropped, how long each tool took, how many tokens a call used, whether a call was retried or
handed to another provider. `Trace` collects that while the reply is produced; `finish` turns it into one dict that is
sent to the browser and saved with the reply (turns.py). It never carries the text of a prompt or an answer, only
sizes, so it can't leak what redaction removed.
"""

import json
import time
from typing import Any, Dict, List, Optional

import llm_config
import settings_schema
from llm_prompts import llm_options

VERSION = 1
MAX_TOOLS = 40
MAX_MODEL_CALLS = 40
MAX_EVENTS = 20
MAX_RETRIEVALS = 6
MAX_BYTES = 150_000          # a trace over this loses candidate previews, then candidate rows
LONG_VALUE = 120             # a setting longer than this is shown by its length


class Trace:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.model_calls: List[dict] = []
        self.tools: List[dict] = []
        self.events: List[str] = []

    def stopwatch(self):
        """Call the result for the milliseconds since this call."""
        began = self.clock()
        return lambda: int((self.clock() - began) * 1000)

    def model_call(self, ms: int, message: Any = None, with_tools: bool = False, provider: Optional[str] = None) -> None:
        """One request to the model: how long, tokens used (where the provider says), and how it ended."""
        if len(self.model_calls) >= MAX_MODEL_CALLS:
            return
        usage = getattr(message, "usage_metadata", None) or {}
        metadata = getattr(message, "response_metadata", None) or {}
        entry = {"ms": ms, "tools": with_tools}
        for key in ("input_tokens", "output_tokens"):
            if isinstance(usage.get(key), int):
                entry[key] = usage[key]
        stop = metadata.get("finish_reason") or metadata.get("done_reason") or metadata.get("stop_reason")
        if isinstance(stop, str):
            entry["stop"] = stop
        if provider:
            entry["provider"] = provider
        self.model_calls.append(entry)

    def tool_call(self, step: int, tool: str, status: str, ms: Optional[int], chars: int) -> None:
        if len(self.tools) < MAX_TOOLS:
            self.tools.append({"step": step, "tool": tool, "status": status, "ms": ms, "chars": chars})

    def note(self, text: str) -> None:
        """Something that changed how the reply was made: a retry, a fallback, a continuation."""
        if len(self.events) < MAX_EVENTS:
            self.events.append(text)


def _default_model(provider: str, info: dict) -> str:
    """The model a provider uses when the chat doesn't name one"""
    if provider == info["provider_id"]:
        return info["model"]
    try:
        return llm_config.get_providers_status().get(provider, {}).get("model") or ""
    except Exception:
        return ""


def effective_model(config: dict) -> Dict[str, Any]:
    """The provider, model and sampling parameters an answer from this chat is asked with."""
    options = llm_options(config, "answer")
    info = llm_config.get_model_info()
    provider = options.pop("provider", None) or info["provider_id"]
    model = options.pop("model", None) or _default_model(provider, info)
    sent = {key: value for key, value in options.items() if value not in (None, [], "")}
    if provider == "anthropic":
        sent.pop("temperature", None)          # not sent to Claude (see llm_config.get_llm)
        for key in ("top_p", "seed", "stop", "num_ctx"):
            sent.pop(key, None)
        cap = sent.pop("num_predict", None)    # Claude calls it max_tokens
        if cap:
            sent.setdefault("max_tokens", cap)
    elif provider == "openai":
        sent.pop("num_ctx", None)
        sent.pop("num_predict", None)
    return {"provider": provider, "model": model, "params": sent}


def changed_settings(config: dict) -> Dict[str, Any]:
    """The settings that aren't at their default, long ones shown as a length (the prompt addendum is the user's text)."""
    base = settings_schema.defaults()
    changed = {}
    for key in settings_schema.differs_from_default(config):
        value = config.get(key, base[key])
        if isinstance(value, str) and len(value) > LONG_VALUE:
            value = f"{len(value)} characters"
        changed[key] = value
    return changed


def finish(trace: Trace, config: dict, retrievals: List[dict], steps: int) -> Dict[str, Any]:
    """The trace as saved and sent: everything collected, bounded in size."""
    data = {
        "version": VERSION,
        "total_ms": int((trace.clock() - trace.started) * 1000),
        "steps": steps,
        "model": effective_model(config),
        "changed": changed_settings(config),
        "model_calls": trace.model_calls,
        "tools": trace.tools,
        "retrievals": [dict(r) for r in retrievals[:MAX_RETRIEVALS]],
        "events": trace.events,
    }
    sent = sum(c.get("input_tokens", 0) for c in trace.model_calls)
    got = sum(c.get("output_tokens", 0) for c in trace.model_calls)
    if sent or got:
        data["tokens"] = {"input": sent, "output": got}
    return shrink(data)


def _size(data: dict) -> int:
    return len(json.dumps(data, default=str))


def shrink(data: dict, limit: int = MAX_BYTES) -> dict:
    """Keep a trace under the limit: previews go first, then the lower-ranked candidate rows."""
    if _size(data) <= limit:
        return data
    for retrieval in data["retrievals"]:
        for row in retrieval.get("candidates", []):
            row.pop("preview", None)
    if _size(data) <= limit:
        return data
    for retrieval in data["retrievals"]:
        rows = retrieval.get("candidates", [])
        retrieval["candidates"] = rows[:10]
        retrieval["candidates_cut"] = max(0, len(rows) - 10)
    return data
