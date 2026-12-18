"""
Every per-chat setting, described once.

The schema below is the single source of truth for a chat's configuration: the defaults, the valid ranges,
the labels and help text the settings screen shows, and which settings depend on others. The backend validates
writes against it, the settings screen is drawn from it (GET /settings/schema), and adding a knob is one entry here.

Settings stay flat (`max_agent_steps`, `retrieval_top_k`, ...) so a config.json written before a setting existed
still loads: whatever it lacks is filled in from the defaults.

Two ways to check a value:
  validate()  strict, for writes: returns what is wrong, field by field
  sanitize()  lenient, for reads: a value that can't be used is replaced by its default (or clamped), so one bad
              entry in a file can never break a turn
"""

from typing import Any, Dict, List, Optional, Tuple

PROVIDERS = ("openai", "anthropic", "ollama")

# Every tool the agent can be offered (see agent_tools.ToolBox.tools; a test keeps the two in step)
TOOL_NAMES = (
    "search_documents", "read_document", "list_documents", "calculator", "current_datetime",
    "web_search", "fetch_url", "run_python", "save_code",
    "compact_context", "keep_only_context", "forget_context", "remember",
)
# Tools whose permission can be set one by one (the ones that change things on the user's computer)
GUARDED_TOOLS = ("run_python", "save_code")
TOOL_PERMISSIONS = ("inherit", "ask", "allow", "deny")

GROUPS = [
    {"key": "model", "label": "model", "help": "Which model answers, and how it samples."},
    {"key": "retrieval", "label": "retrieval", "help": "How passages are found in your documents and what the model reads."},
    {"key": "chunking", "label": "chunking", "help": "How documents are cut up when they are indexed."},
    {"key": "tools", "label": "tools", "help": "What the agent may use, and the limits on each tool."},
    {"key": "context", "label": "context", "help": "How much of the conversation the model is shown."},
    {"key": "agent", "label": "agent", "help": "How the agent works through a question."},
]


def _choices(*pairs) -> List[dict]:
    return [{"value": value, "label": label, **({"help": help_} if help_ else {})} for value, label, help_ in pairs]


def _field(key: str, group: str, type_: str, default: Any, label: str, help_: str, **extra) -> dict:
    return {"key": key, "group": group, "type": type_, "default": default, "label": label, "help": help_, **extra}


# Claude's current models reject sampling parameters outright, so they are never sent (see llm_config.get_llm)
_NOT_CLAUDE = {"providers": ["openai", "ollama"], "unsupported_reason": "Claude's current models don't accept this setting"}

FIELDS: List[dict] = [
    # --- model ---
    _field("llm_provider", "model", "choice", "", "provider",
           "Answer with this provider in this chat. Empty uses whichever one is active in ai provider.",
           choices=_choices(("", "active provider", None), ("openai", "OpenAI", None),
                            ("anthropic", "Claude", None), ("ollama", "Ollama (local)", None))),
    _field("llm_model", "model", "str", "", "model",
           "Model name for answers and the agent, e.g. gpt-4o-mini or llama3.2:latest. Empty uses the provider's default.",
           max_length=120, placeholder="provider default"),
    _field("llm_utility_model", "model", "str", "", "utility model",
           "A cheaper model for housekeeping: titles, compaction, query rewriting, reranking. Empty uses the answer model.",
           max_length=120, placeholder="same as model"),
    _field("llm_temperature", "model", "float", 0.0, "temperature",
           "Randomness of the reply. 0 is as repeatable as the model allows.",
           min=0.0, max=2.0, step=0.05, **_NOT_CLAUDE),
    _field("llm_top_p", "model", "float", 1.0, "top p",
           "Nucleus sampling: only the most likely tokens that add up to this much probability are considered. 1 is off.",
           min=0.0, max=1.0, step=0.05, **_NOT_CLAUDE),
    _field("llm_max_output_tokens", "model", "int", 0, "max output tokens",
           "Longest reply. 0 uses the app's default (4096). A cut-off reply is continued automatically.",
           min=0, max=64000, step=256, unit="tokens"),
    _field("llm_num_ctx", "model", "int", 0, "context window",
           "Ollama only: how many tokens the model can hold at once, prompt and reply together. 0 uses the app's default (8192).",
           min=0, max=262144, step=1024, unit="tokens", providers=["ollama"],
           unsupported_reason="only Ollama has a context window you can set"),
    _field("llm_seed", "model", "int", -1, "seed",
           "Fix the random seed for repeatable output. -1 leaves it random.",
           min=-1, max=2147483647, providers=["openai", "ollama"],
           unsupported_reason="Claude's current models don't accept a seed"),
    _field("llm_stop", "model", "list", [], "stop sequences",
           "The model stops as soon as it writes one of these. Up to 4, one per line.",
           max_items=4, max_item_length=40, providers=["openai", "ollama"],
           unsupported_reason="stop sequences aren't sent to Claude"),
    _field("llm_system_prompt", "model", "text", "", "extra instructions",
           "Added to the agent's system prompt for every message in this chat.",
           max_length=4000, placeholder="e.g. answer in Spanish; prefer short code examples"),

    # --- retrieval ---
    _field("retrieval_mode", "retrieval", "choice", "similarity", "method",
           "How candidates are found. Hybrid helps most with exact names, identifiers and error codes.",
           choices=_choices(
               ("similarity", "similarity", "nearest in meaning"),
               ("mmr", "MMR", "nearest in meaning, but varied: skips near-repeats"),
               ("keyword", "keyword (BM25)", "matches the words themselves"),
               ("hybrid", "hybrid", "meaning and keywords, fused by rank"))),
    _field("retrieval_top_k", "retrieval", "int", 4, "passages",
           "How many passages are kept for the model (after reranking, filtering and dedupe).",
           min=1, max=30, unit="passages"),
    _field("retrieval_candidates", "retrieval", "int", 0, "candidate pool",
           "How many to fetch before reranking, filtering and dedupe. 0 picks 3 times the passages.",
           min=0, max=200, unit="passages"),
    _field("retrieval_mmr_lambda", "retrieval", "float", 0.5, "MMR balance",
           "0 favours variety, 1 favours relevance.", min=0.0, max=1.0, step=0.05,
           requires={"retrieval_mode": ["mmr"]}),
    _field("retrieval_hybrid_weight", "retrieval", "float", 0.5, "vector weight",
           "How much the meaning-based ranking counts against the keyword ranking. 0.5 is even.",
           min=0.0, max=1.0, step=0.05, requires={"retrieval_mode": ["hybrid"]}),
    _field("retrieval_rrf_k", "retrieval", "int", 60, "rank fusion constant",
           "Reciprocal rank fusion constant. Lower values reward the very top ranks more.",
           min=1, max=200, requires={"retrieval_mode": ["hybrid"]}, advanced=True),
    _field("retrieval_min_score", "retrieval", "float", 0.0, "minimum score",
           "Drop passages scoring below this (0 to 1, higher is closer). 0 keeps everything. With a cutoff the answer can be "
           "\"nothing relevant\" instead of the least bad match.",
           min=0.0, max=1.0, step=0.01, requires={"retrieval_mode": ["similarity", "mmr", "hybrid"]}),
    _field("retrieval_query_transform", "retrieval", "choice", "none", "query rewriting",
           "Change the question before searching.",
           choices=_choices(
               ("none", "none", None),
               ("rewrite", "rewrite", "one clearer search query; +1 model call"),
               ("multi_query", "multi-query", "several phrasings, results fused; +1 model call"),
               ("hyde", "HyDE", "search with a made-up answer instead of the question; +1 model call")),
           cost="uses the utility model"),
    _field("retrieval_multi_query_n", "retrieval", "int", 3, "phrasings",
           "How many alternative queries to search with.", min=2, max=6,
           requires={"retrieval_query_transform": ["multi_query"]}),
    _field("retrieval_rerank", "retrieval", "choice", "none", "rerank",
           "Have a model re-order the candidate pool before the best are kept.",
           choices=_choices(("none", "none", None), ("llm", "model rerank", "one extra model call per search")),
           cost="uses the utility model"),
    _field("retrieval_files", "retrieval", "list", [], "only these documents",
           "Search just these files (exact names, one per line). Empty searches all of them.",
           max_items=50, max_item_length=300),
    _field("retrieval_max_per_file", "retrieval", "int", 0, "max per document",
           "Keep at most this many passages from any one file, so one long document can't crowd out the rest. 0 is no cap.",
           min=0, max=30),
    _field("retrieval_dedupe", "retrieval", "bool", False, "drop near-duplicates",
           "Drop a passage that overlaps another kept passage from the same place (chunks overlap by design).", advanced=True),
    _field("retrieval_expand", "retrieval", "choice", "section", "what the model reads",
           "How much surrounding text goes with each matched passage.",
           choices=_choices(
               ("off", "the passage only", None),
               ("section", "its section", "the larger block it sits in"),
               ("neighbors", "neighbouring passages", "the passages before and after it"),
               ("document", "the whole document", "up to the character limits below"))),
    _field("retrieval_neighbors", "retrieval", "int", 1, "neighbours each side",
           "How many passages before and after.", min=1, max=5, requires={"retrieval_expand": ["neighbors"]}),
    _field("retrieval_parent_size", "retrieval", "int", 3000, "section size",
           "Target size of a section.", min=500, max=20000, step=100, unit="chars",
           requires={"retrieval_expand": ["section"]}),
    _field("retrieval_parent_max_chars", "retrieval", "int", 4000, "max per passage",
           "Most text shown for any one match.", min=500, max=60000, step=100, unit="chars",
           requires={"retrieval_expand": ["section", "neighbors", "document"]}),
    _field("retrieval_total_chars", "retrieval", "int", 9000, "max in total",
           "Most text shown for all matches together.", min=1000, max=120000, step=500, unit="chars",
           requires={"retrieval_expand": ["section", "neighbors", "document"]}),
    _field("retrieval_order", "retrieval", "choice", "relevance", "order",
           "The order the model reads the passages in.",
           choices=_choices(("relevance", "best first", None), ("document", "document order", "reading order, file by file"))),
    _field("retrieval_location_header", "retrieval", "bool", True, "say where each passage is",
           "Prefix each passage with its file and character range.", advanced=True),

    # --- chunking (index time) ---
    _field("chunk_size", "chunking", "int", 1200, "chunk size",
           "Characters per indexed chunk. Smaller chunks match more precisely; larger ones carry more context.",
           min=200, max=8000, step=50, unit="chars", reindex=True),
    _field("chunk_overlap", "chunking", "int", 200, "chunk overlap",
           "Characters shared between neighbouring chunks, so a sentence on the boundary isn't lost.",
           min=0, max=2000, step=10, unit="chars", reindex=True),
    _field("chunk_splitter", "chunking", "choice", "recursive", "splitter",
           "Where chunks are cut.",
           choices=_choices(
               ("recursive", "paragraphs, then sentences", "the default"),
               ("markdown", "markdown headings first", "keeps a section together when it fits")),
           reindex=True),
    _field("chunk_summary_line", "chunking", "bool", True, "summary line per chunk",
           "Put a one-line model-written summary in front of each chunk before it is embedded. Better matches, but one "
           "model call per chunk while indexing.",
           reindex=True, cost="one model call per chunk"),

    # --- tools ---
    _field("tools_disabled", "tools", "multichoice", [], "available tools",
           "Untick a tool to switch it off in this chat. The model won't be told it exists.",
           choices=_choices(*[(name, name, None) for name in TOOL_NAMES]), inverted=True),
    _field("web_search_enabled", "tools", "bool", True, "web access",
           "Let the agent search the web and read pages. Off removes web_search and fetch_url."),
    _field("tools_permissions", "tools", "map", {}, "permission per tool",
           "Override the code permission for one tool. inherit follows it; ask always asks, even in bypass mode; allow "
           "doesn't ask (risky code still does); deny removes the tool. Safe mode still means no code at all.",
           keys=list(GUARDED_TOOLS), choices=_choices(*[(p, p, None) for p in TOOL_PERMISSIONS]), advanced=True),
    _field("tools_web_results", "tools", "int", 5, "web results",
           "Search results fetched per web search.", min=1, max=10, requires={"web_search_enabled": [True]}),
    _field("tools_web_pages", "tools", "int", 2, "pages read",
           "Top results whose page is also read, not just the snippet. 0 uses snippets only.", min=0, max=5,
           requires={"web_search_enabled": [True]}),
    _field("tools_web_excerpt_chars", "tools", "int", 2200, "text per page in a search",
           "How much of each page a web search shows the model.", min=200, max=20000, step=100, unit="chars",
           requires={"web_search_enabled": [True]}, advanced=True),
    _field("tools_page_chars", "tools", "int", 6000, "text from a fetched page",
           "fetch_url cuts the page's text to this many characters.", min=500, max=60000, step=500, unit="chars",
           requires={"web_search_enabled": [True]}),
    _field("tools_code_timeout", "tools", "int", 30, "code time limit",
           "Seconds run_python may run before it is stopped.", min=1, max=300, unit="s"),
    _field("tools_code_output_chars", "tools", "int", 8000, "code output",
           "run_python's printed output is cut to this many characters.", min=500, max=60000, step=500, unit="chars"),
    _field("tools_read_chars", "tools", "int", 4000, "read_document page",
           "Characters read_document returns per call (the model asks for the next page with an offset).",
           min=500, max=30000, step=500, unit="chars"),
    _field("tools_preread_chars", "tools", "int", 9000, "read whole if smaller than",
           "When you point at \"this document\" and all your documents together are no longer than this, they are read to "
           "the model whole instead of searched. 0 always searches.",
           min=0, max=60000, step=500, unit="chars", advanced=True),

    # --- context (existing settings) ---
    _field("context_enabled", "context", "bool", True, "remember the conversation",
           "Send earlier exchanges along with each question."),
    _field("max_context_entries", "context", "int", 4, "exchanges",
           "Most recent exchanges sent.", min=1, max=20, unit="exchanges", requires={"context_enabled": [True]}),
    _field("max_context_tokens", "context", "int", 3000, "token budget",
           "Cap on the history sent (estimated). Whichever of the two limits runs out first applies.",
           min=500, max=32000, step=250, unit="tokens", requires={"context_enabled": [True]}),
    _field("auto_compact", "context", "bool", False, "fold older exchanges into a summary",
           "Summarize exchanges that fall out of the window instead of dropping them.",
           requires={"context_enabled": [True]}),

    # --- agent (existing settings) ---
    _field("agent_enabled", "agent", "bool", True, "agent",
           "Let the model decide which tools to use. Off answers from a fixed retrieve-then-answer pipeline."),
    _field("permission_mode", "agent", "choice", "ask", "code permission",
           "Whether the agent may run code.",
           choices=_choices(("safe", "safe", "never runs code"), ("ask", "ask first", "shows the code and waits for your OK"),
                            ("bypass", "bypass", "runs immediately")),
           requires={"agent_enabled": [True]}),
    _field("max_agent_steps", "agent", "int", 8, "step limit",
           "Most tool calls in one reply before the agent has to answer.", min=1, max=20, unit="steps",
           requires={"agent_enabled": [True]}),
]

FIELDS_BY_KEY: Dict[str, dict] = {f["key"]: f for f in FIELDS}

# What a retrieval or model setting is built from the config for a given chat is read through these helpers
# (see retrieval.py and llm_config.py), never by indexing the dict by hand, so a missing key is a default, not a crash.


def defaults() -> Dict[str, Any]:
    """Every setting at its default (fresh copies: lists and dicts are never shared)."""
    return {f["key"]: _copy(f["default"]) for f in FIELDS}


def _copy(value):
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value


def schema() -> dict:
    """What the settings screen is drawn from."""
    return {"groups": GROUPS, "fields": FIELDS, "tools": list(TOOL_NAMES)}


# --- checking one value ---

class _Bad(ValueError):
    pass


def _number(spec: dict, value, whole: bool):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Bad("must be a number")
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        raise _Bad("must be a number")
    if whole:
        if isinstance(value, float):
            if value != int(value):
                raise _Bad("must be a whole number")
            value = int(value)
    else:
        value = round(float(value), 4)
    low, high = spec.get("min"), spec.get("max")
    if low is not None and value < low:
        raise _Bad(f"must be at least {low}")
    if high is not None and value > high:
        raise _Bad(f"must be at most {high}")
    return value


def _check(spec: dict, value):
    """The cleaned value, or _Bad saying what is wrong with it."""
    kind = spec["type"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise _Bad("must be true or false")
        return value
    if kind == "int":
        return _number(spec, value, True)
    if kind == "float":
        return _number(spec, value, False)
    if kind == "choice":
        allowed = [c["value"] for c in spec["choices"]]
        if value not in allowed:
            raise _Bad("must be one of: " + ", ".join(repr(a) if a == "" else str(a) for a in allowed))
        return value
    if kind in ("str", "text"):
        if not isinstance(value, str):
            raise _Bad("must be text")
        value = value.strip()
        if len(value) > spec.get("max_length", 1000):
            raise _Bad(f"must be at most {spec['max_length']} characters")
        return value
    if kind == "list":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise _Bad("must be a list of text")
        items = []
        for item in value:
            item = item.strip() if "\n" not in item else item.strip("\n")
            if item and item not in items:
                items.append(item)
        if len(items) > spec.get("max_items", 100):
            raise _Bad(f"at most {spec['max_items']} entries")
        if any(len(i) > spec.get("max_item_length", 500) for i in items):
            raise _Bad(f"each entry must be at most {spec['max_item_length']} characters")
        return items
    if kind == "multichoice":
        allowed = [c["value"] for c in spec["choices"]]
        if not isinstance(value, list) or any(v not in allowed for v in value):
            raise _Bad("must be a list of: " + ", ".join(allowed))
        return [v for v in allowed if v in value]      # stable order, no repeats
    if kind == "map":
        allowed = [c["value"] for c in spec["choices"]]
        if not isinstance(value, dict):
            raise _Bad("must be an object")
        for name, choice in value.items():
            if name not in spec["keys"]:
                raise _Bad(f"{name!r} isn't a setting here; use: " + ", ".join(spec["keys"]))
            if choice not in allowed:
                raise _Bad(f"{name}: must be one of: " + ", ".join(allowed))
        return {name: choice for name, choice in value.items() if choice != allowed[0]}   # inherit is just absent
    raise _Bad("unknown type")


def validate(values: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[dict]]:
    """
    Check `values` (a whole config or just the settings being changed) on top of `base`.

    Returns (config, errors): the merged, cleaned config, and a list of {"field", "message"} for everything wrong.
    Keys that aren't settings are ignored, so an older or newer client can still talk to this one.
    """
    merged = {**defaults(), **(base or {})}
    errors: List[dict] = []
    for key, value in values.items():
        spec = FIELDS_BY_KEY.get(key)
        if spec is None:
            continue
        try:
            merged[key] = _check(spec, value)
        except _Bad as e:
            errors.append({"field": key, "message": str(e)})
    errors += _cross_checks(merged)
    return merged, errors


def _cross_checks(config: Dict[str, Any]) -> List[dict]:
    errors = []
    if config["chunk_overlap"] >= config["chunk_size"]:
        errors.append({"field": "chunk_overlap", "message": f"must be smaller than the chunk size ({config['chunk_size']})"})
    if config["retrieval_candidates"] and config["retrieval_candidates"] < config["retrieval_top_k"]:
        errors.append({"field": "retrieval_candidates",
                       "message": f"must be at least the number of passages ({config['retrieval_top_k']}), or 0 for automatic"})
    return errors


def sanitize(values: Dict[str, Any]) -> Dict[str, Any]:
    """
    A usable config from whatever is stored: unknown keys dropped, missing ones defaulted, numbers clamped into range,
    anything else unusable replaced by its default. Never raises.
    """
    config = defaults()
    for key, value in (values.items() if isinstance(values, dict) else ()):
        spec = FIELDS_BY_KEY.get(key)
        if spec is None:
            continue
        try:
            config[key] = _check(spec, value)
        except _Bad:
            if spec["type"] in ("int", "float") and isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and value == value:
                low, high = spec.get("min"), spec.get("max")
                clamped = max(low, value) if low is not None else value
                clamped = min(high, clamped) if high is not None else clamped
                config[key] = int(clamped) if spec["type"] == "int" else round(float(clamped), 4)
            # anything else keeps its default
    if _cross_checks(config):
        # Rather than refuse to run, fall back to the pair that is known to work
        if config["chunk_overlap"] >= config["chunk_size"]:
            config["chunk_overlap"] = min(config["chunk_overlap"], max(0, config["chunk_size"] // 6))
        if config["retrieval_candidates"] and config["retrieval_candidates"] < config["retrieval_top_k"]:
            config["retrieval_candidates"] = 0
    return config


# --- reading a setting, for code that uses them ---

def differs_from_default(config: Dict[str, Any]) -> List[str]:
    """Keys of the settings that aren't at their default."""
    base = defaults()
    return [key for key, value in base.items() if config.get(key, value) != value]


def enabled_tools(config: Dict[str, Any]) -> List[str]:
    """Names of the tools this chat allows (before the permission mode decides whether code may run)."""
    off = set(config.get("tools_disabled") or [])
    if not config.get("web_search_enabled", True):
        off |= {"web_search", "fetch_url"}
    return [name for name in TOOL_NAMES if name not in off]
