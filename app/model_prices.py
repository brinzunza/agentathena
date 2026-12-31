"""
What a model costs, so a run can be scored in dollars.

Prices are per million tokens, (input, output), taken from the providers' price lists on the date below. They go out of
date, so they are a starting point: anything the user sets in `_prices.json` (next to the chats) wins, and a model that
isn't listed has no price rather than a guessed one. Local models (Ollama) cost nothing.

Only what a reply's trace reports is priced: the answer model's input and output tokens. Cached-prompt discounts and
the cheaper utility model's calls (rewriting, reranking) aren't in the trace, so a figure here is the answer model's
share, close to the bill for a plain question and a floor for one with many housekeeping calls.
"""

import json
import os
from typing import Dict, Optional, Tuple

import chat_manager

PRICES_AS_OF = "2026-11-03"

BUILT_IN: Dict[str, Tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def _overrides_path() -> str:
    return os.path.join(chat_manager.CHATS_ROOT, "_prices.json")


def overrides() -> Dict[str, Tuple[float, float]]:
    """The prices the user set, {model: (input, output)}; anything unreadable is ignored."""
    try:
        with open(_overrides_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    found = {}
    for model, pair in (data.items() if isinstance(data, dict) else ()):
        try:
            low, high = float(pair["input"]), float(pair["output"])
        except (KeyError, TypeError, ValueError):
            continue
        if low >= 0 and high >= 0:
            found[str(model)] = (low, high)
    return found


def save_overrides(prices: Dict[str, dict]) -> Dict[str, Tuple[float, float]]:
    """Replace the user's prices. Raises ValueError naming the first one that isn't a pair of non-negative numbers."""
    clean = {}
    for model, pair in prices.items():
        try:
            low, high = float(pair["input"]), float(pair["output"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"the price of {model} needs an input and an output number")
        if low < 0 or high < 0:
            raise ValueError(f"the price of {model} can't be negative")
        clean[str(model)] = {"input": low, "output": high}
    os.makedirs(chat_manager.CHATS_ROOT, exist_ok=True)
    chat_manager._write_json_atomic(_overrides_path(), clean)
    return overrides()


def price_of(provider: Optional[str], model: Optional[str]) -> Optional[Tuple[float, float]]:
    """(input, output) dollars per million tokens, or None when this model has no known price."""
    if provider == "ollama":
        return (0.0, 0.0)
    model = (model or "").strip()
    if not model:
        return None
    mine = overrides()
    for table in (mine, BUILT_IN):
        if model in table:
            return table[model]
    # A dated or suffixed name ("claude-haiku-5-5-20260101") is priced as the model it is a version of
    for table in (mine, BUILT_IN):
        for name in sorted(table, key=len, reverse=True):
            if model.startswith(name + "-") or model.startswith(name + ":"):
                return table[name]
    return None


def cost_of(tokens_in: int, tokens_out: int, price: Optional[Tuple[float, float]]) -> Optional[float]:
    """Dollars for these tokens at this price; None when there's no price to work from."""
    if price is None:
        return None
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


def table() -> dict:
    """What the screen shows: the built-in prices, the user's, and when the built-in ones were current."""
    return {"as_of": PRICES_AS_OF, "built_in": {m: {"input": p[0], "output": p[1]} for m, p in BUILT_IN.items()},
            "yours": {m: {"input": p[0], "output": p[1]} for m, p in overrides().items()}}
