"""
LLM Configuration Module

This module provides centralized LLM initialization across three providers:
- OpenAI, if OPENAI_API_KEY is set in .env
- Anthropic (Claude), if ANTHROPIC_API_KEY is set in .env
- Otherwise (or by choice), local Ollama

Which provider answers is LLM_PROVIDER in .env (openai | anthropic | ollama).
When that's unset - or names a provider with no key - the first of OpenAI,
Anthropic that has a key wins, and with no key at all it's Ollama. Keys and
the choice are read at call time, so changing them applies without a restart.
"""

import logging
import os
import re

from dotenv import find_dotenv, load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

# Load environment variables from .env file
load_dotenv()

log = logging.getLogger(__name__)

_PROVIDER_ENV = "LLM_PROVIDER"

# Order matters: it's the precedence when no provider is chosen explicitly.
CLOUD_PROVIDERS = {
    "openai": {
        "label": "OpenAI",
        "key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
    },
    "anthropic": {
        "label": "Claude",
        "key_env": "ANTHROPIC_API_KEY",
        "model_env": "ANTHROPIC_MODEL",
        "default_model": "claude-haiku-5-5",
    },
}
ALL_PROVIDERS = tuple(CLOUD_PROVIDERS) + ("ollama",)

# Without it a small model at temperature 0 gets stuck: llama3.2 listing names from a document repeated the same few
# lines until its output limit, and with it didn't. repetition.py catches what still slips through.
OLLAMA_REPEAT_PENALTY = 1.1


def _env_file_path() -> str:
    """Path to the .env file, creating one alongside it if none exists yet."""
    path = find_dotenv(usecwd=True)
    return path or os.path.join(os.path.dirname(__file__), "..", ".env")


def _sets(name: str):
    """Matches a .env line that sets NAME, however it is written: NAME=x, NAME = x, export NAME=x."""
    return re.compile(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=")


def _write_env_value(name: str, value: str) -> None:
    """Set NAME=value in .env (in place of whichever lines set it now) and in this process."""
    if re.search(r"[\r\n\0]", value):
        raise ValueError("a setting can't contain a line break")
    path = _env_file_path()
    lines = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()

    existing = [i for i, line in enumerate(lines) if _sets(name).match(line)]
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    # The last line that sets a name is the one that counts, so any others would only mislead
    lines[existing[0] if existing else len(lines):(existing[0] + 1) if existing else len(lines)] = [f"{name}={value}\n"]
    lines = [line for i, line in enumerate(lines) if i not in existing[1:]]

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    os.environ[name] = value


def _remove_env_value(name: str) -> None:
    """Remove NAME from .env and from this process."""
    path = _env_file_path()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        lines = [line for line in lines if not _sets(name).match(line)]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    os.environ.pop(name, None)


def _check_provider(provider: str, allow_ollama: bool = False) -> None:
    if provider not in CLOUD_PROVIDERS and not (allow_ollama and provider == "ollama"):
        raise ValueError(f"unknown provider: {provider!r}")


def _key_for(provider: str) -> str | None:
    return os.getenv(CLOUD_PROVIDERS[provider]["key_env"]) or None


def get_active_provider() -> str:
    """The provider that will answer: 'openai', 'anthropic' or 'ollama'."""
    chosen = (os.getenv(_PROVIDER_ENV) or "").strip().lower()
    if chosen == "ollama":
        return "ollama"
    if chosen in CLOUD_PROVIDERS and _key_for(chosen):
        return chosen
    for provider in CLOUD_PROVIDERS:
        if _key_for(provider):
            return provider
    return "ollama"


def _mask(key: str) -> str:
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}{'*' * (len(key) - 8)}{key[-4:]}"


def get_masked_api_key(provider: str | None = None) -> str | None:
    """A provider's key masked for display (default: the active one), or None if unset."""
    provider = provider or get_active_provider()
    if provider not in CLOUD_PROVIDERS:
        return None
    key = _key_for(provider)
    return _mask(key) if key else None


def set_api_key(api_key: str, provider: str = "openai") -> None:
    """Persist a provider's key to .env and make that provider the active one."""
    _check_provider(provider)
    _write_env_value(CLOUD_PROVIDERS[provider]["key_env"], api_key)
    _write_env_value(_PROVIDER_ENV, provider)


def clear_api_key(provider: str | None = None) -> None:
    """
    Remove a provider's key from .env (default: the active provider's). If it
    was the chosen provider, the choice is dropped too, so the next provider
    with a key - or Ollama - takes over immediately.
    """
    provider = provider or get_active_provider()
    if provider == "ollama":
        return
    _check_provider(provider)
    _remove_env_value(CLOUD_PROVIDERS[provider]["key_env"])
    if (os.getenv(_PROVIDER_ENV) or "").strip().lower() == provider:
        _remove_env_value(_PROVIDER_ENV)


def set_active_provider(provider: str) -> None:
    """
    Choose which provider answers. Ollama is always available; a cloud
    provider needs its key saved first.

    Raises:
        ValueError: if the provider is unknown or has no key
    """
    _check_provider(provider, allow_ollama=True)
    if provider != "ollama" and not _key_for(provider):
        raise ValueError(f"add your {CLOUD_PROVIDERS[provider]['label']} API key first")
    _write_env_value(_PROVIDER_ENV, provider)


def get_providers_status() -> dict:
    """Per-provider key state and model, for the settings screen (Ollama needs no key)."""
    status = {}
    for provider, info in CLOUD_PROVIDERS.items():
        key = _key_for(provider)
        status[provider] = {
            "label": info["label"],
            "has_key": key is not None,
            "masked_key": _mask(key) if key else None,
            "model": os.getenv(info["model_env"], info["default_model"]),
        }
    status["ollama"] = {
        "label": "Ollama",
        "has_key": False,
        "masked_key": None,
        "model": os.getenv("OLLAMA_MODEL", "llama3.2:latest"),
    }
    return status


def _ollama_url() -> str:
    host = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").strip()
    return host if host.startswith("http") else f"http://{host}"


def list_ollama_models() -> list | None:
    """
    The chat models installed in Ollama, [{"name", "size_gb"}] smallest first,
    or None if Ollama can't be reached. Embedding models are left out: they
    can't answer questions, and this app uses one of them for search.
    """
    import httpx
    try:
        response = httpx.get(f"{_ollama_url()}/api/tags", timeout=3)
        response.raise_for_status()
        installed = response.json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return None
    models = [
        {"name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 1)}
        for m in installed if "embed" not in m["name"].lower()
    ]
    return sorted(models, key=lambda m: m["size_gb"])


def set_ollama_model(name: str) -> None:
    """
    Choose which installed Ollama model answers (saved as OLLAMA_MODEL in .env).

    Raises:
        ValueError: if Ollama is unreachable or the model isn't installed
    """
    models = list_ollama_models()
    if models is None:
        raise ValueError("can't reach Ollama. press run ollama on the ai provider screen first")
    if name not in {m["name"] for m in models}:
        raise ValueError(f"{name!r} isn't installed in Ollama. run: ollama pull {name}")
    _write_env_value("OLLAMA_MODEL", name)


_FALLBACK_ENV = "LLM_FALLBACK"


def fallback_provider() -> str | None:
    """
    The provider to answer with when the chosen one fails, or None. Off unless LLM_FALLBACK names one in
    .env: switching providers sends the conversation and the documents' text to a different company's
    servers (or, from a cloud provider, back to this machine), which is the user's decision to make.
    It must differ from the active provider and be usable: a cloud provider needs its key.
    """
    chosen = (os.getenv(_FALLBACK_ENV) or "").strip().lower()
    if chosen == get_active_provider():
        return None
    if chosen == "ollama" or (chosen in CLOUD_PROVIDERS and _key_for(chosen)):
        return chosen
    return None


def provider_label(provider: str | None = None) -> str:
    """How a provider is named to the user: 'OpenAI', 'Claude' or 'Ollama'."""
    provider = provider or get_active_provider()
    return CLOUD_PROVIDERS[provider]["label"] if provider in CLOUD_PROVIDERS else "Ollama"


def get_llm(temperature: float = 0, streaming: bool = True, provider: str | None = None, model: str | None = None,
            top_p: float | None = None, seed: int | None = None, stop: list | None = None,
            max_tokens: int | None = None, **kwargs) -> BaseChatModel:
    """
    Get an LLM instance for the active provider (see get_active_provider).

    Args:
        temperature: Model temperature (0-2, default 0). Not sent to Claude,
            whose current models don't accept it.
        streaming: Whether to enable streaming responses (default True)
        provider: Answer with this provider instead of the active one (used for the fallback)
        model: Use this model name instead of the provider's configured one
        top_p: Nucleus sampling, when below 1. Not sent to Claude.
        seed: Fix the sampling seed. OpenAI and Ollama only.
        stop: Stop sequences. OpenAI and Ollama only.
        max_tokens: A reply-length cap chosen by the user. Sent to every provider; without it
            OpenAI uses its own default and the others use num_predict.
        **kwargs: Additional model-specific parameters. num_predict is the
            output-token cap (Ollama's name; Claude's max_tokens); num_ctx is
            Ollama-only and ignored elsewhere.

    Returns:
        Initialized LLM instance (ChatOpenAI, ChatAnthropic or ChatOllama)
    """
    provider = provider or get_active_provider()
    sampling = {}
    if top_p is not None and top_p < 1:
        sampling["top_p"] = top_p

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        info = CLOUD_PROVIDERS["openai"]
        model_name = model or os.getenv(info["model_env"], info["default_model"])

        log.debug("model: OpenAI %s", model_name)

        # Filter out Ollama-specific parameters that OpenAI doesn't support
        openai_kwargs = {k: v for k, v in kwargs.items()
                        if k not in ['num_predict', 'num_ctx']}
        if seed is not None:
            openai_kwargs["seed"] = seed
        if stop:
            openai_kwargs["stop"] = list(stop)
        if max_tokens:
            openai_kwargs["max_tokens"] = max_tokens

        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            streaming=streaming,
            api_key=_key_for("openai"),
            **sampling,
            **openai_kwargs
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        info = CLOUD_PROVIDERS["anthropic"]
        model_name = model or os.getenv(info["model_env"], info["default_model"])

        log.debug("model: Anthropic %s", model_name)

        anthropic_kwargs = {k: v for k, v in kwargs.items()
                            if k not in ['num_predict', 'num_ctx']}
        # Claude requires an explicit output cap
        anthropic_kwargs["max_tokens"] = max_tokens or kwargs.get("num_predict", 2000)

        # Newer Claude models reject temperature, top_p, seed and stop sequences outright (400 "... is deprecated for this
        # model"), so none of them is ever sent
        return ChatAnthropic(
            model=model_name,
            streaming=streaming,
            api_key=_key_for("anthropic"),
            **anthropic_kwargs
        )

    # Local Ollama
    from langchain_ollama import ChatOllama

    model_name = model or os.getenv("OLLAMA_MODEL", "llama3.2:latest")

    log.debug("model: Ollama %s", model_name)

    # Map common kwargs to Ollama-specific parameters
    ollama_kwargs = {**sampling, "repeat_penalty": OLLAMA_REPEAT_PENALTY}
    if 'num_predict' in kwargs:
        ollama_kwargs['num_predict'] = kwargs['num_predict']
    if max_tokens:
        ollama_kwargs['num_predict'] = max_tokens
    if 'num_ctx' in kwargs:
        ollama_kwargs['num_ctx'] = kwargs['num_ctx']
    if seed is not None:
        ollama_kwargs["seed"] = seed
    if stop:
        ollama_kwargs["stop"] = list(stop)

    return ChatOllama(
        model=model_name,
        temperature=temperature,
        streaming=streaming,
        **ollama_kwargs
    )


def get_model_info() -> dict:
    """
    Get information about the currently configured LLM.

    Returns:
        Dictionary with the active provider's name, model, location and id
    """
    provider = get_active_provider()
    if provider in CLOUD_PROVIDERS:
        info = CLOUD_PROVIDERS[provider]
        return {
            "provider": info["label"],
            "provider_id": provider,
            "model": os.getenv(info["model_env"], info["default_model"]),
            "location": "cloud",
        }
    return {
        "provider": "Ollama",
        "provider_id": "ollama",
        "model": os.getenv("OLLAMA_MODEL", "llama3.2:latest"),
        "location": "local",
    }
