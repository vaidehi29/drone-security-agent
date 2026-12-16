"""Thin wrapper around the local Ollama server.

Every caller treats the LLM as optional: `available()` is checked first and each
stage has a deterministic fallback, so the pipeline still runs without Ollama.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from .config import get_settings

log = logging.getLogger(__name__)

_client = None
_models_cache: tuple[float, set[str]] | None = None


def client():
    global _client
    if _client is None:
        import ollama

        _client = ollama.Client(host=get_settings().ollama_host, timeout=180)
    return _client


def installed_models(refresh: bool = False) -> set[str]:
    """Names of models Ollama has pulled ('' set if Ollama is unreachable). Cached 30 s."""
    global _models_cache
    now = time.monotonic()
    if not refresh and _models_cache and now - _models_cache[0] < 30:
        return _models_cache[1]
    names: set[str] = set()
    try:
        resp = client().list()
        for m in resp["models"]:
            name = getattr(m, "model", None) or m.get("name") or m.get("model")
            if name:
                names.add(name)
                if name.endswith(":latest"):
                    names.add(name[: -len(":latest")])
    except Exception as exc:  # connection refused, package missing, ...
        log.debug("Ollama not reachable: %s", exc)
    _models_cache = (now, names)
    return names


def available(model: Optional[str] = None) -> bool:
    names = installed_models()
    if not names:
        return False
    return model is None or model in names


def llm_enabled(override: Optional[bool] = None) -> bool:
    """Resolve whether to use the LLM: explicit override > USE_LLM env > auto-detect."""
    if override is not None:
        return override and available(get_settings().llm_model)
    mode = get_settings().use_llm
    if mode in {"false", "0", "no", "off"}:
        return False
    return available(get_settings().llm_model)


def chat(messages: list[dict], tools: Optional[list] = None, fmt: Any = None,
         model: Optional[str] = None, temperature: float = 0.0, max_tokens: Optional[int] = None):
    options: dict[str, Any] = {"temperature": temperature}
    if max_tokens:
        options["num_predict"] = max_tokens
    kwargs: dict[str, Any] = {"model": model or get_settings().llm_model, "messages": messages,
                              "options": options}
    if tools:
        kwargs["tools"] = tools
    if fmt is not None:
        kwargs["format"] = fmt
    return client().chat(**kwargs)["message"]


def embed(texts: list[str], model: Optional[str] = None) -> list[list[float]]:
    resp = client().embed(model=model or get_settings().embed_model, input=texts)
    return [list(v) for v in resp["embeddings"]]
