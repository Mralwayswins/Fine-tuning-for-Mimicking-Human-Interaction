"""
llm_config.py - LLM provider configuration for the Minato agent.

Replaces the previous hardcoded Ollama setup. The agent now talks to any
OpenAI-compatible /chat/completions endpoint, selected entirely by environment
variables so no source edits are needed to switch providers.

Environment variables (all optional):
    MINATO_BASE_URL     API root, usually ending in /v1
    MINATO_API_KEY      bearer token for the endpoint
    MINATO_MODEL        model name to request
    MINATO_MAX_TOKENS   cap on reply length                (default 1024)
    MINATO_TEMPERATURE  sampling temperature               (default 0.7)
    MINATO_TIMEOUT      per-request timeout, seconds       (default 120)
    MINATO_MAX_RETRIES  SDK-level retries on 429/5xx       (default 2)

    MINATO_FALLBACK     auto | off | <base_url>  (default auto)
                        auto  = probe well-known local ports and use the first
                                OpenAI-compatible server that answers
                        off   = disable fallback entirely
                        <url> = use this endpoint as the fallback
    MINATO_FALLBACK_API_KEY    defaults to "ollama" for local servers
    MINATO_FALLBACK_MODEL      defaults to llama3.1:8b

    MINATO_VERBOSE      set to 1 to print provider/fallback diagnostics
    MINATO_LOG          path to a file that receives the same diagnostics
                        (the TUI streams to stdout, so logs want somewhere else)

A local .env file next to this script is loaded automatically if present.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field, replace
from typing import Optional

try:  # optional, degrades gracefully
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except Exception:  # pragma: no cover - dotenv is a convenience, not a requirement
    pass


# Ports commonly used by local OpenAI-compatible servers. Ollama's /v1 shim,
# LM Studio, llama.cpp's server, vLLM and text-generation-webui are all covered.
LOCAL_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("http://127.0.0.1:11434/v1", "ollama"),
    ("http://127.0.0.1:1234/v1", "lmstudio"),
    ("http://127.0.0.1:8080/v1", "llama.cpp"),
    ("http://127.0.0.1:8000/v1", "vllm"),
)

_PROBE_TIMEOUT = 0.6


class ConfigError(RuntimeError):
    """Raised when the environment describes no usable endpoint."""


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip()
    return v or default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _normalize_base_url(url: str) -> str:
    """Trim trailing slashes and append /v1 when the caller omitted it."""
    url = url.strip().rstrip("/")
    if not url:
        return url
    if url.endswith("/v1"):
        return url
    # Only append /v1 for bare roots; leave explicit paths like /openai/v1 alone.
    if "/v1" in url:
        return url
    return url + "/v1"


def _is_local(url: str) -> bool:
    host = url.split("//", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
    return host in ("127.0.0.1", "localhost", "0.0.0.0", "::1", "[::1]")


def probe_local_server(timeout: float = _PROBE_TIMEOUT) -> Optional[tuple[str, str]]:
    """Return (base_url, label) for the first local OpenAI-compatible server that
    answers, or None. Used only when the primary endpoint cannot be configured."""
    import urllib.error
    import urllib.request

    for url, label in LOCAL_CANDIDATES:
        try:
            with urllib.request.urlopen(url + "/models", timeout=timeout) as resp:
                if resp.status == 200:
                    return url, label
        except (urllib.error.URLError, OSError, ValueError, socket.timeout):
            continue
    return None


@dataclass
class ProviderConfig:
    """One OpenAI-compatible endpoint."""

    base_url: str
    api_key: str
    model: str
    label: str = "primary"
    max_tokens: int = 1024
    temperature: float = 0.7
    timeout: float = 120.0
    max_retries: int = 2

    def __repr__(self) -> str:  # never echo the key
        return (
            f"ProviderConfig(label={self.label!r}, model={self.model!r}, "
            f"base_url={self.base_url!r}, key={'set' if self.api_key else 'unset'})"
        )

    def summary(self) -> str:
        return f"{self.label}: {self.model} @ {self.base_url}"


@dataclass
class AgentConfig:
    primary: ProviderConfig
    fallback: Optional[ProviderConfig] = None
    verbose: bool = False
    log_path: Optional[str] = None

    # Generation / retrieval tuning that no longer has to fit in 8 GB of VRAM.
    history_messages: int = 40
    lore_k: int = 6
    memory_k: int = 6

    def summary(self) -> str:
        lines = [f"  primary  : {self.primary.model} @ {self.primary.base_url}"]
        if self.fallback:
            lines.append(f"  fallback : {self.fallback.model} @ {self.fallback.base_url}")
        else:
            lines.append("  fallback : disabled")
        lines.append(f"  limits   : max_tokens={self.primary.max_tokens} temp={self.primary.temperature}")
        lines.append(f"  context  : history={self.history_messages} lore_k={self.lore_k} memory_k={self.memory_k}")
        return "\n".join(lines)


_NO_ENDPOINT_HELP = """
No API endpoint is configured.

Set one of the following, then re-run:

  PowerShell:
    $env:MINATO_API_KEY  = "sk-..."
    $env:MINATO_BASE_URL = "https://api.deepseek.com/v1"   # or your provider
    $env:MINATO_MODEL    = "deepseek-chat"

  bash:
    export MINATO_API_KEY=sk-...
    export MINATO_BASE_URL=https://api.deepseek.com/v1
    export MINATO_MODEL=deepseek-chat

Or drop those keys into a .env file next to this script.

Common OpenAI-compatible base URLs:
  OpenAI       https://api.openai.com/v1
  DeepSeek     https://api.deepseek.com/v1
  Groq         https://api.groq.com/openai/v1
  Together     https://api.together.xyz/v1
  OpenRouter   https://openrouter.ai/api/v1
  Mistral      https://api.mistral.ai/v1

A locally running Ollama is used automatically as a fallback when reachable
at http://127.0.0.1:11434/v1 (set MINATO_FALLBACK=off to disable).
""".strip()


def load_config(*, require_endpoint: bool = True) -> AgentConfig:
    """Build the agent config from the environment.

    Raises ConfigError when no endpoint can be determined and require_endpoint
    is True, so a misconfigured run fails immediately with instructions rather
    than at the first user turn.
    """
    max_tokens = _env_int("MINATO_MAX_TOKENS", 1024)
    temperature = _env_float("MINATO_TEMPERATURE", 0.7)
    timeout = _env_float("MINATO_TIMEOUT", 120.0)
    max_retries = _env_int("MINATO_MAX_RETRIES", 2)

    base_url = _env("MINATO_BASE_URL")
    if base_url:
        base_url = _normalize_base_url(base_url)
    model = _env("MINATO_MODEL")
    api_key = _env("MINATO_API_KEY") or _env("OPENAI_API_KEY")

    if not base_url and api_key and not api_key.startswith("ollama"):
        # An OPENAI_API_KEY alone is a strong signal of intent.
        base_url = "https://api.openai.com/v1"
    if not base_url and not model:
        base_url = _env("OPENAI_BASE_URL")
        if base_url:
            base_url = _normalize_base_url(base_url)

    fallback: Optional[ProviderConfig] = None
    primary: Optional[ProviderConfig] = None

    if base_url:
        if not api_key:
            if _is_local(base_url):
                api_key = "local"  # local servers ignore the bearer token
            else:
                raise ConfigError(
                    f"MINATO_BASE_URL is set to {base_url!r} but no API key was found.\n"
                    "Set MINATO_API_KEY (or OPENAI_API_KEY)."
                )
        primary = ProviderConfig(
            base_url=base_url,
            api_key=api_key,
            model=model or "gpt-4o-mini",
            label="primary",
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
    else:
        # No explicit endpoint: fall back to a probe so a purely local setup
        # still works with zero configuration.
        found = probe_local_server()
        if found:
            url, label = found
            primary = ProviderConfig(
                base_url=url,
                api_key="local",
                model=model or "llama3.1:8b",
                label=f"local ({label})",
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                max_retries=max_retries,
            )
        elif require_endpoint:
            raise ConfigError(_NO_ENDPOINT_HELP)

    # Resolve the fallback endpoint.
    fb_raw = _env("MINATO_FALLBACK", "auto")
    if primary and fb_raw and fb_raw.lower() != "off":
        if fb_raw.lower() == "auto":
            # Never fall back to the same server we are already using.
            for url, label in LOCAL_CANDIDATES:
                if primary.base_url.rstrip("/") != url.rstrip("/"):
                    fb = probe_local_server()
                    if fb and fb[0].rstrip("/") != primary.base_url.rstrip("/"):
                        fallback = ProviderConfig(
                            base_url=fb[0],
                            api_key=_env("MINATO_FALLBACK_API_KEY", "ollama") or "ollama",
                            model=_env("MINATO_FALLBACK_MODEL", "llama3.1:8b") or "llama3.1:8b",
                            label=f"fallback ({fb[1]})",
                            max_tokens=max_tokens,
                            temperature=temperature,
                            timeout=timeout,
                            max_retries=1,
                        )
                    break
        else:
            fb_url = _normalize_base_url(fb_raw)
            fallback = ProviderConfig(
                base_url=fb_url,
                api_key=_env("MINATO_FALLBACK_API_KEY") or ("local" if _is_local(fb_url) else api_key or ""),
                model=_env("MINATO_FALLBACK_MODEL", "llama3.1:8b") or "llama3.1:8b",
                label="fallback",
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                max_retries=1,
            )

    if primary is None and fallback is None:
        if require_endpoint:
            raise ConfigError(_NO_ENDPOINT_HELP)
        # Callers that tolerate a missing endpoint still need a placeholder.
        primary = ProviderConfig(
            base_url="", api_key="", model="", label="unconfigured",
            max_tokens=max_tokens, temperature=temperature, timeout=timeout,
        )

    cfg = AgentConfig(
        primary=primary,  # type: ignore[arg-type]
        fallback=fallback,
        verbose=_env_bool("MINATO_VERBOSE"),
        log_path=_env("MINATO_LOG"),
        history_messages=_env_int("MINATO_HISTORY_MESSAGES", 40),
        lore_k=_env_int("MINATO_LORE_K", 6),
        memory_k=_env_int("MINATO_MEMORY_K", 6),
    )
    return cfg
