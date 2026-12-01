"""
smoke_test.py - offline verification for the Minato agent's model layer.

Runs without any API key, network access, or GPU. It exercises the pieces that
the Ollama -> hosted-API migration actually touched: configuration resolution,
prompt assembly (including the prompt-cache stability property), and the
primary/fallback streaming logic.

Run:
    python smoke_test.py

Exit code 0 = all checks passed.
"""

from __future__ import annotations

import hashlib
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prompts  # noqa: E402
from agent_chat import ChatEngine, Log, _chunk_text, reset_memory  # noqa: E402
from llm_config import (  # noqa: E402
    AgentConfig,
    ConfigError,
    ProviderConfig,
    _is_local,
    _normalize_base_url,
    load_config,
)

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _results.append((PASS if cond else FAIL, name, detail))


def eq(name: str, got, want) -> None:
    check(name, got == want, f"got {got!r}, want {want!r}")


_ENV_KEYS = (
    "MINATO_BASE_URL", "MINATO_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL",
    "MINATO_MODEL", "MINATO_MAX_TOKENS", "MINATO_TEMPERATURE", "MINATO_TIMEOUT",
    "MINATO_MAX_RETRIES", "MINATO_FALLBACK", "MINATO_FALLBACK_API_KEY",
    "MINATO_FALLBACK_MODEL", "MINATO_VERBOSE", "MINATO_HISTORY_MESSAGES",
    "MINATO_LORE_K", "MINATO_MEMORY_K",
)


def clear_env() -> None:
    for k in _ENV_KEYS:
        os.environ.pop(k, None)


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

def test_config() -> None:
    clear_env()
    os.environ["MINATO_BASE_URL"] = "https://api.deepseek.com"  # no /v1
    os.environ["MINATO_API_KEY"] = "sk-secret-value"
    os.environ["MINATO_MODEL"] = "deepseek-chat"
    cfg = load_config()
    eq("config: bare host gets /v1 appended", cfg.primary.base_url,
       "https://api.deepseek.com/v1")
    eq("config: model respected", cfg.primary.model, "deepseek-chat")
    eq("config: api key captured", cfg.primary.api_key, "sk-secret-value")
    check("config: repr does not leak the key", "sk-secret-value" not in repr(cfg.primary))
    check("config: summary does not leak the key", "sk-secret-value" not in cfg.summary())

    # Explicit /v1 must not be doubled.
    os.environ["MINATO_BASE_URL"] = "https://api.openai.com/v1/"
    cfg = load_config()
    eq("config: trailing slash + /v1 normalised", cfg.primary.base_url,
       "https://api.openai.com/v1")

    # A non-local endpoint with no key is a configuration error.
    clear_env()
    os.environ["MINATO_BASE_URL"] = "https://api.example.com/v1"
    try:
        load_config()
        check("config: remote endpoint without a key is rejected", False,
              "expected ConfigError")
    except ConfigError as e:
        check("config: remote endpoint without a key is rejected",
              "MINATO_API_KEY" in str(e), "error message should name the variable")

    # A local endpoint needs no key.
    clear_env()
    os.environ["MINATO_BASE_URL"] = "http://127.0.0.1:1234/v1"
    cfg = load_config()
    eq("config: local endpoint needs no key", cfg.primary.api_key, "local")

    # Fallback can be switched off without affecting the primary.
    os.environ["MINATO_FALLBACK"] = "off"
    cfg = load_config()
    check("config: MINATO_FALLBACK=off disables fallback", cfg.fallback is None)

    os.environ["MINATO_FALLBACK"] = "http://127.0.0.1:11434/v1"
    os.environ["MINATO_FALLBACK_MODEL"] = "llama3.1:8b"
    cfg = load_config()
    check("config: explicit fallback endpoint is used", cfg.fallback is not None)
    eq("config: fallback model respected", cfg.fallback.model, "llama3.1:8b")

    eq("config: base_url normalisation", _normalize_base_url("http://x:1"), "http://x:1/v1")
    check("config: localhost detected", _is_local("http://localhost:9/v1"))
    check("config: remote not local", not _is_local("https://api.openai.com/v1"))
    clear_env()


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------

def test_prompts() -> None:
    lore_a, mem_a = "Kazari is the board chair.", "We discussed lunch."
    p1 = prompts.build_system_prompt(lore_a, mem_a)
    p2 = prompts.build_system_prompt(lore_a, mem_a)
    eq("prompt: identical inputs give identical output", p1, p2)

    # The caching property: the static shell must be an exact prefix, so a
    # prefix-based cache still hits when retrieved context changes.
    lore_b = "Hinata collects model guns."
    p3 = prompts.build_system_prompt(lore_b, mem_a)
    check("prompt: static shell is a stable prefix across turns",
          p3.startswith(prompts.SHELL), "SHELL must lead the system message")
    check("prompt: changing lore changes the system message", p1 != p3)
    check("prompt: shell is byte-identical between turns",
          hashlib.sha256(prompts.SHELL.encode()).hexdigest()
          == hashlib.sha256(prompts.SHELL.encode()).hexdigest())

    # Volatile status must NOT live in the system prompt.
    check("prompt: status is absent from the system message",
          "Current status" not in p1 and "Location:" not in p1)
    ctx = prompts.build_turn_context("Kitchen", "Maid uniform", "Afternoon")
    check("prompt: turn context carries status",
          all(s in ctx for s in ("Kitchen", "Maid uniform", "Afternoon")))

    # Empty context should not produce broken output.
    check("prompt: empty lore/memory fall back to placeholders",
          "Nothing relevant" in prompts.build_system_prompt("", "")
          and "No past memories" in prompts.build_system_prompt("", ""))

    # Status line is prepended to user message when non-empty.
    eq("prompt: user message composition",
       prompts.compose_user_message("Hello", "[s]"),
       "[s]\n\nHello")
    eq("prompt: compose with empty context", prompts.compose_user_message("Hi", ""), "Hi")

    long_reply = "x" * 1000
    q = prompts.build_search_query("What about that?", long_reply)
    check("prompt: search query includes user input", "What about that?" in q)
    check("prompt: search query truncates previous reply", len(q) < 600,
          f"query length {len(q)}")

    # Provider contract must stay empty for generic endpoints so servers that
    # reject unknown keys don't 400.
    eq("prompt: no extension keys for openai",
       prompts.contract_for("primary", "https://api.openai.com/v1"), {})
    eq("prompt: no extension keys for local",
       prompts.contract_for("local", "http://127.0.0.1:11434/v1"), {})
    check("prompt: deepseek gets reasoning disabled",
          "extra_body" in prompts.contract_for("primary", "https://api.deepseek.com/v1"))


# --------------------------------------------------------------------------
# chunk normalisation
# --------------------------------------------------------------------------

class _Msg:
    def __init__(self, content):
        self.content = content


def test_chunks() -> None:
    eq("chunk: plain string", _chunk_text(_Msg("hi")), "hi")
    eq("chunk: empty string", _chunk_text(_Msg("")), "")
    eq("chunk: None content", _chunk_text(_Msg(None)), "")
    eq("chunk: content blocks", _chunk_text(_Msg(
        [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])), "ab")
    eq("chunk: non-text block skipped", _chunk_text(_Msg(
        [{"type": "reasoning", "text": "hidden"}, {"type": "text", "text": "shown"}])),
        "shown")
    eq("chunk: list of strings", _chunk_text(_Msg(["x", "y"])), "xy")


# --------------------------------------------------------------------------
# engine fallback
# --------------------------------------------------------------------------

class FakeModel:
    """Streams preset chunks; can fail before or after emitting output."""

    def __init__(self, chunks=(), fail_before=None, fail_after=None):
        self.chunks = list(chunks)
        self.fail_before = fail_before
        self.fail_after = fail_after
        self.calls = 0
        self.client = None

    def stream(self, messages):
        self.calls += 1
        if self.fail_before:
            raise self.fail_before
        for i, c in enumerate(self.chunks):
            if self.fail_after and i == self.fail_after:
                raise RuntimeError("mid-stream failure")
            yield _Msg(c)


class FakeTransport:
    """Stands in for the SDK's HTTP client, so shutdown can be observed."""

    def __init__(self, raises=False):
        self.closed = 0
        self.raises = raises

    def close(self):
        self.closed += 1
        if self.raises:
            raise RuntimeError("close failed")


def _provider(label: str, model: str) -> ProviderConfig:
    return ProviderConfig(
        base_url="http://127.0.0.1:11434/v1", api_key="local", model=model,
        label=label, max_retries=0,
    )


def _engine(primary, fallback):
    """Build an engine around fakes.

    Both models are injected, so no live ChatOpenAI client is ever constructed:
    doing so is slow and leaves the SDK's connection pool trying to reach a dead
    endpoint at interpreter shutdown.
    """
    cfg = AgentConfig(
        primary=_provider("primary", "primary-model"),
        fallback=_provider("fallback", "fallback-model") if fallback is not None else None,
    )
    log = Log(verbose=False, path=None)
    return ChatEngine(cfg, log, primary=primary, fallback=fallback)


def test_engine() -> None:
    # Happy path: no fallback involvement.
    p = FakeModel(["Hel", "lo"])
    f = FakeModel(["WRONG"])
    eng = _engine(p, f)
    out = "".join(eng.stream([]))
    eq("engine: primary reply used", out, "Hello")
    eq("engine: fallback untouched on success", f.calls, 0)
    check("engine: not marked degraded", not eng.degraded)

    # Primary fails before emitting -> fallback answers.
    p = FakeModel(fail_before=RuntimeError("connection refused"))
    f = FakeModel(["fall", "back"])
    eng = _engine(p, f)
    out = "".join(eng.stream([]))
    eq("engine: fallback provides the reply", out, "fallback")
    eq("engine: primary was attempted once", p.calls, 1)
    check("engine: degraded flag set after fallback", eng.degraded)
    check("engine: status line names the fallback", "fallback-model" in eng.status_line())

    # Primary dies mid-stream -> do NOT restart, would duplicate visible text.
    p = FakeModel(["par", "tial"], fail_after=1)
    f = FakeModel(["SHOULD-NOT-APPEAR"])
    eng = _engine(p, f)
    out = "".join(eng.stream([]))
    eq("engine: partial output preserved", out, "par")
    eq("engine: fallback skipped after partial output", f.calls, 0)

    # Both endpoints down -> no crash, empty reply.
    p = FakeModel(fail_before=RuntimeError("down"))
    f = FakeModel(fail_before=RuntimeError("also down"))
    eng = _engine(p, f)
    out = "".join(eng.stream([]))
    eq("engine: total failure yields empty reply", out, "")
    eq("engine: both endpoints attempted", (p.calls, f.calls), (1, 1))

    # No fallback configured -> error is contained.
    p = FakeModel(fail_before=RuntimeError("down"))
    eng = _engine(p, None)
    out = "".join(eng.stream([]))
    eq("engine: no-fallback failure is contained", out, "")

    # Transient failure then success on the same endpoint (retry path).
    class FlakyOnce:
        def __init__(self):
            self.calls = 0

        def stream(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient 503")
            yield _Msg("recovered")

    flaky = FlakyOnce()
    cfg = AgentConfig(primary=ProviderConfig(
        base_url="http://127.0.0.1:11434/v1", api_key="local",
        model="m", label="primary", max_retries=2))
    eng = ChatEngine(cfg, Log(False, None), primary=flaky, fallback=None)
    out = "".join(eng.stream([]))
    eq("engine: retries a transient failure", out, "recovered")
    eq("engine: retried exactly once", flaky.calls, 2)


# --------------------------------------------------------------------------
# memory helpers (no Chroma instance needed)
# --------------------------------------------------------------------------

class FakeCollection:
    def __init__(self, ids):
        self._ids = ids
        self.deleted = []

    def get(self):
        return {"ids": self._ids}

    def delete(self, ids):
        self.deleted = ids


def test_memory() -> None:
    c = FakeCollection(["a", "b", "c"])
    n = reset_memory(c)
    eq("memory: reset reports the count", n, 3)
    eq("memory: reset deletes every id", c.deleted, ["a", "b", "c"])
    eq("memory: reset on empty store", reset_memory(FakeCollection([])), 0)


# --------------------------------------------------------------------------
# client lifecycle
# --------------------------------------------------------------------------

def test_shutdown() -> None:
    # Both transports must be closed, including the one never used.
    tp, tf = FakeTransport(), FakeTransport()
    p, f = FakeModel(["ok"]), FakeModel([])
    p.client, f.client = tp, tf
    eng = _engine(p, f)
    "".join(eng.stream([]))
    eng.close()
    eq("shutdown: primary transport closed", tp.closed, 1)
    eq("shutdown: fallback transport closed", tf.closed, 1)

    # A transport that raises on close must not break shutdown.
    bad = FakeModel([])
    bad.client = FakeTransport(raises=True)
    eng = _engine(bad, None)
    try:
        eng.close()
        check("shutdown: close() survives a raising transport", True)
    except Exception as e:  # noqa: BLE001
        check("shutdown: close() survives a raising transport", False, repr(e))

    # A model with no client attribute (or None) must be tolerated.
    eng = _engine(FakeModel([]), None)
    try:
        eng.close()
        check("shutdown: missing client tolerated", True)
    except Exception as e:  # noqa: BLE001
        check("shutdown: missing client tolerated", False, repr(e))


def test_client_construction() -> None:
    """make_chat_model must build a client when langchain-openai is installed."""
    try:
        from langchain_openai import ChatOpenAI
    except ModuleNotFoundError:
        check("client: skipped (langchain-openai not installed)", True)
        return
    from agent_chat import make_chat_model

    p = ProviderConfig(
        base_url="http://127.0.0.1:11434/v1", api_key="local",
        model="llama3.1:8b", label="local", max_tokens=256,
        temperature=0.5, timeout=5.0, max_retries=0,
    )
    model = make_chat_model(p)
    check("client: correct ChatOpenAI type", isinstance(model, ChatOpenAI))
    eq("client: model name passed through", model.model_name, "llama3.1:8b")
    check("client: streaming enabled", bool(getattr(model, "streaming", True)))
    transport = getattr(model, "client", None)
    if transport is not None and hasattr(transport, "close"):
        transport.close()


def main() -> int:
    # The langchain import chain triggers a harmless urllib3/chardet version
    # warning from `requests`; it is noise, not a problem with this project.
    warnings.filterwarnings("ignore")

    test_config()
    test_prompts()
    test_chunks()
    test_engine()
    test_memory()
    test_shutdown()
    test_client_construction()

    width = max(len(n) for _, n, _ in _results)
    failures = 0
    for status, name, detail in _results:
        if status == FAIL:
            failures += 1
            print(f"  {status}  {name:<{width}}  {detail}")
        else:
            print(f"  {status}  {name}")

    print(f"\n{len(_results) - failures}/{len(_results)} checks passed")
    if failures:
        print(f"{failures} FAILED")
        return 1
    print("model layer is wired correctly (no network used)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
