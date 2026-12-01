"""
agent_chat.py - Minato's agentic chat loop.

Architecture (unchanged from the original except for the model layer):

  * Lore retrieval  - Chroma collection built from knowledge_base/*.md, filtered
                      by the active route so mutually exclusive storylines never
                      contradict each other.
  * Persistent      - a second Chroma collection holds every past exchange, so
    memory            history older than the short-term window is still
                      retrievable forever.
  * Model           - a hosted OpenAI-compatible endpoint (was: local Ollama).
                      If the primary endpoint fails before producing any output,
                      the turn is silently retried on a fallback endpoint
                      (typically a local Ollama) so the agent keeps working.

Run:
    python agent_chat.py                  # interactive
    python agent_chat.py --show-config    # what endpoint am I actually using?
    python agent_chat.py --reset-memory   # wipe the persistent chat memory
    python agent_chat.py --quiet          # suppress status lines

Configuration is entirely environment-driven; see llm_config.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import uuid
import warnings

from typing import TYPE_CHECKING, Any, Iterator, Optional

import prompts
from llm_config import AgentConfig, ConfigError, ProviderConfig, load_config

if TYPE_CHECKING:  # typing only; the real imports are deferred (see below)
    from langchain_chroma import Chroma
    from langchain_core.messages import BaseMessage
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore")  # langchain/huggingface deprecation noise

# LangChain, Chroma and torch take ~18 s to import. They are pulled in lazily by
# the functions that need them so that --show-config and --reset-memory (and the
# offline smoke test) stay fast.

DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
STATUS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "status.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHAT_COLLECTION = "chat_history"

VALID_ROUTES = ("common", "kazari", "yuzu", "hinata")


def _import_chat_openai():
    from langchain_openai import ChatOpenAI as _ChatOpenAI

    return _ChatOpenAI


def _import_messages():
    from langchain_core.messages import AIMessage as _AI
    from langchain_core.messages import HumanMessage as _Human
    from langchain_core.messages import SystemMessage as _System

    return _AI, _Human, _System


def _import_chroma():
    from langchain_chroma import Chroma as _Chroma

    return _Chroma


# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------

class Log:
    """Diagnostics. stdout is reserved for the chat stream, so errors that the
    user must see go to stderr and optionally to a log file."""

    def __init__(self, verbose: bool = False, path: str | None = None):
        self.verbose = verbose
        self.path = path
        self._fh = None
        if path:
            try:
                self._fh = open(path, "a", encoding="utf-8")
            except OSError as e:
                print(f"[log] cannot open {path}: {e}", file=sys.stderr)

    def _write(self, tag: str, msg: str, stream) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] [{tag}] {msg}"
        print(line, file=stream, flush=True)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()

    def info(self, msg: str) -> None:
        if self.verbose:
            self._write("info", msg, sys.stderr)

    def warn(self, msg: str) -> None:
        self._write("warn", msg, sys.stderr)

    def error(self, msg: str) -> None:
        self._write("error", msg, sys.stderr)

    def note(self, msg: str) -> None:
        """User-facing chatter that is not part of the chat transcript."""
        if self.verbose:
            self._write("minato", msg, sys.stderr)

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


# --------------------------------------------------------------------------
# model layer
# --------------------------------------------------------------------------

class ModelUnavailable(RuntimeError):
    pass


def make_chat_model(p: ProviderConfig) -> "ChatOpenAI":
    """Instantiate a streaming chat client for one OpenAI-compatible endpoint."""
    ChatOpenAI = _import_chat_openai()
    kwargs: dict = {
        "model": p.model,
        "api_key": p.api_key,
        "base_url": p.base_url,
        "temperature": p.temperature,
        "max_tokens": p.max_tokens,
        "timeout": p.timeout,
        "max_retries": p.max_retries,
        "streaming": True,
    }
    kwargs.update(prompts.contract_for(p.label, p.base_url))
    return ChatOpenAI(**kwargs)


class ChatEngine:
    """Streams replies from the primary endpoint, degrading to the fallback.

    A fallback only happens while zero chunks have been emitted. Once the user
    can see partial output, restarting the turn on another model would duplicate
    text, so the error is surfaced instead.
    """

    def __init__(self, cfg: AgentConfig, log: Log, primary=None, fallback=None):
        self.cfg = cfg
        self.log = log
        # The model objects are injectable so the fallback logic can be tested
        # against fakes without a live endpoint.
        self.primary = primary if primary is not None else make_chat_model(cfg.primary)
        if fallback is not None:
            self.fallback = fallback
        else:
            self.fallback = make_chat_model(cfg.fallback) if cfg.fallback else None
        self.active_label = cfg.primary.label
        self.degraded = False
        self.turns = 0
        self._emitted = False

    def stream(self, messages: list):
        """Yield text chunks. Returns normally on success."""
        self.turns += 1
        try:
            yield from self._stream_one(self.primary, self.cfg.primary, messages, is_fallback=False)
            return
        except Exception as e:  # noqa: BLE001 - any transport/provider error is fair game
            if self._emitted:
                self.log.error(f"stream interrupted after partial output: {type(e).__name__}: {e}")
                return
            self.log.warn(
                f"{self.cfg.primary.model} failed before any output "
                f"({type(e).__name__}: {self._short(e)})"
            )

        if not self.fallback:
            self.log.error("no fallback endpoint configured; turn failed")
            return

        self.log.warn(f"retrying on fallback: {self.cfg.fallback.model}")
        try:
            yield from self._stream_one(self.fallback, self.cfg.fallback, messages, is_fallback=True)
        except Exception as e:  # noqa: BLE001
            if self._emitted:
                self.log.error(f"fallback interrupted after partial output: {type(e).__name__}: {e}")
                return
            self.log.error(f"fallback also failed: {type(e).__name__}: {self._short(e)}")

    def _stream_one(self, model, provider: ProviderConfig, messages: list, *, is_fallback: bool):
        self._emitted = False
        delay = 0.5
        attempts = max(1, provider.max_retries + 1)
        for attempt in range(1, attempts + 1):
            try:
                for chunk in model.stream(messages):
                    text = _chunk_text(chunk)
                    if text:
                        self._emitted = True
                        yield text
                if is_fallback:
                    self.degraded = True
                return
            except Exception:
                if self._emitted or attempt >= attempts:
                    raise
                self.log.info(
                    f"attempt {attempt}/{attempts} on {provider.model} failed; "
                    f"retrying in {delay:.1f}s"
                )
                time.sleep(delay)
                delay *= 2

    @staticmethod
    def _short(e: Exception, limit: int = 200) -> str:
        s = str(e).replace("\n", " ").strip()
        return s[:limit] + ("..." if len(s) > limit else "")

    def close(self) -> None:
        """Release the underlying HTTP transports.

        Without this, the OpenAI SDK's connection pools and retry machinery can
        keep the interpreter alive (and emit connection noise) after the chat
        loop has already finished.
        """
        for model in (self.primary, self.fallback):
            transport = getattr(model, "client", None)
            if transport is None:
                continue
            for attr in ("close", "aclose"):
                fn = getattr(transport, attr, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:  # noqa: BLE001 - shutdown must never raise
                        pass
                    break

    def status_line(self) -> str:
        if self.degraded and self.cfg.fallback:
            return f"{self.cfg.fallback.model} (fallback)"
        return self.cfg.primary.model


def _chunk_text(chunk) -> str:
    """Normalise a streamed chunk to plain text.

    `.content` is usually a string, but some providers stream a list of content
    blocks (and reasoning models may interleave non-text blocks), so both shapes
    are handled.
    """
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                if part.get("type") in (None, "text") and isinstance(part.get("text"), str):
                    out.append(part["text"])
        return "".join(out)
    return ""


# --------------------------------------------------------------------------
# state / storage
# --------------------------------------------------------------------------

def load_status(path: str = STATUS_FILE) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (OSError, ValueError) as e:
            print(f"[warn] could not read {os.path.basename(path)}: {e}", file=sys.stderr)
    return {}


def get_route(status: dict) -> str:
    route = status.get("current_route", "common")
    return route if route in VALID_ROUTES else "common"


def make_embeddings() -> "HuggingFaceEmbeddings":
    """Embeddings stay local and on CPU: no API cost, and the model is small.

    The cache location is resolved rather than hardcoded, in this order:
      1. HF_HOME if already set (respect the user's existing cache)
      2. MINATO_HF_CACHE, to opt into a project-local cache
      3. the platform default under the user profile

    A project-local cache is deliberately NOT the default: huggingface_hub
    materialises downloads as symlinks, and on Windows that needs Developer
    Mode or elevation. Forcing a fresh cache directory therefore turns a
    working offline install into a hard failure.
    """
    cache = os.environ.get("HF_HOME") or os.environ.get("MINATO_HF_CACHE")
    if cache:
        os.environ["HF_HOME"] = cache
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", cache)
        try:
            os.makedirs(cache, exist_ok=True)
        except OSError as e:
            print(f"[warn] cannot create embedding cache at {cache}: {e}", file=sys.stderr)
    # Fall back to copying instead of symlinking when the platform refuses to
    # create symlinks; without this the model re-download fails on Windows.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

    # Imported lazily so the environment above is in place first.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def open_stores(embeddings, log: Log):
    Chroma = _import_chroma()
    if not os.path.exists(DB_DIR):
        raise SystemExit(
            f"error: {DB_DIR} not found.\nRun build_db.py first to create the lore database."
        )
    lore_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    chat_db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name=CHAT_COLLECTION,
    )
    log.info(f"stores opened at {DB_DIR}")
    return lore_db, chat_db


def reset_memory(chat_db) -> int:
    """Delete every stored exchange. The lore collection is untouched."""
    try:
        existing = chat_db.get()
        ids = existing.get("ids") or []
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"error: could not read chat memory: {e}")
    if ids:
        chat_db.delete(ids=ids)
    return len(ids)


def retrieve_lore(lore_db, query: str, route: str, k: int, log: Log) -> str:
    try:
        docs = lore_db.similarity_search(
            query, k=k, filter={"route": {"$in": ["common", route]}}
        )
    except Exception as e:  # noqa: BLE001
        log.warn(f"lore retrieval failed ({type(e).__name__}: {e}); continuing without it")
        return ""
    log.info(f"lore: {len(docs)} chunks for route={route}")
    return "\n\n".join(d.page_content for d in docs)


def retrieve_memory(chat_db, query: str, route: str, k: int, log: Log) -> str:
    try:
        docs = chat_db.similarity_search(
            query, k=k, filter={"route": {"$in": ["common", route]}}
        )
    except Exception as e:  # noqa: BLE001
        log.warn(f"memory retrieval failed ({type(e).__name__}: {e}); continuing without it")
        return ""
    log.info(f"memory: {len(docs)} exchanges recalled")
    return "\n\n".join(d.page_content for d in docs)


def remember(chat_db, user_input: str, reply: str, route: str, log: Log) -> None:
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f'[{stamp}] User said: "{user_input}" | Minato replied: "{reply}"'
    try:
        chat_db.add_texts(
            texts=[text],
            metadatas=[{"route": route, "timestamp": stamp}],
            ids=[str(uuid.uuid4())],
        )
    except Exception as e:  # noqa: BLE001 - memory is best-effort, never fatal
        log.warn(f"could not persist this exchange to memory: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with Minato.")
    p.add_argument("--show-config", action="store_true",
                   help="print the resolved endpoint configuration and exit")
    p.add_argument("--reset-memory", action="store_true",
                   help="delete all persistent chat memory, then exit")
    p.add_argument("--quiet", action="store_true", help="suppress status output")
    p.add_argument("--verbose", action="store_true", help="force diagnostic output")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    try:
        cfg = load_config()
    except ConfigError as e:
        print(f"\n{e}\n", file=sys.stderr)
        return 2

    if args.verbose:
        cfg.verbose = True
    log = Log(verbose=cfg.verbose and not args.quiet, path=cfg.log_path)

    if args.show_config:
        print("Resolved configuration:")
        print(cfg.summary())
        log.close()
        return 0

    log.note(f"loading embeddings ({EMBEDDING_MODEL}, CPU)")
    embeddings = make_embeddings()
    lore_db, chat_db = open_stores(embeddings, log)

    if args.reset_memory:
        n = reset_memory(chat_db)
        print(f"Cleared {n} stored exchange(s) from chat memory.")
        print("The lore database was not touched.")
        log.close()
        return 0

    engine = ChatEngine(cfg, log)

    print("=" * 58)
    print(f"Minato is ready  ({engine.status_line()})")
    print("Type 'quit' or 'exit' to stop. '/config' shows the endpoint.")
    print("=" * 58 + "\n")

    chat_history: list = []
    last_reply = ""

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.strip().lower() in ("quit", "exit"):
            break
        if not user_input.strip():
            continue
        if user_input.strip() == "/config":
            print(cfg.summary())
            continue

        status = load_status()
        route = get_route(status)

        context = prompts.build_turn_context(
            location=status.get("location", "Unknown"),
            outfit=status.get("current_outfit", "Unknown"),
            time_of_day=status.get("time_of_day", "Unknown"),
        )

        query = prompts.build_search_query(user_input, last_reply)
        lore_text = retrieve_lore(lore_db, query, route, cfg.lore_k, log)
        memory_text = retrieve_memory(chat_db, query, route, cfg.memory_k, log)

        AIMessage, HumanMessage, SystemMessage = _import_messages()
        messages = [
            SystemMessage(content=prompts.build_system_prompt(lore_text, memory_text)),
            *chat_history,
            HumanMessage(content=prompts.compose_user_message(user_input, context)),
        ]

        print()
        reply_parts: list[str] = []
        try:
            for text in engine.stream(messages):
                print(text, end="", flush=True)
                reply_parts.append(text)
        except Exception as e:  # noqa: BLE001
            log.error(f"unexpected failure: {type(e).__name__}: {e}")
        print("\n")

        reply = "".join(reply_parts).strip()
        if not reply:
            log.warn("empty reply from the model; nothing was remembered")
            continue

        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=reply))
        last_reply = reply

        remember(chat_db, user_input, reply, route, log)

        # Older turns are not lost: they live in chat_db and return via retrieval.
        if len(chat_history) > cfg.history_messages:
            chat_history = chat_history[-cfg.history_messages:]
            log.info(f"short-term history trimmed to {cfg.history_messages} messages")

    engine.close()
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
