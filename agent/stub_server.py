"""
stub_server.py - a minimal OpenAI-compatible /chat/completions server.

Purpose: let the agent be exercised end to end (Chroma retrieval -> prompt
assembly -> streaming -> memory write-back) without spending API credits or
requiring a model to be installed.

It implements just enough of the protocol for langchain-openai:
    GET  /v1/models
    POST /v1/chat/completions   (stream=true and stream=false)

The reply is deliberately derived from the incoming prompt so the test can
assert that retrieved lore actually reached the model.

Usage:
    python stub_server.py --port 8199
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"requests": 0, "last_prompt": ""}


def build_reply(prompt: str) -> str:
    """Echo a short, prompt-derived reply so tests can verify plumbing."""
    saw_lore = "NOTES ON YOUR LIFE" in prompt
    # Pull the first lore-ish sentence out of the system prompt, if present.
    snippet = ""
    m = re.search(r"NOTES ON YOUR LIFE \(background knowledge\) ---\n(.{0,80})", prompt)
    if m:
        snippet = m.group(1).strip().split("\n")[0]
    bits = ["Understood."]
    if saw_lore:
        bits.append("I have my notes.")
    if snippet:
        bits.append(f"First note: {snippet}")
    return " ".join(bits)


class Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 keeps the server single-shot: every response ends at EOF, so no
    # keep-alive or chunked framing can leave the client waiting on a body that
    # never completes.
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # silence the default per-request logging
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list", "data": [
                {"id": "stub-model", "object": "model", "created": 0, "owned_by": "test"}
            ]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json({"error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")
        STATE["requests"] += 1

        # Flatten whatever message shape the client sent.
        parts = []
        for msg in req.get("messages", []):
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        parts.append(p["text"])
        prompt = "\n".join(parts)
        STATE["last_prompt"] = prompt
        reply = build_reply(prompt)
        model = req.get("model", "stub-model")
        created = int(time.time())

        if not req.get("stream"):
            self._json({
                "id": "chatcmpl-stub", "object": "chat.completion",
                "created": created, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": len(prompt) // 4,
                          "completion_tokens": len(reply) // 4,
                          "total_tokens": (len(prompt) + len(reply)) // 4},
            })
            return

        # Build the complete SSE body up front and send it with an exact
        # Content-Length. Framing is then unambiguous: no chunked encoding, no
        # keep-alive, no reliance on EOF. httpx still parses the individual
        # SSE events one at a time, so the client's streaming path is exercised.
        frames = []
        for piece in re.findall(r"\S+\s*", reply):
            frames.append({
                "id": "chatcmpl-stub", "object": "chat.completion.chunk",
                "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            })
        frames.append({
            "id": "chatcmpl-stub", "object": "chat.completion.chunk",
            "created": created, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })
        body = b"".join(
            f"data: {json.dumps(f)}\n\n".encode() for f in frames
        ) + b"data: [DONE]\n\n"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"stub server on http://{args.host}:{args.port}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
