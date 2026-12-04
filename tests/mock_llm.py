"""A scripted OpenAI-compatible chat model for tests (no real model): POST /v1/chat/completions answers each request
with the next reply of a script, streamed as Server-Sent Events, and keeps every request's body. GET /v1/models
names the model.

    srv = MockLLM([{"tool": "bash", "args": {"command": "sleep 1"}}, {"text": "done"}])
    srv.url          # http://127.0.0.1:PORT/v1
    srv.requests     # the request bodies, in order (parsed JSON)

A reply is {"text": str} (with "finish": "length" for a reply cut off at max_tokens), {"tool": name, "args": dict} (one tool call) or {"status": code} (an HTTP error), with optional "delay" (seconds before the
stream starts: the model's time) and "gate" (a threading.Event the reply waits for). A callable reply gets the
request body and returns one. When the script runs out, the reply is {"text": "done"}. prompt_tokens (optional, a
callable on the request body) sets the prompt tokens every reply's usage reports (default 10). Standard library only.
"""
from __future__ import annotations

import http.server
import json
import threading
import time

MODEL = "mock-model"


class MockLLM:
    def __init__(self, script: list | None = None, prompt_tokens=None):
        self.script, self.requests, self.lock = list(script or []), [], threading.Lock()
        self.prompt_tokens = prompt_tokens
        self.calls = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):                  # quiet
                pass

            def do_GET(self):
                body = json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
                with outer.lock:
                    outer.requests.append(req)
                    k = outer.calls
                    outer.calls += 1
                    reply = outer.script.pop(0) if outer.script else {"text": "done"}
                if callable(reply):
                    reply = reply(req)
                if reply.get("gate") is not None:
                    reply["gate"].wait(30)
                time.sleep(float(reply.get("delay") or 0))
                if reply.get("status"):                 # an error reply: that HTTP status, a JSON error body
                    body = json.dumps({"error": {"message": f"mock error {reply['status']}"}}).encode()
                    self.send_response(int(reply["status"]))
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def event(delta=None, finish=None, usage=None):
                    chunk = {"id": f"c{k}", "object": "chat.completion.chunk", "created": int(time.time()),
                             "model": MODEL, "choices": [] if usage else
                             [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
                    if usage:
                        chunk["usage"] = usage
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                event({"role": "assistant", "content": ""})
                if "tool" in reply:
                    event({"tool_calls": [{"index": 0, "id": f"call_{k}", "type": "function",
                                           "function": {"name": reply["tool"], "arguments": ""}}]})
                    event({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(reply["args"])}}]})
                    finish = "tool_calls"
                else:
                    event({"content": reply.get("text", "")})
                    finish = reply.get("finish") or "stop"
                event(finish=finish)
                prompt = int(outer.prompt_tokens(req)) if outer.prompt_tokens else 10
                event(usage={"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def add(self, *replies):
        with self.lock:
            self.script.extend(replies)

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
