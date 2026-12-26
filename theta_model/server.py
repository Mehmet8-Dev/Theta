"""Loopback API for an explicitly configured Theta group. One owner per group, optional bounded concurrent admission."""

import json
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from concurrent.futures import Future
from collections import deque
from threading import Condition, Thread

from .gguf import check


def api_key(data):
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = data / "api-token"
    if not path.exists():
        with path.open("x") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(secrets.token_hex(32) + "\n")
    check(not path.is_symlink() and path.stat().st_mode & 0o077 == 0, "Unsafe API key permissions")
    key = path.read_text().strip()
    check(len(key) >= 32 and key.isascii(), "Invalid API key")
    return key


class Scheduler:
    """Serialize all access to a rank group, including mid-decode admission."""

    def __init__(self, group):
        self.group = group
        self.waiting = deque()
        self.bypasses = 0
        self.cv = Condition()
        self.closed = False
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def submit(self, text, count):
        ids = self.group.tokens.encode(text)
        check(len(ids) + count <= self.group.spec["context"], "Context exceeded")
        future = Future()
        with self.cv:
            if self.closed or len(self.waiting) >= 32:
                raise RuntimeError("Queue unavailable")
            self.waiting.append((text, dict(input=ids, count=count), future))
            self.cv.notify()
        return future.result()

    def close(self):
        with self.cv:
            self.closed = True
            while self.waiting:
                self.waiting.popleft()[2].set_exception(RuntimeError("Group closed"))
            self.cv.notify_all()

    def run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.waiting or self.closed)
                if self.closed:
                    return
                text, first, reply = self.waiting.popleft()
            active = [(first, reply)]

            self.bypasses = 0

            def admit(capacity):
                with self.cv:
                    for index, (_, job, f) in enumerate(self.waiting):
                        if index and self.bypasses >= 3:
                            break
                        if len(job["input"]) + job["count"] <= capacity:
                            del self.waiting[index]
                            self.bypasses = self.bypasses + 1 if index else 0
                            active.append((job, f))
                            return job
                return None

            def complete(seq, row):
                job, f = active[seq]
                if not f.done():
                    f.set_result(dict(row, input_ids=job["input"]))

            try:
                result = self.group.generate(text, first["count"], admit=admit, complete=complete)
                rows = [result, *result["batch"]]
                check(len(rows) == len(active), "Incomplete batch results")
                for seq, row in enumerate(rows):
                    complete(seq, row)
            except Exception as exc:
                for _, f in active:
                    if not f.done():
                        f.set_exception(exc)
                if not self.group.valid:
                    self.close()
                    return


def serve(group, data, port):
    key = api_key(data)
    model = group.model.path.stem

    continuous = getattr(group.args, "continuous", False)
    check(
        not continuous or (group.args.window in (2, 4) and not group.args.hybrid),
        "Continuous mode needs two or four pipeline slots",
    )
    scheduler = Scheduler(group) if continuous else None

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, *args):
            pass

        def response(self, body, status=200):
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def authorized(self):
            auth = self.headers.get("Authorization", "")
            api = self.headers.get("x-api-key", "")
            if secrets.compare_digest(
                auth.encode(), ("Bearer " + key).encode()
            ) or secrets.compare_digest(api.encode(), key.encode()):
                return True
            self.response({"error": {"type": "authentication_error"}}, 401)
            return False

        def do_GET(self):
            if not self.authorized():
                return
            if self.path == "/v1/models":
                self.response(
                    dict(object="list", data=[dict(id=model, object="model", owned_by="theta")])
                )
            else:
                self.response({}, 404)

        def do_POST(self):
            if not self.authorized():
                return
            if self.path not in (
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/messages",
                "/v1/messages/count_tokens",
            ):
                return self.response({}, 404)
            anth = self.path.startswith("/v1/messages")
            plain = self.path == "/v1/completions"
            try:
                size = int(self.headers.get("Content-Length", 0))
                check(0 < size <= 32768, "Invalid size")
                obj = json.loads(self.rfile.read(size))
                check(isinstance(obj, dict) and obj.get("model") == model, "Wrong model")
                check(
                    not obj.get("stream")
                    and not obj.get("tools")
                    and obj.get("temperature", 0) == 0
                    and obj.get("n", 1) == 1,
                    "Only greedy non-streaming generation is supported",
                )
                if plain:
                    text = obj["prompt"]
                else:
                    items = obj["messages"]
                    check(isinstance(items, list) and len(items) > 0, "Missing messages")
                    parts = []
                    if obj.get("system"):
                        parts.append(obj["system"])
                    for message in items:
                        part = message["content"]
                        if isinstance(part, list):
                            check(
                                all(b.get("type") == "text" for b in part), "Expected text blocks"
                            )
                            part = "".join(b["text"] for b in part)
                        parts.append(part)
                    text = "\n".join(parts)
                check(isinstance(text, str), "Expected text prompt")
                count = obj.get("max_tokens", 32)
                check(type(count) is int and count > 0, "Invalid token count")
                if self.path.endswith("/count_tokens"):
                    return self.response(dict(input_tokens=len(group.tokens.encode(text))))
                row = scheduler.submit(text, count) if scheduler else group.generate(text, count)
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                if not group.valid:
                    return self.response({"error": {"type": "rank_failed"}}, 503)
                return self.response({"error": {"type": "invalid_request_error"}}, 400)
            except (OSError, RuntimeError):
                return self.response({"error": {"type": "rank_failed"}}, 503)
            prompt = len(row["input_ids"])
            completion = len(row["tokens"])
            limit = completion == count
            content = row["text"]
            identifier = "msg_" + secrets.token_hex(12)
            if anth:
                return self.response(
                    dict(
                        id=identifier,
                        type="message",
                        role="assistant",
                        model=model,
                        content=[dict(type="text", text=content)],
                        stop_reason="max_tokens" if limit else "end_turn",
                        usage=dict(input_tokens=prompt, output_tokens=completion),
                    )
                )
            choice = dict(index=0, finish_reason="length" if limit else "stop")
            if plain:
                choice["text"] = content
            else:
                choice["message"] = dict(role="assistant", content=content)
            self.response(
                dict(
                    id=identifier,
                    model=model,
                    object="text_completion" if plain else "chat.completion",
                    created=int(time.time()),
                    choices=[choice],
                    usage=dict(
                        prompt_tokens=prompt,
                        completion_tokens=completion,
                        total_tokens=prompt + completion,
                    ),
                )
            )

    server = ThreadingHTTPServer if continuous else HTTPServer
    with server(("127.0.0.1", port), Handler) as api:
        print(
            f"Theta {model} · http://127.0.0.1:{api.server_port} · {data / 'api-token'}", flush=True
        )
        api.timeout = 0.2
        try:
            while not scheduler.closed if scheduler else group.valid:
                api.handle_request()
        finally:
            if scheduler:
                scheduler.close()
                scheduler.worker.join(timeout=5)
        raise RuntimeError("Stage failed. Restart the group.")
