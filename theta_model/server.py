"""Loopback API for an explicitly configured Theta group. One active decode."""

import json
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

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


def serve(group, data, port):
    key = api_key(data)
    model = group.model.path.stem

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
                row = group.generate(text, count)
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

    with HTTPServer(("127.0.0.1", port), Handler) as api:
        print(
            f"Theta {model} · http://127.0.0.1:{api.server_port} · {data / 'api-token'}", flush=True
        )
        while group.valid:
            api.handle_request()
        raise RuntimeError("Stage failed. Restart the group.")
