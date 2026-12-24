"""Real C2, ephemeral Postgres/etcd and three CPU processes. No web server."""
import http.client
import json
import os
from pathlib import Path
import signal
import sys
import time

key = os.environ["C2_API_TOKEN"]
base = {"model": "stories260k", "messages": [{"role": "user", "content": "Once upon a time"}],
        "max_tokens": 24, "temperature": 0}
chat = "/v1/chat/completions"


def request(path, body=None, status=200, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", int(os.environ["C2_API_PORT"]), timeout=40)
    if headers is None:
        headers = {"Authorization": "Bearer " + key}
    conn.request("GET" if body is None else "POST", path, json.dumps(body) if body else None,
                 {**headers, "Content-Type": "application/json", "Connection": "close"})
    response = conn.getresponse()
    assert response.status == status, (response.status, response.read())
    return response


def events(response):
    return [line[6:].strip() for line in response.read().decode().splitlines() if line.startswith("data: ")]


def children(pid):
    tasks = Path(f"/proc/{pid}/task")
    return [int(p) for f in tasks.glob("*/children") for p in f.read_text().split()]


for _ in range(100):
    try:
        models = json.load(request("/v1/models"))
        break
    except ConnectionRefusedError:
        time.sleep(.1)
assert models["data"][0]["id"] == base["model"]
request(chat, base, 401, {"Cookie": "session=" + key}).close()
request(chat, base, 401, {"Authorization": "Bearer "+key, "Origin": "http://localhost"}).close()
request(chat, dict(base, model="unknown"), 404).close()
request(chat, dict(base, tools=[]), 400).close()
request(chat, dict(base, messages=[dict(role="user", content="x"*130)]), 400).close()
print("PASS models, isolated credentials, origin, fields and context")
normal = json.load(request(chat, base))
expected = normal["choices"][0]["message"]["content"]
assert expected.startswith(", there was a little girl")
parts = events(request(chat, dict(base, stream=True)))
assert parts[-1] == "[DONE]"
choices = [json.loads(p)["choices"][0] for p in parts[:-1]]
assert choices[-1]["finish_reason"] == "length"
assert "".join(c["delta"].get("content", "") for c in choices) == expected
print("PASS OpenAI text and SSE equality, finish and DONE")
messages = "/v1/messages"
blocks = dict(base, messages=[dict(role="user", content=[dict(type="text", text="Once upon a time")])])
assert json.load(request(messages+"/count_tokens", blocks))["input_tokens"] == normal["usage"]["prompt_tokens"]
assert json.load(request(messages, blocks, headers={"x-api-key": key}))["content"][0]["text"] == expected
parts = list(map(json.loads, events(request(messages, dict(blocks, stream=True)))))
assert parts[0]["type"] == "message_start" and parts[-1]["type"] == "message_stop"
assert "".join(p["delta"]["text"] for p in parts if p["type"] == "content_block_delta") == expected
print("PASS Messages text blocks, token count and SSE equality")
server, = children(sys.argv[1])
for kill in (False, True):
    response = request(chat, dict(base, stream=True, max_tokens=120))
    assert b"assistant" in response.readline()
    ranks = children(server)
    assert len(ranks) == 3
    request(chat, base, 429).close()
    if kill:
        os.kill(ranks[-1], signal.SIGKILL)
        data = response.read()
        assert b"generation_failed" in data and b"[DONE]" not in data
    response.close()
    for _ in range(100):
        if not children(server):
            break
        time.sleep(.02)
    assert not children(server)
    assert json.load(request(chat, base))["choices"] == normal["choices"]
print("PASS busy, disconnect cleanup, rank loss without DONE and fresh retry")
