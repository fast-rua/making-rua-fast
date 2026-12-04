"""scripts/agent_run.py ModelProxy --dump-requests: every chat request's body saved as sent, each image once by its
hash, and put back byte for byte (against tests/mock_llm.py; no model, no sandbox)."""
import base64
import gzip
import json
import os
import re
import socket
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.dirname(os.path.abspath(__file__))]
import agent_run as ar                                    # noqa: E402
from mock_llm import MockLLM                              # noqa: E402

PNG_A = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"a" * 300).decode()
PNG_B = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"b" * 200).decode()


def _post(sock_path: str, body: bytes) -> bytes:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock_path)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer tok\r\n"
              b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    out = b""
    while chunk := s.recv(65536):
        out += chunk
    s.close()
    return out


def _put_back(d: str, k: int) -> bytes:
    with gzip.open(os.path.join(d, f"{k:05d}.json.gz"), "rb") as f:
        slim = f.read()

    def one(m):
        stem = os.path.join(d, "images", m.group(2).decode())
        data = open(stem + ".b64", "rb").read() if os.path.exists(stem + ".b64") else \
            base64.b64encode(open(stem + ".bin", "rb").read())
        return b"data:" + m.group(1) + b";base64," + data
    return re.sub(rb"data:([A-Za-z0-9.+/-]+);sha256,([0-9a-f]{64})", one, slim)


def test_bodies_dumped_and_put_back(tmp_path):
    llm = MockLLM([{"text": "one"}, {"text": "two"}])
    d = str(tmp_path / "request-bodies")
    proxy = ar.ModelProxy(str(tmp_path / "model.sock"), llm.url, "secret-key", "tag", "tok", None,
                          str(tmp_path / "requests.jsonl"), str(tmp_path / "first-request.json"), d)
    bodies = []
    for n in range(2):
        msgs = [{"role": "system", "content": "sys é"},
                {"role": "user", "content": [{"type": "text", "text": f"look {n}"},
                                             {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_A}"}},
                                             {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B}"}}]}]
        body = json.dumps({"model": "m", "messages": msgs, "stream": True}, ensure_ascii=False,
                          separators=(",", ":")).encode()
        bodies.append(body)
        assert b"200 OK" in _post(str(tmp_path / "model.sock"), body).split(b"\r\n", 1)[0]
    proxy.close()
    llm.close()
    index = [json.loads(x) for x in open(os.path.join(d, "index.jsonl"))]
    assert [e["k"] for e in index] == [0, 1] and [e["bytes"] for e in index] == [len(b) for b in bodies]
    assert sorted(os.listdir(os.path.join(d, "images"))) == sorted(
        f"{ar.hashlib.sha256(x.encode()).hexdigest()}.bin" for x in (PNG_A, PNG_B))      # each image once
    for k, body in enumerate(bodies):
        with gzip.open(os.path.join(d, f"{k:05d}.json.gz"), "rb") as f:
            assert b"base64," not in f.read()                                          # no image data inline
        assert _put_back(d, k) == body
        assert ar.hashlib.sha256(body).hexdigest() == index[k]["sha256"]
    assert b"secret-key" not in b"".join(open(os.path.join(dp, f), "rb").read() for dp, _, fs in os.walk(d) for f in fs)


def test_no_dump_by_default(tmp_path):
    llm = MockLLM([{"text": "one"}])
    proxy = ar.ModelProxy(str(tmp_path / "model.sock"), llm.url, "k", "tag", "tok", None,
                          str(tmp_path / "requests.jsonl"), str(tmp_path / "first-request.json"))
    _post(str(tmp_path / "model.sock"), b'{"model":"m","messages":[]}')
    proxy.close()
    llm.close()
    assert sorted(os.listdir(tmp_path)) == ["first-request.json", "model.sock", "requests.jsonl"]
