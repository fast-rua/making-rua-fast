"""The vision socket's messages (standard library and numpy only; the proxy outside the sandbox reads them too).

One message: a 4-byte big-endian length, a JSON header of that length, then the raw bytes of the arrays the header
lists under "arrays" ({"name", "dtype", "shape"}), in that order. The header framing is robot.rpc's, so a robotd
request sent here gets a refusal back instead of a hang.
"""
from __future__ import annotations

import json
import math
import socket
import struct

import numpy as np

DTYPES = ("bool", "uint8", "int32", "int64", "float32", "float64")
MAX_HEADER_BYTES = 4 << 20
MAX_ARRAY_BYTES = 256 << 20                  # every array of one message together


class WireError(ValueError):
    """A message that does not follow this format."""


def send(sock: socket.socket, header: dict, arrays: dict | None = None) -> None:
    specs, blobs = [], []
    for name, value in (arrays or {}).items():
        a = np.ascontiguousarray(value)
        if a.dtype.name not in DTYPES:
            raise WireError(f"array {name!r}: dtype {a.dtype.name} is not one of {DTYPES}")
        specs.append({"name": str(name), "dtype": a.dtype.name, "shape": list(a.shape)})
        blobs.append(memoryview(a.reshape(-1)).cast("B") if a.size else b"")
    head = json.dumps({**header, "arrays": specs}).encode()
    sock.sendall(struct.pack(">I", len(head)) + head)
    for b in blobs:
        if len(b):
            sock.sendall(b)


def recv(sock: socket.socket, body_timeout: float | None = None):
    """(header, {name: array}), or None when the peer closed the connection before a message began. body_timeout:
    once the message has begun, the socket's timeout for the rest of it (a socket.timeout raised then carries
    `_ora_async_pi_begun`)."""
    head = _exact(sock, 4, allow_eof=True)
    if head is None:
        return None
    if body_timeout is not None:
        sock.settimeout(body_timeout)
    try:
        return _body(sock, head)
    except socket.timeout as e:
        e._ora_async_pi_begun = True
        raise


def _body(sock: socket.socket, head):
    (n,) = struct.unpack(">I", head)
    if n > MAX_HEADER_BYTES:
        raise WireError(f"header of {n} bytes")
    try:
        header = json.loads(_exact(sock, n))
    except ValueError as e:
        raise WireError(f"header is not JSON: {e}") from None
    if not isinstance(header, dict):
        raise WireError("header is not a JSON object")
    specs = header.pop("arrays", None) or []
    if not isinstance(specs, list):
        raise WireError("arrays is not a list")
    sizes = []
    for s in specs:
        if (not isinstance(s, dict) or not isinstance(s.get("name"), str) or s.get("dtype") not in DTYPES
                or not isinstance(s.get("shape"), list)
                or not all(type(d) is int and 0 <= d for d in s["shape"])):
            raise WireError(f"bad array spec {s!r}")
        sizes.append(math.prod(s["shape"]) * np.dtype(s["dtype"]).itemsize)
    if sum(sizes) > MAX_ARRAY_BYTES:
        raise WireError(f"arrays of {sum(sizes)} bytes")
    arrays = {}
    for s, size in zip(specs, sizes):
        buf = _exact(sock, size) if size else b""
        arrays[s["name"]] = np.frombuffer(buf, dtype=s["dtype"]).reshape(s["shape"])
    return header, arrays


def _exact(sock: socket.socket, n: int, allow_eof: bool = False):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            if allow_eof and got == 0:
                return None
            raise ConnectionError(f"connection closed after {got} of {n} bytes")
        got += k
    return buf
