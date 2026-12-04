"""The socket to the host and the read-only ops (``ora.code-mode-rpc.v1``, unchanged from ``library: extended``).

``shell.run_command`` hands the sandbox one socket (``ORA_CODE_MODE_FD``); every Python process of a command shares
it, and a lock file in ``/tmp`` makes each message and its answer one exchange. A call is ``{"op": "call", "name",
"arguments"}``; ``docs``, ``explain`` and ``query`` are the policy session's read-only ops; ``handoff`` stops the
command. Values are sent as JSON: NumPy arrays and scalars as lists and numbers, a frame-carrying value as its
``to_json()``.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import socket
import sys
import time
from collections.abc import Mapping
from typing import Any

FD_ENV = "ORA_CODE_MODE_FD"
LOCK_PATH = "/tmp/.ora-robot.lock"
#: How long ``handoff`` waits with its output closed, so a program's pipeline can print before the command stops.
HANDOFF_PIPE_S = 0.3


def json_safe(value: Any, depth: int = 0) -> Any:
    """``value`` as JSON can carry it: a Point, Direction, Pose or Pixel as its ``to_json()`` dict, NumPy values as
    lists and numbers, a non-finite float as its repr."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if depth < 32 and isinstance(value, Mapping):
        return {str(key): json_safe(item, depth + 1) for key, item in value.items()}
    if depth < 32 and isinstance(value, (list, tuple)):
        return [json_safe(item, depth + 1) for item in value]
    if hasattr(value, "to_json") and hasattr(value, "frame"):  # a frame value carries its frame (its tolist is numbers)
        try:
            return json_safe(value.to_json(), depth + 1)
        except Exception:  # noqa: BLE001 - fall back to the repr
            pass
    if hasattr(value, "tolist"):  # NumPy arrays and scalars
        try:
            return json_safe(value.tolist(), depth + 1)
        except Exception:  # noqa: BLE001 - fall back to the repr
            pass
    return repr(value)


class _Connection:
    def __init__(self) -> None:
        self.sock = socket.socket(fileno=os.dup(int(os.environ[FD_ENV])))

    def exchange(self, message: Mapping[str, Any], *, answer: bool = True) -> dict[str, Any]:
        with open(LOCK_PATH, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.sock.sendall((json.dumps(json_safe(message), ensure_ascii=False) + "\n").encode("utf-8"))
            if not answer:
                return {}
            data = b""
            while not data.endswith(b"\n"):
                chunk = self.sock.recv(1 << 20)
                if not chunk:
                    raise SystemExit(70)  # the host went away
                data += chunk
            return json.loads(data)


_connection: _Connection | None = None


def exchange(message: Mapping[str, Any], *, answer: bool = True) -> dict[str, Any]:
    """One message to the host and its answer (none for ``answer=False``)."""

    global _connection
    _connection = _connection or _Connection()
    return _connection.exchange(message, answer=answer)


def handoff(reason: str, **data: Any) -> None:
    """Stop the command here and hand control back to the model with ``reason`` and ``data``."""

    sys.stdout.flush()
    sys.stderr.flush()
    os.close(1)  # the host stops the whole command on this message: `python x.py | tail` prints on these closing
    os.close(2)
    time.sleep(HANDOFF_PIPE_S)
    exchange({"op": "handoff", "reason": str(reason), "data": data}, answer=False)
    os._exit(75)


__all__ = ["FD_ENV", "exchange", "handoff", "json_safe"]
