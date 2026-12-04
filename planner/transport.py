"""How `curobo_client` reaches the planner service from the sandbox: HTTP over the Unix socket the episode binds in.

The sandbox has no network. The launcher (scripts/planner_service.py) serves a Unix socket in it, $CUROBO_BRIDGE_URL
(`unix:/run/robot-api/planner.sock`), and forwards each request to ORA's planner service (`ora planner serve`) on
the host, logging it. This is the transport `curobo_client.MotionPlanner.connect` makes (its `TRANSPORT` hook, set
by `planner/__init__.py`): an object with `get(path)` and `post(path, payload)`, one connection per request, so the
kernel's threads may share a planner. Standard library only.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
from typing import Any, Mapping

from .curobo_client import BridgeError

URL_ENV = "CUROBO_BRIDGE_URL"


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("planner", timeout=timeout)
        self.path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self.path)
        except OSError:
            sock.close()
            raise
        self.sock = sock


class UnixTransport:
    """The planner service behind the Unix socket at `path`."""

    def __init__(self, path: str, timeout_s: float = 300.0) -> None:
        self.path, self.timeout_s = path, float(timeout_s)

    def _send(self, method: str, route: str, body: bytes | None) -> dict[str, Any]:
        conn = _UnixConnection(self.path, self.timeout_s)
        try:
            conn.request(method, route, body=body, headers={"Content-Type": "application/json",
                                                            "Connection": "close"})
            response = conn.getresponse()
            data = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise BridgeError(f"the planner service at unix:{self.path} cannot be reached: {error}") from error
        finally:
            conn.close()
        if response.status != 200:
            try:
                reason = json.loads(data).get("error", {}).get("message")
            except (ValueError, AttributeError):
                reason = None
            raise BridgeError(f"the planner service answered {response.status}: {reason or response.reason}")
        try:
            return json.loads(data)
        except ValueError as error:
            raise BridgeError(f"the planner service answered something that is not JSON: {error}") from error

    def get(self, route: str) -> dict[str, Any]:
        return self._send("GET", route, None)

    def post(self, route: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._send("POST", route, json.dumps(payload, separators=(",", ":"), allow_nan=False).encode())


def connect(url: str | None = None, timeout_s: float = 300.0) -> UnixTransport:
    """The transport to the service at `url` (`unix:/path`; default $CUROBO_BRIDGE_URL)."""
    url = url or os.environ.get(URL_ENV)
    if not url:
        raise BridgeError(f"no planner service: this episode runs without one ({URL_ENV} is not set)")
    if not url.startswith("unix:"):
        raise BridgeError(f"the planner service is reached through a Unix socket here (unix:/path), not {url}")
    return UnixTransport(url[len("unix:"):], timeout_s)


__all__ = ["URL_ENV", "UnixTransport", "connect"]
