"""--planner: ORA's cuRobo V2 planner service for one episode, outside the sandbox, and the one socket that reaches it.

The service is ORA's own `ora planner serve` (ora/app/planner.py, ora/environment/controllers/planner_service.py):
one warm cuRobo V2 worker whose raw engine calls are served over HTTP (`GET /v1/ready`, `POST /v1/engine`). It runs
from a checkout of ORA at PIN ($ORA_PLANNER, default $ROBOT_HOME/ora-planner; docs/ORA-PIN.md, "The planner's ORA"),
host and worker under $CUROBO_V2_PYTHON with the cuRobo V2 checkout $CUROBO_V2_ROOT, on loopback with a bearer token
that never enters the sandbox. ORA's code is run as it is; what is this station's is its arguments:

- `--robot yam_linear_4310` (ORA's model of one YAM arm, which plans either arm in its own base frame) on this
  station's URDF: `robot_file` writes the driver's own one-arm URDF (`r.description["arms"]["left"]["urdf"]`: i2rt's
  links, the driver's joint, velocity and effort limits) less its `left_tcp` link, which ORA adds as its own tool
  frame (the same point, its axes a quarter turn about z: planner/__init__.py TCP_TO_PLANNER);
- `--arm-bases`: each arm's base in this station's world (`T_world_base`; the table top is the bases' plane here,
  93 mm above ORA's physics cell's, which the planner never sees: it plans in the base frame);
- `--world-model public_depth_voxel_v1`: the voxel layer the agent's own world is loaded into.

`Proxy` is the sandbox's way in: a Unix socket bound at /run/robot-api/planner.sock ($CUROBO_BRIDGE_URL) that takes
`GET /v1/ready` and `POST /v1/engine` (nothing else), forwards each to the service with the token, and writes one line
per call to RUN/planner/calls.jsonl: when, the route, the engine methods named, the bytes each way, the status, the
worker session, the engine's own time and the round trip.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

#: ORA at branch yuanbo/end-correction-D-keep: `ora planner serve`, the worker's raw engine command and the client
#: (curobo_client.py) are there; the evaluator's pin (tasks/ora_pin.py) has none of them.
PIN = "09cb6a24fac1df99e6bdff0c67d5384c5ca3e9c0"
ROBOT, WORLD_MODEL = "yam_linear_4310", "public_depth_voxel_v1"
#: ORA's own files of the agent's planner package, never copied into this repository: at launch each is bound
#: read-only from the $ORA_PLANNER checkout to its place in the sandbox (/opt/robot-api/<path>), after its sha256 is
#: checked against this list ({path in the package: (ORA's path, sha256 at PIN)}). The package's other files are this
#: repository's adapters (planner/).
ORA_FILES = {
    "planner/curobo_client.py": ("ora/agent/code_mode/curobo_client.py",
                                 "2ee1d40461e32edafdf5a7dcd0c8d27afd913003f65a4bdbe88f35c83f52acb3"),
    "planner/ora_typed/open_timing.py": ("ora/agent/code_mode/typed/open_timing.py",
                                         "80231b46384635a960b0924d9654d2b6493a850ae96d3a9a7545e2ae75f2e984"),
    "planner/ora_typed/timing.py": ("ora/agent/code_mode/typed/timing.py",
                                    "8a3480600810bb9fa62c63d7bd442a830f83812307de56f33ffb883cf2326433"),
    "planner/ora_typed/errors.py": ("ora/agent/code_mode/typed/errors.py",
                                    "051157368688008ed35a4208aae2100e3c4c34fcebfb590982b2f38d17c90949"),
    "planner/ora_typed/motion.py": ("ora/agent/code_mode/typed/motion.py",
                                    "950a1b0db1680429f7d8fff9022d8cd3ac27746e2049cb44f5b9ee1cb04535f1"),
    "planner/ora_typed/wire.py": ("ora/agent/code_mode/typed/wire.py",
                                  "9e4776142f9408a8a6832698732fd97c1ace60a93cc4a912b5377bd798eb7143"),
}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL_LINK = "left_tcp"                                   # ORA's tool frame (planners/curobo_v2/yam.py TOOL_FRAME)
READY_TIMEOUT_S = 300.0
ROUTES = {("GET", "/v1/ready"), ("POST", "/v1/engine")}
MAX_BODY = 64 * 1024 * 1024                              # ORA's planner_service.MAXIMUM_REQUEST_BYTES: larger is 413
MAX_HEAD = 64 * 1024                                     # a request line and headers longer than this: 431
CLIENT_TIMEOUT_S = 60.0                                  # a client silent this long while sending: closed (408)
UPSTREAM_TIMEOUT_S = 600.0                               # one engine request (ORA's own --timeout is 180 s)
STOP_GRACE_S = (30.0, 5.0)                               # stop(): for the service to close its worker; for SIGTERM


def root() -> str:
    """The ORA checkout the service runs from: $ORA_PLANNER, else $ROBOT_HOME/ora-planner."""
    path = os.environ.get("ORA_PLANNER") or os.path.join(
        os.environ.get("ROBOT_HOME", os.path.expanduser("~/robot-cell")), "ora-planner")
    return os.path.abspath(os.path.expanduser(path))


def _git(path: str, *args: str) -> str:
    return subprocess.run(["git", "-C", path, *args], check=True, capture_output=True, text=True).stdout.strip()


def check() -> dict:
    """The service's ORA checkout, cuRobo V2 interpreter and checkout, or RuntimeError saying what is missing."""
    path = root()
    if not os.path.isfile(os.path.join(path, "ora", "app", "planner.py")):
        raise RuntimeError(f"no ORA checkout with `ora planner serve` at {path}: set ORA_PLANNER to a checkout of ORA "
                           f"at {PIN[:9]} (docs/ORA-PIN.md)")
    head, changed = _git(path, "rev-parse", "HEAD"), _git(path, "status", "--porcelain", "--untracked-files=no")
    if head != PIN:
        raise RuntimeError(f"the ORA checkout at {path} is at {head[:9]}, not the planner's pin {PIN[:9]}")
    if changed:
        raise RuntimeError(f"the ORA checkout at {path} has changes to tracked files: {changed.splitlines()[:5]}")
    python, curobo = os.environ.get("CUROBO_V2_PYTHON"), os.environ.get("CUROBO_V2_ROOT")
    if not python or not os.access(python, os.X_OK) or not curobo or not os.path.isdir(curobo):
        raise RuntimeError("the cuRobo V2 interpreter and checkout: set CUROBO_V2_PYTHON and CUROBO_V2_ROOT")
    return {"ora": path, "ora_commit": head, "python": python, "curobo_root": curobo}


def ora_files(root_dir: str | None = None) -> dict:
    """{path in the package: the file in the ORA checkout}, each checked against ORA_FILES' sha256 (RuntimeError on a
    missing or different file)."""
    root_dir = root_dir or check()["ora"]
    found = {}
    for rel, (src, sha) in ORA_FILES.items():
        path = os.path.join(root_dir, src)
        try:
            data = open(path, "rb").read()
        except OSError as e:
            raise RuntimeError(f"ORA's {src} is not in {root_dir}: {e}") from None
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"ORA's {src} in {root_dir} is not the file the planner package was checked with "
                               f"(sha256 {hashlib.sha256(data).hexdigest()[:12]}, expected {sha[:12]})")
        found[rel] = path
    return found


def sandbox_binds(code_copy: str, root_dir: str | None = None) -> list:
    """bwrap arguments binding ORA's files read-only over empty placeholders in the sandbox's copy of the agent code
    (code_copy, bound at /opt/robot-api), so the sandbox sees each at its place in the package."""
    out = []
    for rel, src in ora_files(root_dir).items():
        dst = os.path.join(code_copy, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w").close()                           # the mount point; the file is ORA's (meta.json: its sha256)
        out += ["--ro-bind", src, "/opt/robot-api/" + rel]
    return out


def assemble(dest: str, root_dir: str | None = None) -> str:
    """The agent's planner package outside the sandbox (tests, a host script): this repository's planner/ with ORA's
    files copied beside it, checked as for the sandbox. Returns the directory to put first on sys.path."""
    src = os.path.join(REPO, "planner")
    shutil.copytree(src, os.path.join(dest, "planner"), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                    dirs_exist_ok=True)
    for rel, path in ora_files(root_dir).items():
        shutil.copy2(path, os.path.join(dest, rel))
    return dest


def robot_file(desc: dict, out_dir: str) -> str:
    """The URDF the planner plans on: the driver's one-arm URDF of the left arm, without its `left_tcp` link and
    joint (ORA adds its own tool frame there)."""
    tree = ET.parse(desc["arms"]["left"]["urdf"])
    top = tree.getroot()
    for joint in list(top.findall("joint")):
        if joint.find("child").get("link") == TOOL_LINK:
            top.remove(joint)
    for link in list(top.findall("link")):
        if link.get("name") == TOOL_LINK:
            top.remove(link)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "yam_left_planner.urdf")
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n' + ET.tostring(top, encoding="unicode"))
    return path


def arm_bases(desc: dict) -> dict:
    """{arm: [x, y, z, qx, qy, qz, qw]}: each base in this station's world, as `ora planner serve --arm-bases`."""
    out = {}
    for arm, info in desc["arms"].items():
        T = np.asarray(info["T_world_base"], dtype=float)
        out[arm] = [*map(float, T[:3, 3]), *map(float, Rotation.from_matrix(T[:3, :3]).as_quat())]
    return out


def gpu_memory_mib(pids: set) -> dict:
    """nvidia-smi's memory of each of these processes on the GPU, MiB ({} where it cannot tell)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    found = {}
    for line in out.splitlines():
        pid, _, mib = line.partition(",")
        if pid.strip().isdigit() and int(pid) in pids:
            found[int(pid)] = int(mib.strip())
    return found


def group_pids(pgid: int) -> set:
    """The live (not zombie) processes whose process group is pgid, from /proc."""
    found = set()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            stat = open(f"/proc/{name}/stat").read()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()     # after the command name: state, ppid, pgrp, ...
        if fields[0] != "Z" and int(fields[2]) == pgid:
            found.add(int(name))
    return found


class Service:
    """`ora planner serve` for one episode: started, waited for, measured and stopped."""

    def __init__(self, desc: dict, out_dir: str, device: str = "cuda:0") -> None:
        self.desc, self.out, self.device = desc, out_dir, device
        self.proc = None
        self.pgid = None                                 # the service's own process group: its worker is in it
        self._log = None
        self.port = None
        self.token = secrets.token_urlsafe(24)
        self.info: dict = {}

    def start(self) -> dict:
        found = check()
        os.makedirs(self.out, exist_ok=True)
        urdf = robot_file(self.desc, os.path.join(self.out, "robot"))
        token_file = os.path.join(self.out, "robot", ".token")
        with open(os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(self.token)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        argv = [found["python"], "-m", "ora.app", "planner", "serve", "--robot", ROBOT, "--robot-file", urdf,
                "--world-model", WORLD_MODEL, "--device", self.device, "--host", "127.0.0.1", "--port", str(self.port),
                "--token-file", token_file, "--arm-bases", json.dumps(arm_bases(self.desc)),
                "--python", found["python"], "--root", found["curobo_root"],
                "--log-dir", os.path.join(self.out, "worker")]
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env.update(PYTHONPATH=found["ora"], PYTHONUNBUFFERED="1")
        t0 = time.time()
        self._log = open(os.path.join(self.out, "service.log"), "w")
        self.proc = subprocess.Popen(argv, cwd=found["ora"], env=env, stdout=subprocess.PIPE, stderr=self._log,
                                     stdin=subprocess.DEVNULL, start_new_session=True, text=True)
        self.pgid = self.proc.pid                        # a new session: its own process group, the worker inherits it
        text = self._ready_text(t0)
        ready = json.loads(text)
        warm_s = time.time() - t0
        pids = self.group()
        self.info = {"ora": found["ora"], "ora_commit": found["ora_commit"], "argv": [
            x if x != token_file else "<token file>" for x in argv], "url": ready.get("url"),
            "robot_file": urdf, "arm_bases": arm_bases(self.desc), "ready": ready, "warm_s": round(warm_s, 2),
            "engine_ready_s": ((ready.get("ready") or {}).get("engine") or {}).get("ready_s"),
            "pids": sorted(pids), "gpu_mib_at_ready": gpu_memory_mib(pids)}
        with open(os.path.join(self.out, "service.json"), "w") as f:
            json.dump(self.info, f, indent=1)
        return self.info

    def _ready_text(self, t0: float) -> str:
        """The JSON the service prints once its worker is warm (it prints nothing before)."""
        lines: list = []
        done = threading.Event()

        def read():
            for line in self.proc.stdout:
                lines.append(line)
                if line.startswith("}"):
                    break
            done.set()
        threading.Thread(target=read, daemon=True).start()
        while not done.wait(0.5):
            if self.proc.poll() is not None or time.time() - t0 > READY_TIMEOUT_S:
                self.stop()
                raise RuntimeError(f"the planner service did not become ready: see {self.out}/service.log")
        if not lines:
            self.stop()
            raise RuntimeError(f"the planner service exited before it was ready: see {self.out}/service.log")
        return "".join(lines)

    def gpu_mib(self) -> dict:
        return gpu_memory_mib(self.group())

    def group(self) -> set:
        """The live processes of the service's process group (the service, its worker, anything they started)."""
        return group_pids(self.pgid) if self.pgid is not None else set()

    def stop(self) -> None:
        """Every process of the service's group gone: SIGTERM to the service (ORA's service closes its worker), then
        SIGTERM to the whole group, then SIGKILL to it, each after its grace (STOP_GRACE_S). Also when the service
        itself has died and left its worker running (the worker holds about 1.1 GB of the GPU)."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        for sig, grace in ((None, STOP_GRACE_S[0]), (signal.SIGTERM, STOP_GRACE_S[1]), (signal.SIGKILL, 10.0)):
            if sig is not None and self.group():
                try:
                    os.killpg(self.pgid, sig)
                except ProcessLookupError:
                    pass
            deadline = time.time() + grace
            while self.group() and time.time() < deadline:
                if self.proc is not None:
                    self.proc.poll()                     # reap the service itself, so it leaves the group
                time.sleep(0.1)
            if not self.group():
                break
        if self.proc is not None:
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        if self._log is not None:
            self._log.close()
            self._log = None


class Refused(Exception):
    """A request the proxy answers itself with an HTTP error, never forwarding it."""

    def __init__(self, status: int, reason: str, message: str) -> None:
        super().__init__(message)
        self.status, self.reason = status, reason


class Proxy:
    """The sandbox's socket to the service (module docstring): one HTTP request per connection, forwarded as it is
    with the service's token added, each logged with its latency."""

    def __init__(self, path: str, host: str, port: int, token: str | None, log_path: str) -> None:
        self.path, self.upstream, self.token = path, (host, port), token
        self.log = open(log_path, "a")
        self.lock = threading.Lock()
        self.calls = 0
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(path)
        os.chmod(path, 0o600)
        self.srv.listen(64)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            conn.settimeout(CLIENT_TIMEOUT_S)            # a half-open client cannot hold a thread for ever
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _read_request(conn: socket.socket) -> tuple:
        """(method, route, body) of one request; Refused (with its status) for one that is malformed or too large."""
        data = b""
        while b"\r\n\r\n" not in data:
            if len(data) > MAX_HEAD:
                raise Refused(431, "Request Header Fields Too Large", f"a request's head is at most {MAX_HEAD} bytes")
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                raise Refused(408, "Request Timeout", f"no request within {CLIENT_TIMEOUT_S:g} s") from None
            if not chunk:
                raise ConnectionError("the client closed before its request was complete")
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ", 2)
        if len(parts) != 3:
            raise Refused(400, "Bad Request", "a request line is METHOD ROUTE VERSION")
        method, route, _ = parts
        headers = {k.strip().lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:])}
        try:
            length = int(headers.get("content-length") or 0)
        except ValueError:
            raise Refused(400, "Bad Request", "Content-Length is a whole number") from None
        if length < 0:
            raise Refused(400, "Bad Request", "Content-Length is not negative")
        if length > MAX_BODY:
            raise Refused(413, "Payload Too Large", f"a request's body is at most {MAX_BODY} bytes")
        while len(body) < length:
            try:
                chunk = conn.recv(min(1 << 20, length - len(body)))
            except socket.timeout:
                raise Refused(408, "Request Timeout", f"the body stalled for {CLIENT_TIMEOUT_S:g} s") from None
            if not chunk:
                raise ConnectionError("the client closed before its body was complete")
            body += chunk
        return method, route, body[:length]

    @staticmethod
    def _reply(conn: socket.socket, status: int, reason: str, body: bytes) -> None:
        conn.sendall(f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                     f"Connection: close\r\n\r\n".encode() + body)

    def _handle(self, conn: socket.socket) -> None:
        t0 = time.time()
        entry: dict = {"wall": round(t0, 3)}
        try:
            method, route, body = self._read_request(conn)
            entry.update(method=method, route=route, request_bytes=len(body))
            if (method, route) == ("POST", "/v1/engine"):
                try:
                    entry["methods"] = [c.get("method") for c in json.loads(body).get("calls", [])]
                except (ValueError, AttributeError):
                    entry["methods"] = None
            if (method, route) not in ROUTES:
                status, reason = 404, "Not Found"
                answer = json.dumps({"error": {"type": "not_found", "message": "the planner service answers GET "
                                               "/v1/ready and POST /v1/engine"}}).encode()
            else:
                up = http.client.HTTPConnection(*self.upstream, timeout=UPSTREAM_TIMEOUT_S)
                try:
                    up.request(method, route, body=body if method == "POST" else None,
                               headers={"Content-Type": "application/json",
                                        **({"Authorization": f"Bearer {self.token}"} if self.token else {})})
                    resp = up.getresponse()
                    status, reason, answer = resp.status, resp.reason, resp.read()
                finally:
                    up.close()
            entry.update(status=status, response_bytes=len(answer))
            try:
                found = json.loads(answer)
                entry["session"] = found.get("session")
                ans = found.get("answer") or {}
                if isinstance(ans, dict):
                    entry["engine_s"] = (ans.get("timing_s") or {}).get("total")
                    if ans.get("error"):
                        entry["engine_error"] = {k: ans["error"].get(k) for k in ("index", "method", "type")}
                if found.get("error"):
                    entry["error"] = found["error"]
            except (ValueError, AttributeError):
                pass
            self._reply(conn, status, reason, answer)
        except Refused as e:                             # answered, never forwarded
            entry.update(status=e.status, error={"type": "refused", "message": str(e)})
            try:
                self._reply(conn, e.status, e.reason, json.dumps({"error": {"type": "refused",
                                                                            "message": str(e)}}).encode())
            except OSError:
                pass
        except Exception as e:                           # noqa: BLE001 -- logged; the client sees its socket close
            entry["proxy_error"] = repr(e)
        finally:
            try:
                conn.close()
            except OSError:
                pass
            entry["latency_s"] = round(time.time() - t0, 4)
            with self.lock:
                self.calls += 1
                if not self.log.closed:
                    self.log.write(json.dumps(entry) + "\n")
                    self.log.flush()

    def close(self) -> None:
        try:
            self.srv.close()
        except OSError:
            pass
        try:
            os.unlink(self.path)
        except OSError:
            pass
        with self.lock:
            if not self.log.closed:
                self.log.close()


def summary(log_path: str) -> dict:
    """calls.jsonl in numbers: calls, by route and method, errors, latency and engine time (median, p95, max)."""
    rows = []
    if os.path.exists(log_path):
        rows = [json.loads(line) for line in open(log_path) if line.strip()]

    def stats(xs):
        xs = sorted(x for x in xs if x is not None)
        if not xs:
            return None
        return {"n": len(xs), "median": round(xs[len(xs) // 2], 4), "p95": round(xs[min(len(xs) - 1,
                int(0.95 * len(xs)))], 4), "max": round(xs[-1], 4), "sum": round(sum(xs), 3)}
    methods: dict = {}
    for row in rows:
        for m in row.get("methods") or []:
            methods[m] = methods.get(m, 0) + 1
    return {"calls": len(rows), "ready": sum(1 for r in rows if r.get("route") == "/v1/ready"),
            "engine": sum(1 for r in rows if r.get("route") == "/v1/engine"), "methods": methods,
            "errors": sum(1 for r in rows if r.get("status") != 200 or r.get("engine_error") or r.get("proxy_error")),
            "latency_s": stats([r.get("latency_s") for r in rows]),
            "engine_s": stats([r.get("engine_s") for r in rows])}


__all__ = ["ORA_FILES", "PIN", "Proxy", "Refused", "Service", "arm_bases", "assemble", "check", "gpu_memory_mib",
           "group_pids", "ora_files", "robot_file", "root", "sandbox_binds", "summary"]
