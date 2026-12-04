"""--context vnext (docs/SPEC.md 6.1, Phase 3d): ORA's Context vNext ages old tool output in what each model request
carries, through the Pi extension scripts/agent/pi_context_vnext.js. This is the host side: which of ORA's files the
extension imports, checked and bound into the sandbox, and the configuration it runs with.

ORA's files are never copied into this repository. Each is read from the pinned ORA checkout ($ORA_PIN, the pin of
tasks/ora_pin.py) and bound read-only, file by file, at SANDBOX_ROOT/<its path in ORA>, after its sha256 is checked
against ORA_FILES (as scripts/planner_service.py binds the planner's). The list is the import closure of the three
modules the extension loads (ORA_MODULES: the engine fold.ts, the timeline model model.ts and the Pi view play.ts),
measured by loading them under a module load hook (tests/test_context_vnext.py, which also runs Pi on a directory
holding only these files): 18 TypeScript files. play.ts takes its image size reader from ORA's benchmark adapter
(core.ts), and with it come core.ts's own imports (the run-history writer history.ts, the provider continuation
modules, limits, canonical JSON): loaded, never called. Plus ora-pi's package.json, which makes Node read the .ts files
as ES modules, and the scheme file.

The configuration is ORA's own: `policy.context_vnext` of the scheme context_vnext_keep (SCHEME), as ORA's plans carry
it, read from that file and validated by ORA's config.ts in the extension. The scheme's prompt text (vnext-keep.md) is
not used: no ORA text is put in front of the model. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

#: The pinned ORA (tasks/ora_pin.py PIN) the files below were checked at.
PIN = "ad39f728e9a115f4816f291d2416a262864e770a"
#: Where the files are in the sandbox: SANDBOX_ROOT/<ORA's path>.
SANDBOX_ROOT = "/opt/harness/ora-vnext"
VNEXT = "ora-pi/src/context/vnext"
#: The scheme whose `policy.context_vnext` the extension runs with.
SCHEME = "ora/policy/context_schemes/vnext-keep.json"
#: The modules the extension loads (scripts/agent/pi_context_vnext.js ORA_MODULES), by ORA's path.
ORA_MODULES = {"fold": f"{VNEXT}/fold.ts", "model": f"{VNEXT}/model.ts", "play": f"{VNEXT}/play.ts"}
#: {ORA's path: sha256 at PIN}: the closure of ORA_MODULES, ora-pi's package.json and the scheme.
ORA_FILES = {
    "ora-pi/package.json": "fd92828a8872e22a772890f90ec74dc2edddd232d976602b9b1b3362be524a3a",
    f"{VNEXT}/aging.ts": "ef37346dadecf7ac1e88cd7c4a890fd33732f566a9df053245aed7bed69659cf",
    f"{VNEXT}/config.ts": "79a9551265ce8be3af39e4b4ef4d45a9c37a074db146acf5c4857eaf7e5561f2",
    f"{VNEXT}/core.ts": "b6e70a267bf41abd651796a8b859531401628bcf07a1cfef100f15816b0a6d42",
    f"{VNEXT}/fold.ts": "135305ac95713b11ec1de2233f5b3731ce34a35bab828ba9b8b57abeb9877fa7",
    f"{VNEXT}/history.ts": "2f65c3387bed47686e316c097e4c7a09918e77a35176837561666ff948acb9ba",
    f"{VNEXT}/measure.ts": "33738bbf8b62d58fa350c7a65a924b65d78378a3505eeeabeeeedbc40770f276",
    f"{VNEXT}/model.ts": "2fc473903c84721ab564c6065495320f25c4301ec0d778b9c1a8f8441648ecb5",
    f"{VNEXT}/play.ts": "ee0de29ee59980b85ace3109fede54e33de4e82f30fb01b0b9f8d3595fc89209",
    f"{VNEXT}/receipt.ts": "e97eba9749b786feea2dcd4526a910949fd7603e71f288dbd31551156e12d89c",
    f"{VNEXT}/text.ts": "0d386bacbcf30358a1cb159f2e7d34635e78ca3d0c2a11716cb672c9d4331310",
    "ora-pi/src/context/canonical.ts": "773e23b329cd85d3f09a6f151ea51e5fd3e2ce489d7d4e2ea1272a76df4f813c",
    "ora-pi/src/context/continuation.ts": "9d952ea8dcc66115db9318079bf69b800434f8229dac659775b9ddfec4b0300f",
    "ora-pi/src/context/limits.ts": "e1e7554cd9c40163e2bc6c926213deaa789df06fac45559637484dc66d091f6b",
    "ora-pi/src/context/pyutil.ts": "99de1583c183b6eb0ed960fb2cf2097ce642f4473e36def55de8170fbd89b396",
    "ora-pi/src/core/continuations.ts": "c7f96ea967b757714c1af8835b90be14fb4968846149b22c6e17fe374f39c5bf",
    "ora-pi/src/provider/continuation.ts": "db95ef5e10db5c7fdcd59029ed2a32dff579feb6ad4ae76c1d2b34ff00cde242",
    "ora-pi/src/provider/py.ts": "a71e4cca9ece1b9997fc8903c7e85125d05ffbbee20ed36d07ffdaadbd7a873c",
    "ora-pi/src/pyjson.ts": "53f8dd550bcdcb486bb61bd2a5755a5692e902126b6934c3dea7f49f1951a94a",
    SCHEME: "a9033a454852f7a0d6c1eb579fa14deb0d33a7f6d298e059f2d5cbc28b9b0065",
}


def root() -> str:
    """The pinned ORA checkout: $ORA_PIN, else $ROBOT_HOME/ora-pin (tasks/ora_pin.py root)."""
    path = os.environ.get("ORA_PIN") or os.path.join(os.environ.get("ROBOT_HOME", os.path.expanduser("~/robot-cell")),
                                                     "ora-pin")
    return os.path.abspath(os.path.expanduser(path))


def ora_files(root_dir: str | None = None) -> dict:
    """{ORA's path: the file in the checkout}, each checked against ORA_FILES' sha256 (RuntimeError on a missing or
    different file)."""
    root_dir = root_dir or root()
    found = {}
    for rel, sha in ORA_FILES.items():
        path = os.path.join(root_dir, rel)
        try:
            data = open(path, "rb").read()
        except OSError as e:
            raise RuntimeError(f"ORA's {rel} is not in {root_dir}: set ORA_PIN to a checkout of ORA at {PIN[:9]} "
                               f"(docs/ORA-PIN.md): {e}") from None
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise RuntimeError(f"ORA's {rel} in {root_dir} is not the file --context vnext was checked with "
                               f"(sha256 {got[:12]}, expected {sha[:12]}; ORA at {PIN[:9]})")
        found[rel] = path
    return found


def sandbox_binds(root_dir: str | None = None) -> list:
    """bwrap arguments binding each of ORA's files read-only at SANDBOX_ROOT/<its path>."""
    return [x for rel, src in ora_files(root_dir).items() for x in ("--ro-bind", src, f"{SANDBOX_ROOT}/{rel}")]


def assemble(dest: str, root_dir: str | None = None) -> str:
    """ORA's files as the sandbox has them, outside it (tests, the decision replay): each copied to dest/<its path in
    ORA> after its check. Returns dest, to use as the extension's ORA_PI_VNEXT_ROOT."""
    for rel, src in ora_files(root_dir).items():
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(dest, rel))
    return dest


def config(root_dir: str | None = None) -> dict:
    """The scheme's `policy.context_vnext`, as the extension reads it (from the checked file)."""
    with open(ora_files(root_dir)[SCHEME]) as f:
        return json.load(f)["policy"]["context_vnext"]


def extension_env(context_window: int, max_tokens: int, root_dir: str | None = None) -> dict:
    """The extension's environment: where ORA's files are, the scheme, and the model's limits (its hard input limit
    is context_window - max_tokens - 2048, as ORA's Pi view computes it)."""
    return {"ORA_PI_VNEXT_ROOT": root_dir or SANDBOX_ROOT,
            "ORA_PI_VNEXT_SCHEME": f"{root_dir or SANDBOX_ROOT}/{SCHEME}",
            "ORA_PI_CONTEXT_WINDOW": str(int(context_window)), "ORA_PI_MAX_TOKENS": str(int(max_tokens))}


def meta(context_window: int, max_tokens: int, root_dir: str | None = None) -> dict:
    """meta.json's record of the setting: the pin, the files and their sha256, the scheme and its configuration."""
    return {"setting": "vnext", "extension": "scripts/agent/pi_context_vnext.js", "ora_pin": PIN,
            "scheme": SCHEME, "scheme_sha256": ORA_FILES[SCHEME], "config": config(root_dir),
            "context_window": int(context_window), "max_tokens": int(max_tokens),
            "images": "vnext: keep.images older_line (an image of an aged exchange becomes a line naming its file)",
            "ora_files": dict(ORA_FILES), "sandbox_root": SANDBOX_ROOT}


__all__ = ["ORA_FILES", "ORA_MODULES", "PIN", "SANDBOX_ROOT", "SCHEME", "assemble", "config", "extension_env",
           "meta", "ora_files", "root", "sandbox_binds"]
