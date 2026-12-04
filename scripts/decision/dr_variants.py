"""What a replay changes in a recorded request: the model (a Pi profile of scripts/agent_run_real.py) and the AGENTS.md
inside the system message, rebuilt by the real agents_md() with the run's own parameters and some flags toggled
(scripts/decision_replay.py). Everything else stays byte for byte.

AGENTS.md is rebuilt at the commit the run was made on (meta.json repo.commit; `git archive` of it, cached under
TREES), so that a later change to the manual or the template does not leak into a replay. Its parameters come from
the run: meta.json (instruction, limits, clock, agent start) and the launcher's own command line (robotd's log has it,
in the launcher's `hello`: --advice, --no-guidance, --no-time-facts, --no-push, --no-events, --exec, --streams-fps,
--wall-h, --playbook, --pipelined). agents_md_for() asserts that the recorded flags give the recorded text back,
byte for byte, before it builds a variant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TREES = os.environ.get("DECISION_REPLAY_TREES") or os.path.join(
    os.environ.get("ROBOT_HOME") or os.path.expanduser("~/robot-cell"), "tmp", "dr", "trees")
OPEN_TAG = '<project_instructions path="/workspace/AGENTS.md">\n'
CLOSE_TAG = "\n</project_instructions>"


def recorded_agents_md(system_text: str) -> str:
    """The AGENTS.md text Pi put in the system message (between its project_instructions tags)."""
    i = system_text.index(OPEN_TAG) + len(OPEN_TAG)
    j = system_text.index(CLOSE_TAG, i)
    return system_text[i:j]


def substitute(body: dict, old: str, new: str) -> dict:
    """body with the AGENTS.md text old replaced by new in its system message (exactly one occurrence)."""
    msgs = list(body["messages"])
    sys_i = next(i for i, m in enumerate(msgs) if m.get("role") == "system")
    text = msgs[sys_i]["content"]
    if text.count(old) != 1:
        raise ValueError(f"AGENTS.md occurs {text.count(old)} times in the system message")
    msgs[sys_i] = {**msgs[sys_i], "content": text.replace(old, new)}
    return {**body, "messages": msgs}


# ------------------------------------------------------------------------------------------------ the run's parameters
def launcher_argv(run: str) -> list | None:
    """The launcher's command line, from its hello in robotd's log (robotd/requests.jsonl)."""
    for name in ("robotd/requests.jsonl", "robotd-sim/requests.jsonl"):
        try:
            with open(os.path.join(run, name), errors="replace") as f:
                for line in f:
                    if "agent_run_real" not in line:
                        continue
                    try:
                        argv = ((json.loads(line).get("req") or {}).get("program") or {}).get("argv") or []
                    except ValueError:
                        continue
                    if any("agent_run_real" in str(x) for x in argv):
                        return [str(x) for x in argv]
        except OSError:
            continue
    return None


def _flags(argv: list) -> argparse.Namespace:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--agent", default="codex")
    ap.add_argument("--sim")
    ap.add_argument("--lockstep", action="store_true")
    ap.add_argument("--wall-h", type=float, default=1.0)
    ap.add_argument("--streams-fps", type=float, default=6.0)
    ap.add_argument("--mem-cap-gb", type=float, default=None)
    ap.add_argument("--mem-cap-process-gb", type=float, default=None)
    for flag in ("--advice", "--exec", "--no-guidance", "--no-time-facts", "--no-events", "--no-push", "--playbook"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--staggered", "--pipelined", action="store_true")
    for flag in ("--attach-views", "--vision"):                       # model-visible since 3a, 3e
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--attach-views-max", type=int, default=4)
    return ap.parse_known_args(argv[1:])[0]


def agents_md_params(run: str) -> dict:
    """agents_md()'s keyword arguments as the run's launcher called it."""
    with open(os.path.join(run, "meta.json")) as f:
        meta = json.load(f)
    argv = launcher_argv(run)
    if argv is None:
        raise ValueError(f"{run}: no launcher command line in robotd's log")
    a = _flags(argv)
    limits = meta.get("limits") or {}
    push = a.agent in ("codex", "pi") and not a.exec and not a.no_events and not a.no_push
    return {"instruction": meta["instruction"], "wall_h": a.wall_h,
            "started": f"{meta['agent_started_utc']} UTC",
            "memory": [a.mem_cap_process_gb or limits.get("process_memory_gb"), a.mem_cap_gb or limits.get("memory_gb")],
            "streams_fps": a.streams_fps, "advice": a.advice, "program_messages": not a.exec,
            "guidance": not a.no_guidance, "time_facts": not a.no_time_facts,
            "sim": ((meta.get("sim") or {}).get("clock") or ("lockstep" if a.lockstep else "realtime")) if a.sim else None,
            "push": push, "staggered": a.staggered, "playbook": a.playbook, "pi": a.agent in ("pi", "pi-standin"),
            # agents_md's later parameters, passed only when the run used them, so runs made before they existed
            # render at their own commit as they did
            **({"attach_views": a.attach_views_max} if a.attach_views else {}),
            **({"vision": True} if a.vision else {}),
            # the discipline as the run recorded it (meta.json, since it existed: on by default for Pi later)
            **({"discipline": True} if ((meta.get("agents_md") or {}).get("discipline")) else {}),
            **({"codex_rules": True} if ((meta.get("agents_md") or {}).get("codex_rules")) else {}),
            **({"task_in_prompt": True} if ((meta.get("agents_md") or {}).get("task_in_prompt")) else {})}


def tree(commit: str) -> str:
    """The repository at commit, unpacked once under TREES."""
    out = os.path.join(TREES, commit)
    if os.path.isdir(out):
        return out
    os.makedirs(TREES, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=commit[:12] + "-", dir=TREES)
    with tempfile.TemporaryFile(dir=TREES) as f:
        subprocess.run(["git", "-C", ROOT, "archive", "--format=tar", commit], stdout=f, check=True)
        f.seek(0)
        with tarfile.open(fileobj=f) as t:
            t.extractall(tmp, filter="data")
    os.replace(tmp, out)
    return out


PI_GUARD = '        assert "yield_time_ms" not in text and "Codex" not in text and "view_image" not in text\n'
_RENDER = r"""
import json, sys, types
root, unguarded = sys.argv[1], sys.argv[2] == "1"
sys.path[:0] = [root, root + "/scripts"]
path = root + "/scripts/agent_run_real.py"
src = open(path).read()
if unguarded:                       # agents_md's last check that no Codex tool is named, left out
    guard = sys.argv[3]
    assert src.count(guard) == 1, "the Pi guard of agents_md changed"
    src = src.replace(guard, "")
R = types.ModuleType("agent_run_real")
R.__file__ = path
exec(compile(src, path, "exec"), R.__dict__)
kw = json.loads(sys.stdin.read())
kw["memory"] = tuple(kw["memory"])
sys.stdout.write(json.dumps(R.agents_md(**kw)))
"""


def render(commit: str, params: dict, unguarded: bool = False) -> str:
    """agents_md(**params) as the code at commit writes it (in a subprocess, on that tree's modules). unguarded: with
    its final Pi check (PI_GUARD: no `yield_time_ms`, `Codex` or `view_image` in the text) left out, which is the only
    change; docs/AGENT_PLAYBOOK.md names `yield_time_ms` once, so agents_md(playbook=True, pi=True) fails that check."""
    root = tree(commit)
    env = {**os.environ, "PYTHONPATH": root}
    p = subprocess.run([sys.executable, "-c", _RENDER, root, "1" if unguarded else "0", PI_GUARD],
                       input=json.dumps(params), capture_output=True, text=True, env=env, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"agents_md at {commit[:10]} failed: {p.stderr[-2000:]}")
    return json.loads(p.stdout)


def agents_md_for(run: str, system_text: str, **toggles) -> tuple:
    """(recorded AGENTS.md, the variant with toggles applied (e.g. playbook=True), notes), after asserting that the
    recorded parameters give the recorded text back byte for byte (and that its SHA-256 is meta.json's). If the real
    agents_md refuses the variant at its Pi guard, the variant is built without that guard and notes say so."""
    with open(os.path.join(run, "meta.json")) as f:
        meta = json.load(f)
    commit = (meta.get("repo") or {}).get("commit")
    recorded = recorded_agents_md(system_text)
    want = (meta.get("agents_md") or {}).get("sha256")
    if want and hashlib.sha256(recorded.encode()).hexdigest() != want:
        raise AssertionError(f"{run}: the system message's AGENTS.md is not meta.json's ({want[:12]})")
    params = agents_md_params(run)
    if render(commit, params) != recorded:
        raise AssertionError(f"{run}: agents_md({params}) at {commit[:10]} does not give the recorded AGENTS.md back")
    unknown = set(toggles) - set(params)
    if unknown:
        raise ValueError(f"not agents_md parameters: {sorted(unknown)}")
    if not toggles or all(params[k] == v for k, v in toggles.items()):
        return recorded, recorded, {"commit": commit, "params": params}
    notes = {"commit": commit, "params": {**params, **toggles}}
    try:
        variant = render(commit, {**params, **toggles})
    except RuntimeError as e:
        if "AssertionError" not in str(e) or not params.get("pi"):
            raise
        variant = render(commit, {**params, **toggles}, unguarded=True)
        notes["guard_skipped"] = PI_GUARD.strip()
    return recorded, variant, notes


# ------------------------------------------------------------------------------------------------ models
def profiles() -> dict:
    """scripts/agent_run_real.py's PI_PROFILES (the profile names, models, endpoints and key files)."""
    sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT]
    import agent_run_real as R
    return R.PI_PROFILES


def profile_key(profile: dict) -> str:
    """The profile's API key (never printed or written)."""
    with open(os.path.expanduser(profile["key_file"])) as f:
        entry = json.load(f)[profile["key_name"]]
    key = entry["key"] if isinstance(entry, dict) else entry
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"no key under {profile['key_name']!r} in {profile['key_file']}")
    return key.strip()
