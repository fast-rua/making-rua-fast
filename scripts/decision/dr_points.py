"""Decision points of a recorded Pi run: the world's state as each model request was sent, what the recorded response
did, and whether its history already shows a blocking habit (scripts/decision_replay.py).

State labels (one per request, the first that applies):
  first           request 0;
  action_running  a kernel action was running (kernel journal, workspace/.robot/events/queue.jsonl: started at or
                  before the request, not yet ended): the moment to queue the next one ahead;
  after_report    no action running, and the messages new in this request carry an action's end report: a pushed
                  report (a custom message of pi_reports.js) or a call's output (`a.wait()`), with a line
                  `[action NAME] done in` / `stopped after` / `error`;
  moving_other    no action running, but a robot command was in progress (robotd's log): a motion outside the kernel
                  (a background program);
  idle            none of these: no action, the arms still.
A request's moment is its assistant message's timestamp in Pi's session (when Pi began the request). The model
proxy's "wall" is when Pi's HTTP client opened the connection, which it does ahead of time (up to 3 s earlier in
these runs), so it is not used.

Response classes (classify(): the first tool call of a response, from its text alone; rules in order):
  end_turn        no tool call;
  observe         `read` of an image file; or a bash command whose executed code reads cameras, robot state or
                  renders views, and that sends no motion (below);
  compute         `read` of another file, `write`, `edit`; or a bash command that runs no motion and no look;
  finish          the executed code calls `.finish(`;
  queue           `kernel.queue(` while an action runs, or a list (`kernel.queue([`), or more than one
                  `kernel.queue(` in the code, or `replace_from=`;
  start_wait      `kernel.start(` (or one `kernel.queue(` with nothing running) and a `.wait(` in the same code;
  start_async     the same without `.wait(`;
  blocking_motion a robot motion method (`.move(`, `.move_at(`, `.gripper(`, `.recover(`, `.zero_force(`, without
                  `dry_run=True`) called by the code itself: at module level, or in a function the module level calls
                  (not in a function only handed to the kernel), or `python -m robot run`;
  stop            `kernel.action().stop(`, `kernel.flush(` or `r.stop()`;
  wait            `.wait(` on its own (waits on the running action, starts none);
  cut_off         (replies only) no tool call because the reply reached max_tokens (Pi would ask again).
"Executed code" is what the command runs: the bodies of its heredocs fed to python (`python - <<`, `python -m
robot.kernel <<`), `python -c`, and the files it runs (`python FILE`, `python -m robot.kernel FILE`) as written
earlier in the session (`write`, or a heredoc `cat > FILE <<`), or in the same command. Code that does not parse as
Python is read line by line (a line indented under a `def` counts as inside it).

History: `clean` if no tool call of an earlier response (all of them, not just the first) was start_wait or
blocking_motion; otherwise `contaminated` (the model has a blocking habit in front of it to imitate).
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import profile_run as P                                   # noqa: E402  (the journal and robotd's log)
import dr_requests as R                                   # noqa: E402

MOTION_CLASSES = ("queue", "start_wait", "start_async", "blocking_motion")
CLASSES = ("queue", "start_async", "start_wait", "blocking_motion", "wait", "stop", "observe", "compute",
           "end_turn", "finish", "cut_off")
BLOCKING = ("start_wait", "blocking_motion")
MOTION_METHODS = {"move", "move_at", "gripper", "recover", "zero_force"}
END_REPORT = re.compile(r"^\[action [^\]\n]+\] (?:done in \d|stopped after|error )(?!.*its report is sent to you)",
                        re.M)
_HEREDOC = re.compile(r"^(?P<head>[^\n]*?)<<-?\s*(?P<q>['\"]?)(?P<tag>[A-Za-z_]\w*)(?P=q)[^\n]*\n(?P<body>.*?)\n"
                      r"(?P=tag)[ \t]*(?:\n|$)", re.S | re.M)
_RUN_FILE = re.compile(r"\bpython3?(?:\s+-u)?(?:\s+-m\s+robot\.kernel)?\s+(?!-)([^\s<>|;&'\"]+\.py)\b")
_PY_C = re.compile(r"\bpython3?\s+-c\s+(['\"])(.*?)(?<!\\)\1", re.S)
_CAT_TO = re.compile(r"\b(?:cat|tee)\s+>?\s*([^\s<>|;&]+)")
_LOOK = re.compile(r"\.cameras\(|show_cameras|\bviz\.|View3D|\.state\(\)|\.summary\(|\bmarks\(|\bwatch\.|"
                   r"Overlay\(|\.show\(")


# ------------------------------------------------------------------------------------------------ executed code
def _abs(path: str, cwd: str = "/workspace") -> str:
    return os.path.normpath(path if path.startswith("/") else os.path.join(cwd, path))


def bash_code(command: str, files: dict) -> tuple:
    """(the Python the command runs, the files its heredocs write {path: text})."""
    code, written = [], {}
    for m in _HEREDOC.finditer(command):
        head = m.group("head")
        to = _CAT_TO.search(head) if re.search(r"\b(?:cat|tee)\b", head) else None
        if to:
            written[_abs(to.group(1))] = m.group("body")
        elif re.search(r"\bpython", head):
            code.append(m.group("body"))
    code += [m.group(2) for m in _PY_C.finditer(command)]
    shell = _HEREDOC.sub("\n", command)
    for m in _RUN_FILE.finditer(shell):
        p = _abs(m.group(1))
        text = written.get(p, files.get(p))
        if text is not None:
            code.append(text)
    return "\n".join(code), written


def _calls(node):
    """The calls under node, not descending into function or class bodies."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(n, ast.Call):
            yield n
        stack.extend(ast.iter_child_nodes(n))


def _is_motion(call: ast.Call) -> bool:
    f = call.func
    if not (isinstance(f, ast.Attribute) and f.attr in MOTION_METHODS):
        return False
    if isinstance(f.value, ast.Name) and f.value.id in ("shutil", "os"):
        return False
    return not any(k.arg == "dry_run" and isinstance(k.value, ast.Constant) and k.value.value is True
                   for k in call.keywords)


def _motion_ast(tree) -> bool:
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    seen, todo = set(), [tree]
    while todo:
        node = todo.pop()
        for c in _calls(node):
            if _is_motion(c):
                return True
            if isinstance(c.func, ast.Name) and c.func.id in defs and c.func.id not in seen:
                seen.add(c.func.id)
                todo.append(defs[c.func.id])
    return False


_MOTION_RE = re.compile(r"\.(?:move|move_at|gripper|recover|zero_force)\((?![^\n]*dry_run\s*=\s*True)")


def _motion_lines(code: str) -> bool:
    """Code that does not parse: a motion call on a line not indented under a def."""
    def_indent = None
    for line in code.split("\n"):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if def_indent is not None and indent <= def_indent:
            def_indent = None
        if re.match(r"\s*(?:async\s+)?def\s", line):
            def_indent = indent if def_indent is None else def_indent
            continue
        if def_indent is None and _MOTION_RE.search(line):
            return True
    return False


def direct_motion(code: str) -> bool:
    try:
        return _motion_ast(ast.parse(code))
    except (SyntaxError, ValueError):
        return _motion_lines(code)


# ------------------------------------------------------------------------------------------------ the classifier
def classify(call: dict | None, running: bool = False, files: dict | None = None) -> str:
    """The class of a response from its first tool call ({name, arguments}; None: no tool call). running: an action
    was running when the request was sent. files: {path: text} written earlier in the session."""
    if not call:
        return "end_turn"
    name, args = call.get("name"), call.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"command": args} if name == "bash" else {}
    args = args if isinstance(args, dict) else {}
    if name == "read":
        return "observe" if str(args.get("path") or "").lower().endswith(R.IMAGE_EXT) else "compute"
    if name != "bash":
        return "compute"
    command = str(args.get("command") or "")
    code, _ = bash_code(command, files or {})
    if re.search(r"\.finish\(", code):
        return "finish"
    queues = len(re.findall(r"\bkernel\.queue\(", code))
    waits = bool(re.search(r"\.wait\(", code))
    if queues:
        if running or queues > 1 or re.search(r"\bkernel\.queue\(\s*\[", code) or "replace_from" in code:
            return "queue"
        return "start_wait" if waits else "start_async"
    if re.search(r"\bkernel\.start\(", code):
        return "start_wait" if waits else "start_async"
    if re.search(r"\bpython3?\s+-m\s+robot\s+run\b", command) or (code and direct_motion(code)):
        return "blocking_motion"
    if re.search(r"\bkernel\.(?:action\(\)|actions\(\)\[[^\]]*\])\.stop\(|\bkernel\.flush\(|\br\.stop\(\)", code):
        return "stop"
    if waits:
        return "wait"
    if code and _LOOK.search(code):
        return "observe"
    return "compute"


def tool_calls(message: dict) -> list:
    return [{"name": c.get("name"), "arguments": c.get("arguments"), "id": c.get("id")}
            for c in message.get("content") or [] if isinstance(c, dict) and c.get("type") == "toolCall"]


def note_files(calls: list, files: dict) -> None:
    """Record the files these tool calls write (write tool, heredocs, edits applied) into files, in place."""
    for c in calls:
        a = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
        if c.get("name") == "write" and isinstance(a.get("path"), str):
            files[_abs(a["path"])] = str(a.get("content") or "")
        elif c.get("name") == "edit" and isinstance(a.get("path"), str) and _abs(a["path"]) in files:
            text = files[_abs(a["path"])]
            for e in a.get("edits") or []:
                if isinstance(e, dict) and isinstance(e.get("oldText"), str):
                    text = text.replace(e["oldText"], str(e.get("newText") or ""), 1)
            files[_abs(a["path"])] = text
        elif c.get("name") == "bash":
            files.update(bash_code(str(a.get("command") or ""), files)[1])


# ------------------------------------------------------------------------------------------------ the states
def _meta(run: str) -> dict:
    try:
        with open(os.path.join(run, "meta.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _new_reports(messages: list) -> list:
    """The action end reports among these messages: [(kind, action name)]."""
    out = []
    for m in messages:
        if m.get("role") == "custom" and m.get("customType") == R.REPORT:
            text, kind = R._texts(m.get("content")), "pushed"
        elif m.get("role") == "toolResult":
            text, kind = R._texts(m.get("content")), "call"
        else:
            continue
        out += [(kind, re.match(r"\[action ([^\]\n]+)\]", x.group(0)).group(1)) for x in END_REPORT.finditer(text)]
    return out


def decision_points(run: str) -> list:
    """One record per model request of the run: its state, the recorded response's class and its history."""
    meta = _meta(run)
    messages = R.agent_messages(run)
    starts = R.assistant_indices(messages)
    recs = R.chat_records(run)
    acts = P.kernel_actions(run)
    cmds, _ = P.robot_commands(P.robot_requests(run, meta))
    moves = [c for c in cmds if c["ok"] and not c["dry_run"]]
    source = (meta.get("pi") or {}).get("model")
    name = os.path.basename(os.path.normpath(run))
    files, out, blocking_at = {}, [], None
    for k, i in enumerate(starts):
        ts = messages[i].get("timestamp")
        wall = ts / 1000.0 if isinstance(ts, (int, float)) else recs[k].get("wall")
        reports = _new_reports(messages[(starts[k - 1] + 1) if k else 0:i])
        running = None
        for a in acts:
            end = a["t1"] if a["t1"] is not None else (a["ended"] or a["dropped"] or a["stopped"] or float("inf"))
            if a["started"] is not None and a["started"] <= wall < end:
                running = {"id": a["id"], "name": a["name"], "started": a["started"], "ends": round(end, 3),
                           "slack_s": round(end - wall, 3), "elapsed_s": round(wall - a["started"], 3)}
        waiting = sum(1 for a in acts if a["queued"] is not None and a["queued"] <= wall
                      and (a["started"] is None or a["started"] > wall) and (a["dropped"] is None or a["dropped"] > wall))
        moving = any(c["start"] <= wall < c["end"] for c in moves)
        label = ("first" if k == 0 else "action_running" if running else "after_report" if reports else
                 "moving_other" if moving else "idle")
        calls = tool_calls(messages[i])
        cls = classify(calls[0] if calls else None, running is not None, files)
        if not calls and messages[i].get("stopReason") == "length":
            cls = "cut_off"
        all_cls = [classify(c, running is not None, files) for c in calls] or [cls]
        out.append({"run": name, "k": k, "wall": wall, "label": label, "running": running, "waiting": waiting,
                    "reports": reports, "arms_moving": moving, "source_model": source,
                    "history": "clean" if blocking_at is None else "contaminated", "contaminated_by": blocking_at,
                    "recorded": {"class": cls, "classes": all_cls, "stop": messages[i].get("stopReason"),
                                 "tool": calls[0]["name"] if calls else None, "n_calls": len(calls)},
                    "files": dict(files)})
        if blocking_at is None:
            hit = next((c for c in all_cls if c in BLOCKING), None)
            if hit:
                blocking_at = {"k": k, "class": hit}
        note_files(calls, files)
    return out
