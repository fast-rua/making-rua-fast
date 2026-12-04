"""Dump a Pi session (pi/session.jsonl) as plain text: the agent's text, its tool calls (code) and the tool results,
truncated. Offline analysis only (scripts/diag)."""
from __future__ import annotations

import json
import sys


def text_of(content, limit):
    out = []
    for c in content if isinstance(content, list) else [content]:
        if isinstance(c, str):
            out.append(c)
        elif c.get("type") == "text":
            out.append(c["text"])
        elif c.get("type") == "thinking":
            out.append("[thinking] " + c.get("thinking", ""))
        elif c.get("type") == "toolCall":
            args = c.get("arguments") or {}
            body = args.get("command") or args.get("content") or json.dumps(args)
            out.append(f"[call {c.get('name')} id={c.get('id')}]\n{body}")
        elif c.get("type") == "image":
            out.append("[image]")
    s = "\n".join(out)
    return s if len(s) <= limit else s[:limit] + f"... [{len(s) - limit} more]"


def main(path, limit_result=1500, limit_msg=20000):
    for line in open(path):
        d = json.loads(line)
        if d.get("type") != "message":
            continue
        m = d["message"]
        role = m.get("role")
        if role == "system":
            continue
        lim = limit_result if role in ("toolResult", "user") else limit_msg
        print(f"\n===== {d['timestamp']} {role}")
        print(text_of(m.get("content"), lim))


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
