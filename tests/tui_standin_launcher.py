"""A stand-in for scripts/agent_run_real.py in the terminal UI's session tests (tests/test_tui.py): no simulator, no
sandbox, no model. It takes the launcher's --sim, --seed and --tag, writes the files the UI reads in the launcher's
layout ($TUI_STANDIN_RUNS/<tag>/: meta.json, steer/inbox.jsonl and steer/control.jsonl, pi/rpc.jsonl), and plays a
scripted agent: a prompt and a first reply, then each operator message delivered into the session and answered, until
the control file says `end` (or --seconds pass); then meta.json says done (end_reason operator_end) and it exits."""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seconds", type=float, default=60.0)
    a, _ = ap.parse_known_args()
    run = os.path.join(os.environ["TUI_STANDIN_RUNS"], a.tag)
    os.makedirs(os.path.join(run, "steer"))
    os.makedirs(os.path.join(run, "pi"))
    for name in ("inbox.jsonl", "control.jsonl"):
        open(os.path.join(run, "steer", name), "w").close()
    t0 = time.time()
    meta = {"tag": a.tag, "task": a.sim, "real": False, "sim": {"scene": a.sim, "seed": a.seed}, "agent": "standin",
            "instruction": f"stand-in episode, seed {a.seed}", "state": "running", "agent_started_wall": t0,
            "started_utc": "2026-12-04T00:00:00Z", "limits": {"wall_s": a.seconds}}

    def write_meta():
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump(meta, f)

    rpc = open(os.path.join(run, "pi", "rpc.jsonl"), "a")

    def say(msg):
        rpc.write(json.dumps({"wall": round(time.time(), 3), "in": msg}) + "\n")
        rpc.flush()

    def reply(text):
        say({"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": text}],
                                                "usage": {"input": 10, "output": 5}, "stopReason": "stop"}})

    write_meta()
    say({"type": "agent_start"})
    say({"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "Do the task."}]}})
    reply(f"seed {a.seed}: looking at the bowls")
    say({"type": "agent_end"})
    say({"type": "agent_settled"})
    pos = {"inbox.jsonl": 0, "control.jsonl": 0}

    def new(name):
        with open(os.path.join(run, "steer", name), "rb") as f:
            f.seek(pos[name])
            data = f.read()
        lines = data.split(b"\n")[:-1]
        pos[name] += sum(len(x) + 1 for x in lines)
        return [json.loads(x) for x in lines if x.strip()]

    end = None
    n = 0
    while time.time() - t0 < a.seconds and end is None:
        for m in new("inbox.jsonl"):
            n += 1
            say({"type": "message_end", "message": {"role": "custom", "customType": "ora-async-pi.report",
                                                    "content": [{"type": "text", "text": m["text"]}],
                                                    "details": {"ora_async_pi": {"id": n, "source": "operator"}}}})
            reply(f"ok: {m['text']}")
        for c in new("control.jsonl"):
            if c.get("op") == "end":
                end = "operator_end"
        time.sleep(0.05)
    meta.update(state="done", end_reason=end or "wall_limit", verdict={"success": False, "held": 3, "measured": 6})
    write_meta()


if __name__ == "__main__":
    main()
