"""A scripted stand-in for the profile (scripts/profile_run.py): no model and no sandbox. It runs a few kernel calls
against a simulated station, as an agent would, so that a run directory has actions queued ahead whose numbers can be
counted by hand:

    python scripts/standin_queue.py --tag d-standin-queue-01                 # realtime (the wall clock), pick_cube

The episode, in RUNS/<tag>/ (agent_run_real.py's layout, the parts the profile reads):
1. robotd on the scene (agent_run_real.py's start_sim_robotd: --realtime unless --lockstep, recording into
   robotd-sim/); the resident kernel (python -m robot.kernel) in RUN/workspace with the push's directory
   (ROBOT_KERNEL_EVENTS=RUN/workspace/.robot/events, so its journal is RUN/workspace/.robot/events/queue.jsonl) and
   ROBOT_KERNEL_STAGGER, on a socket of its own;
2. call 1: kernel.queue(a long move of the left arm), then three short moves queued behind it (they start as the
   one before ends: queued ahead);
3. call 2: waits for the last of them; then, after --idle-s with the arms holding, call 3: kernel.start(a move)
   (not queued: a boundary with the arms idle), kernel.queue(an action that raises before any motion) and one more
   behind it, which is dropped;
4. the kernel stopped, robotd's success check (verdict.json), meta.json (agent "standin-queue", staggered), and
   scripts/run_log.py's slice of robotd's recording.

Expected from the journal: 6 actions started, 5 boundaries, 4 queued ahead (three short moves and the failing one),
1 dropped; gaps at the three queued boundaries short, at the fourth about --idle-s, none at the fifth (the failing
action sends no command). The arms move only in the left arm's free space above its start (a few cm).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import agent_run as ar                                   # noqa: E402
import agent_run_real as arr                             # noqa: E402
import run_log                                           # noqa: E402

CALL_1 = """
r = robot.connect()
T0 = r.T('left')
def at(dy=0.0, dz=0.0):
    T = T0.copy(); T[1, 3] += dy; T[2, 3] += dz
    return T
def long_move(r):
    r.move(at(dy=-0.06, dz=0.04), ee='left', duration={long_s})
def short_1(r):
    r.move(at(dy=-0.03, dz=0.06), ee='left', duration={short_s})
def short_2(r):
    r.move(at(dy=0.0, dz=0.04), ee='left', duration={short_s})
def short_3(r):
    r.move(at(dy=-0.03, dz=0.02), ee='left', duration={short_s})
kernel.queue(long_move)
kernel.queue(short_1)
kernel.queue(short_2)
last = kernel.queue(short_3)
print('queued:', [a.name for a in kernel.queued()])
"""
CALL_2 = """
print(last.name, 'ended on its own:', last.wait(60))
"""
CALL_3 = """
import time
def back(r):
    r.move(at(), ee='left', duration={short_s})
def fails(r):
    raise RuntimeError('a precondition that does not hold: nothing moves')
def never(r):
    r.move(at(dz=0.05), ee='left', duration={short_s})
kernel.start(back)
f = kernel.queue(fails)
n = kernel.queue(never)
print(f.name, 'ended on its own:', f.wait(30))
time.sleep(0.2)
print('behind it:', n.name, n.status())
"""


def kernel_call(code: str, env: dict, cwd: str, log) -> int:
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "robot.kernel"], input=code, text=True, env=env, cwd=cwd,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    log.write(f"--- call at {t:.3f} (exit {p.returncode}, {time.time() - t:.2f} s)\n{p.stdout}\n")
    log.flush()
    return p.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="run directory name under " + ar.RUNS)
    ap.add_argument("--sim", default="pick_cube", help="the scene (tasks/yam_station.py)")
    ap.add_argument("--lockstep", action="store_true", help="lockstep instead of the wall clock")
    ap.add_argument("--long-s", type=float, default=4.0, help="the first move's duration")
    ap.add_argument("--short-s", type=float, default=1.0, help="the short moves' duration")
    ap.add_argument("--idle-s", type=float, default=2.0, help="the arms holding before call 3")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    run = os.path.join(ar.RUNS, a.tag)
    if os.path.exists(run):
        ap.error(f"{run} exists: pick another --tag")
    os.makedirs(os.path.join(run, "logs"))
    ws = os.path.join(run, "workspace")
    events = os.path.join(ws, ".robot", "events")
    os.makedirs(events)
    sim = types.SimpleNamespace(sim=a.sim, seed=None, lockstep=a.lockstep, scene_arg=[], separation_fine=None,
                                gpu=a.gpu)
    proc, ctl, addr = arr.start_sim_robotd(sim, run)
    record = os.path.join(run, "robotd-sim")
    req = os.path.join(record, "requests.jsonl")
    offset = os.path.getsize(req) if os.path.exists(req) else 0
    sock = f"/tmp/robot-kernel-{os.getuid()}-{a.tag[:40]}.sock"
    env = dict(os.environ, PYTHONPATH=ROOT, ROBOT_ADDR=addr, ROBOT_KERNEL_SOCK=sock, ROBOT_KERNEL_EVENTS=events,
               ROBOT_KERNEL_STAGGER="1", MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    clock = "lockstep" if a.lockstep else "realtime"
    meta = {"schema": "robotapi.agent-run.v1", "tag": a.tag, "task": a.sim, "real": False, "staggered": True,
            "sim": {"scene": a.sim, "seed": None, "clock": clock, "scene_args": [], "gpu": a.gpu},
            "agent": "standin-queue", "clock": clock, "repo": ar.repo_state(), "host": os.uname().nodename,
            "robotd": {"addr": addr, "record": record, "requests_offset": offset},
            "standin_queue": {"long_s": a.long_s, "short_s": a.short_s, "idle_s": a.idle_s},
            "state": "running", "started_utc": ar.utc(), "notes": []}
    notes = meta["notes"]
    fmt = {"long_s": a.long_s, "short_s": a.short_s}
    t_agent = time.time()
    meta.update(agent_started_utc=ar.utc(t_agent), agent_started_wall=round(t_agent, 3))   # whole seconds, and exact
    rc = []
    with open(os.path.join(run, "logs", "kernel-calls.log"), "w") as log:
        try:
            rc.append(kernel_call(CALL_1.format(**fmt), env, ws, log))
            rc.append(kernel_call(CALL_2, env, ws, log))
            time.sleep(a.idle_s)
            rc.append(kernel_call(CALL_3.format(**fmt), env, ws, log))
            time.sleep(1.0)                              # the last reports
        finally:
            subprocess.run([sys.executable, "-m", "robot.kernel", "--stop"], env=env, cwd=ws, timeout=60,
                           stdout=log, stderr=subprocess.STDOUT)
    t_end = time.time()
    meta.update(agent_ended_utc=ar.utc(t_end), agent_wall_s=round(t_end - t_agent, 1),
                end_reason="agent_exit", calls_exit=rc)
    task = arr.sim_task(a.sim)
    verdict = arr.sim_verdict(task, run, proc, ctl, record, offset, t_agent, notes)
    arr.stop_sim_robotd(proc, ctl, notes)
    meta.update(state="done", ended_utc=ar.utc(), verdict=(verdict or {}).get("verdict"))
    ar.write_json(os.path.join(run, "meta.json"), meta)
    info = run_log.bundle(run, wait_s=30.0, quiet=True)
    print(f"robotd/: {info.get('requests')} requests, complete {info.get('complete')}")
    print(f"calls exit {rc}; run dir: {run}")
    return 0 if all(x == 0 for x in rc) else 1


if __name__ == "__main__":
    sys.exit(main())
