#!/usr/bin/env python3
"""Interactive / automated Shell Game dealer + runner on MuJoCo YAM station.

Launches `scripts/agent_run_real.py --sim shell_game --interactive`, streams the agent's
replies and tool calls, runs the smooth 50 Hz MuJoCo cover-and-shuffle animation over
robotd's privileged control socket when the agent is ready, and delivers the Round 2
prompt through `steer/inbox.jsonl`.

Usage (interactive — you control when to shuffle and can chat with the agent):
    export PYTHONPATH=$PWD MUJOCO_GL=egl          # from the repository root, the robot venv's Python
    python scripts/play_shell_game.py --seed 0 --swaps 5 --tag shell-game-01

Usage (fully automated smoke / benchmark trial):
    python scripts/play_shell_game.py --seed 0 --swaps 5 --auto --tag shell-game-auto-01
"""
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from robot import rpc
from tasks import shell_game as SG


def _send_steer(inbox_path: str, text: str) -> None:
    line = json.dumps({"text": text}, ensure_ascii=False) + "\n"
    with open(inbox_path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def _ctl_call(ctl_addr: str, req: dict) -> dict:
    conn = rpc.connect(ctl_addr)
    try:
        rpc.send(conn, req)
        rep = rpc.recv(conn)
    finally:
        conn.close()
    if not rep.get("ok"):
        raise RuntimeError(f"control error: {rep.get('error')}")
    return rep.get("result")


def _save_snapshot(robot_addr: str, out_png: str) -> bool:
    """Grab a side-by-side top + front snapshot (read-only client; never interrupts motion)."""
    try:
        import io
        from PIL import Image
        import robot

        r = robot.connect(robot_addr, name="shell_game_dealer_snap")
        try:
            fs = r.cameras(["top", "front"])
        finally:
            r.close()
        imgs = []
        for k in ("top", "front"):
            if k in fs and fs[k].rgb is not None:
                im = Image.fromarray(fs[k].rgb)
                im = im.resize((480, int(480 * im.height / im.width)))
                imgs.append(im)
        if not imgs:
            return False
        w = sum(im.width for im in imgs)
        h = max(im.height for im in imgs)
        canvas = Image.new("RGB", (w, h))
        x = 0
        for im in imgs:
            canvas.paste(im, (x, 0))
            x += im.width
        canvas.save(out_png)
        return True
    except Exception as e:
        print(f"[dealer] snapshot skipped ({e})", flush=True)
        return False


def run_shuffle(ctl_addr: str, seed: int, n_swaps: int, cover_s: float, swap_s: float,
                robot_addr: str | None = None, run_dir: str | None = None) -> dict:
    """Execute the smooth 50 Hz MuJoCo cover + swap animation over robotd's control socket."""
    frames, summary = SG.shuffle_keyframes(
        seed=seed, n_swaps=n_swaps, cover_s=cover_s, swap_s=swap_s, pause_s=0.25, dt=0.02,
    )
    if robot_addr and run_dir:
        _save_snapshot(robot_addr, os.path.join(run_dir, "shell_00_before_cover.png"))

    print(
        f"\n[dealer] >>> COVERING ball ({summary['initial_slot_name']}, {summary['target_cup']}) "
        f"and shuffling {n_swaps} swaps ({summary['duration_s']:.1f}s)...",
        flush=True,
    )
    print(f"[dealer]     swaps = {summary['swaps']}", flush=True)

    conn = rpc.connect(ctl_addr)
    try:
        t0 = time.monotonic()
        for k, (t_frame, poses) in enumerate(frames):
            now = time.monotonic() - t0
            if t_frame > now:
                time.sleep(t_frame - now)
            last = k == len(frames) - 1                  # the check counts only a shuffled game
            rpc.send(conn, {"op": "set_poses", "poses": poses,
                            **({"mark": {SG.SCENE: {"shuffled": True}}} if last else {})})
            rep = rpc.recv(conn)
            if not rep.get("ok"):
                raise RuntimeError(f"set_poses failed: {rep.get('error')}")
    finally:
        conn.close()

    if robot_addr and run_dir:
        _save_snapshot(robot_addr, os.path.join(run_dir, "shell_01_after_shuffle.png"))
        with open(os.path.join(run_dir, "shell_game_shuffle.json"), "w") as f:
            json.dump(summary, f, indent=2)

    print(
        f"[dealer] <<< SHUFFLE DONE! (secret ground truth: {summary['target_cup']} is now at "
        f"{summary['final_slot_name']} slot, xy={summary['final_ball_xy']})\n",
        flush=True,
    )
    return summary


class EventTailer:
    """Tails pi/rpc.jsonl and pi/driver.jsonl to display agent replies and detect turn completion."""

    def __init__(self, run_dir: str):
        self.rpc_path = os.path.join(run_dir, "pi", "rpc.jsonl")
        self.drv_path = os.path.join(run_dir, "pi", "driver.jsonl")
        self.rpc_pos = 0
        self.drv_pos = 0
        self.settled_runs = 0
        self.last_assistant_text = ""

    def poll(self) -> list[str]:
        events: list[str] = []
        if os.path.exists(self.rpc_path):
            with open(self.rpc_path, "rb") as f:
                f.seek(self.rpc_pos)
                data = f.read()
            while b"\n" in data:
                line, data = data.split(b"\n", 1)
                self.rpc_pos += len(line) + 1
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                ev = rec.get("in")
                if not isinstance(ev, dict):
                    continue
                t = ev.get("type")
                if t == "tool_execution_start":
                    name = ev.get("toolName")
                    args = ev.get("args") or {}
                    cmd = (args.get("command") or args.get("path") or "").strip().splitlines()
                    first = cmd[0][:90] if cmd else ""
                    print(f"[agent tool] {name}: {first}", flush=True)
                elif t == "message_end":
                    msg = ev.get("message") or {}
                    if msg.get("role") == "assistant":
                        parts = [
                            c.get("text", "")
                            for c in (msg.get("content") or [])
                            if isinstance(c, dict) and c.get("type") == "text"
                        ]
                        txt = "\n".join(p.strip() for p in parts if p.strip()).strip()
                        if txt:
                            self.last_assistant_text = txt
                            print(f"\n[agent says]\n{txt}\n", flush=True)
                elif t == "agent_end":
                    events.append("agent_end")

        if os.path.exists(self.drv_path):
            with open(self.drv_path, "rb") as f:
                f.seek(self.drv_pos)
                data = f.read()
            while b"\n" in data:
                line, data = data.split(b"\n", 1)
                self.drv_pos += len(line) + 1
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("type") in ("agent_settled", "agent_end"):
                    if rec.get("type") == "agent_settled":
                        self.settled_runs += 1
                        events.append("agent_settled")
        return events


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive / automated MuJoCo Shell Game runner")
    ap.add_argument("--seed", type=int, default=0, help="shell_game seed (initial ball slot + swap sequence)")
    ap.add_argument("--swaps", type=int, default=5, help="number of cup swaps during shuffle (default: 5)")
    ap.add_argument("--cover-s", type=float, default=1.4, help="seconds to cover the ball with its cup")
    ap.add_argument("--swap-s", type=float, default=1.4, help="seconds per cup swap")
    ap.add_argument("--tag", default=None, help="run tag under $ROBOT_HOME/agent-runs/")
    ap.add_argument("--auto", action="store_true", help="auto-shuffle as soon as Round 1 finishes (no stdin prompt)")
    ap.add_argument("--linger-s", type=float, default=None,
                    help="seconds to keep session open after agent turn (default: 30 in --auto, 600 interactive)")
    ap.add_argument("--wall-h", type=float, default=0.15, help="episode wall-clock cap in hours (default: 0.15 = 9 min)")
    ap.add_argument("--no-vision", action="store_true", help="run without vision services")
    ap.add_argument("--gpu", type=int, default=0, help="EGL GPU index for camerad")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra arguments forwarded verbatim to scripts/agent_run_real.py")
    args = ap.parse_args()

    tag = args.tag or f"shell-game-s{args.seed}-{int(time.time()) % 100000}"
    linger = args.linger_s if args.linger_s is not None else (45.0 if args.auto else 600.0)
    robot_home = os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell"))
    run_dir = os.path.join(robot_home, "agent-runs", tag)

    cmd = [
        sys.executable, "-u", os.path.join(ROOT, "scripts", "agent_run_real.py"),
        "--sim", "shell_game",
        "--seed", str(args.seed),
        "--tag", tag,
        "--agent", "pi",
        "--interactive",
        "--linger-s", str(linger),
        "--wall-h", str(args.wall_h),
        "--attach-views",
        "--attach-views-max", "4",
        "--staggered",
        "--gpu", str(args.gpu),
        "--no-video",
        *([] if args.no_vision else ["--vision"]),
        *args.extra,
    ]
    print(f"[dealer] Launching: {' '.join(cmd)}", flush=True)
    env = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdin=subprocess.DEVNULL)

    def _cleanup(*_):
        if proc.poll() is None:
            proc.terminate()
    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    # Wait for meta.json with robotd.control_addr
    meta_path = os.path.join(run_dir, "meta.json")
    ctl_addr = robot_addr = None
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 180:
        if proc.poll() is not None:
            print(f"[dealer] agent_run_real exited early ({proc.returncode})", flush=True)
            return proc.returncode or 1
        if os.path.exists(meta_path):
            try:
                meta = json.load(open(meta_path))
                rd = meta.get("robotd") or {}
                if rd.get("control_addr") and meta.get("state") == "running":
                    ctl_addr = rd["control_addr"]
                    robot_addr = rd.get("addr")
                    break
            except Exception:
                pass
        time.sleep(0.3)

    if not ctl_addr:
        print("[dealer] Timed out waiting for meta.json / control_addr", flush=True)
        _cleanup()
        return 1

    inbox_path = os.path.join(run_dir, "steer", "inbox.jsonl")
    print(f"\n[dealer] Run ready: {run_dir}", flush=True)
    print(f"[dealer] robotd={robot_addr}  (open 3D dashboard: python -m robotd.dashboard --robot {robot_addr})", flush=True)
    print("[dealer] Waiting for the agent to inspect the scene and say it's ready (Round 1)...\n", flush=True)

    tailer = EventTailer(run_dir)
    shuffled = False
    summary = None

    try:
        while proc.poll() is None:
            evs = tailer.poll()
            if not shuffled and "agent_settled" in evs:
                if args.auto:
                    time.sleep(0.5)
                    summary = run_shuffle(ctl_addr, args.seed, args.swaps, args.cover_s, args.swap_s, robot_addr, run_dir)
                    _send_steer(
                        inbox_path,
                        f"Done shuffling! I covered the yellow ball and swapped the cups {args.swaps} times. "
                        "Now identify which cup hides the yellow ball, lift ONLY that cup at least 8 cm off the table "
                        "(or move it aside) so the yellow ball is clearly revealed while leaving the other two cups "
                        "untouched on the table, then call r.finish() with a short summary.",
                    )
                    shuffled = True
                else:
                    print("[dealer] Agent finished Round 1!", flush=True)
                    try:
                        user_in = input(">>> Press [Enter] to SHUFFLE now (or type a chat message to the agent): ").strip()
                    except EOFError:
                        user_in = ""
                    if user_in:
                        _send_steer(inbox_path, user_in)
                    else:
                        summary = run_shuffle(ctl_addr, args.seed, args.swaps, args.cover_s, args.swap_s, robot_addr, run_dir)
                        _send_steer(
                            inbox_path,
                            f"Done shuffling! I covered the yellow ball and swapped the cups {args.swaps} times. "
                            "Now identify which cup hides the yellow ball, lift ONLY that cup at least 8 cm off the table "
                            "(or move it aside) so the yellow ball is clearly revealed while leaving the other two cups "
                            "untouched on the table, then call r.finish() with a short summary.",
                        )
                        shuffled = True
            elif shuffled and not args.auto and "agent_settled" in evs:
                if os.path.exists(os.path.join(run_dir, "verdict.json")):
                    break
                try:
                    print("[dealer] Agent paused. Type a message (or 'shuffle' to shuffle again, or Ctrl-C to stop): ",
                          end="", flush=True)
                    rlist, _, _ = select.select([sys.stdin], [], [], 2.0)
                    if rlist:
                        msg = sys.stdin.readline().strip()
                        if msg.lower() == "shuffle":
                            summary = run_shuffle(ctl_addr, args.seed + 1, args.swaps, args.cover_s, args.swap_s, robot_addr, run_dir)
                            _send_steer(inbox_path, "Shuffled again! Lift the cup hiding the yellow ball, then call r.finish().")
                        elif msg:
                            _send_steer(inbox_path, msg)
                except Exception:
                    pass
            time.sleep(0.25)
    finally:
        if proc.poll() is None:
            proc.terminate()

    tailer.poll()
    rc = proc.wait()

    # Print final verdict
    verdict_path = os.path.join(run_dir, "verdict.json")
    print("\n================ SHELL GAME RESULT ================", flush=True)
    if summary:
        print(f"Shuffle: {summary['target_cup']} started at {summary['initial_slot_name']} -> ended at {summary['final_slot_name']} "
              f"xy={summary['final_ball_xy']} (swaps={summary['swaps']})", flush=True)
    if os.path.exists(verdict_path):
        v = json.load(open(verdict_path))
        print(json.dumps(v, indent=2), flush=True)
    else:
        print(f"(No verdict.json yet; exit code={rc}; see {run_dir})", flush=True)
    print("===================================================\n", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
