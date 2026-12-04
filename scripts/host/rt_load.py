"""Does a realtime simulation hold the wall clock under a camera load? (docs/HOST-YAM.md, "Real time".)

robotd --sim yam --scene SCENE --realtime (through rt_robotd.py, which records every tick's lateness and every camera
render) for SECONDS with the left arm moving back and forth (2 s moves), under one of these camera loads:
- none;
- --streams: the episode's own recorder (scripts/record_episode.py --streams: every camera's colour at --fps and
  RGB-D at --depth-fps, as agent_run_real.py runs it);
- --cams a,b,...: a grabber of these cameras only, colour at --fps and RGB-D at --depth-fps (0: none), the same
  grabs as the recorder makes: how the load scales per camera; or, at low rates, the agent's own grabs (a kernel
  action's end report: every camera in colour; perception code: r.cameras(), RGB-D);
- --witness-s S: also agent_run_real.py's witness, a colour grab of `top` (and `front` when the scene has it) every
  S seconds.

OUT_DIR/result.json: robotd's timing.json (late ticks, max lateness, resyncs, physics per tick), the trace's lateness
percentiles and renders (trace.json), robotd's control-loop stats (health), its peak RSS and CPU, the load average.

    python scripts/host/rt_load.py OUT_DIR --seconds 60 [--streams | --cams top,left_wrist] [--fps 6 --depth-fps 3]
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import robot        # noqa: E402

HZ = os.sysconf("SC_CLK_TCK")


def cpu_s(pid):
    with open(f"/proc/{pid}/stat") as f:
        x = f.read().rsplit(")", 1)[1].split()
    return (int(x[11]) + int(x[12])) / HZ


def hwm_mb(pid):
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--scene", default="pick_cube")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--streams", action="store_true")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--depth-fps", type=float, default=3.0)
    ap.add_argument("--cams", default="", help="a grabber of these cameras (comma list) instead of --streams")
    ap.add_argument("--witness-s", type=float, default=0.0, help="the witness's period (0: none)")
    ap.add_argument("--skip-png", action="store_true", help="a diagnostic: robotd's recorder writes no frame PNGs "
                    "(rt_robotd.py RT_SKIP_PNG)")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    addr = f"tcp:127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=REPO, MUJOCO_GL="egl", PYTHONUNBUFFERED="1",
               ROBOTD_CACHE=os.path.join(a.out, "robot-files"))
    env["RT_TRACE"] = os.path.join(a.out, "trace.npz")
    if a.skip_png:
        env["RT_SKIP_PNG"] = "1"
    rd = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt_robotd.py"),
                           "--sim", "yam", "--scene", a.scene, "--realtime", "--addr", addr,
                           "--record", os.path.join(a.out, "rec"), "--ready-file", os.path.join(a.out, "ready"),
                           "--gpu", str(a.gpu)], env=env, cwd=REPO,
                          stdout=open(os.path.join(a.out, "robotd.log"), "w"), stderr=subprocess.STDOUT)
    while not os.path.exists(os.path.join(a.out, "ready")):
        assert rd.poll() is None, "robotd exited"
        time.sleep(0.1)
    r = robot.connect(addr, name="rt_load")
    rec = None
    if a.streams:
        rec = subprocess.Popen([sys.executable, "-u", os.path.join(REPO, "scripts", "record_episode.py"), "--streams",
                                os.path.join(a.out, "cams"), "--robot", addr, "--fps", str(a.fps),
                                "--depth-fps", str(a.depth_fps)], env=env, cwd=REPO,
                               stdout=open(os.path.join(a.out, "streams.log"), "w"), stderr=subprocess.STDOUT)
    stop = threading.Event()
    grabs = {"rgb": 0, "rgbd": 0}

    def grabber(depth, fps):
        g = robot.connect(addr, name=f"grab-{'rgbd' if depth else 'rgb'}")
        cams = a.cams.split(",")
        nxt = time.time()
        while not stop.is_set():
            g.cameras(cams, depth=depth)
            grabs["rgbd" if depth else "rgb"] += 1
            nxt += 1.0 / fps
            time.sleep(max(0.0, nxt - time.time()))
        g.close()
    def witness():
        w = robot.connect(addr, name="agent_run_real/witness")
        cams = [c for c in ("top", "front") if c in (w.description.get("cameras") or {})] or ["top"]
        while not stop.wait(a.witness_s):
            w.cameras(cams, depth=False)
            grabs["witness"] = grabs.get("witness", 0) + 1
        w.close()
    threads = []
    if a.witness_s > 0:
        threads.append(threading.Thread(target=witness, daemon=True))
        threads[-1].start()
    if a.cams:
        for depth, fps in ((False, a.fps), (True, a.depth_fps)):
            if fps > 0:
                threads.append(threading.Thread(target=grabber, args=(depth, fps), daemon=True))
                threads[-1].start()
    T0 = r.T("left")
    p1, p2 = T0.copy(), T0.copy()
    p1[1, 3] -= 0.08
    p2[2, 3] += 0.05
    t0, c0, l0 = time.time(), cpu_s(rd.pid), os.getloadavg()
    moves, k = 0, 0
    while time.time() - t0 < a.seconds:
        r.move(p1 if k % 2 == 0 else p2, ee="left", duration=2.0)
        moves, k = moves + 1, k + 1
    dt = time.time() - t0
    c1, l1 = cpu_s(rd.pid), os.getloadavg()
    health = r._call("health").get("loop")
    peak = hwm_mb(rd.pid)
    stop.set()
    for th in threads:
        th.join(5)
    if rec is not None:
        rec.send_signal(signal.SIGTERM)
        rec.wait(30)
    r.close()
    rd.send_signal(signal.SIGTERM)
    rd.wait(60)
    timing = json.load(open(os.path.join(a.out, "rec", "timing.json")))
    tp = os.path.join(a.out, "trace.json")
    trace = json.load(open(tp)) if os.path.exists(tp) else None
    loaded = a.streams or a.cams
    res = {"scene": a.scene, "cams": a.cams, "witness_s": a.witness_s, "skip_png": a.skip_png, "grabs": grabs, "trace": trace, "streams": a.streams,
           "fps": a.fps if loaded else 0, "depth_fps": a.depth_fps if loaded else 0,
           "seconds": round(dt, 1), "moves": moves, "load_start": l0, "load_end": l1,
           "robotd_cpu_pct": round(100 * (c1 - c0) / dt, 1), "robotd_peak_rss_mb": round(peak, 1),
           "timing": timing, "late_pct": round(100 * timing["late_ticks"] / timing["ticks"], 2),
           "loop": {k: health.get(k) for k in ("period_ms", "work_ms", "busy_pct", "late", "stalls", "worst_ms")}
           if health else None}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
