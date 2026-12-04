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
  S seconds;
- --timelapse-s S: also the episode's timelapse (scripts/record_episode.py --every S, `top` and `front` in colour);
- --look-s S: also an agent's look every S seconds (every camera, RGB-D, as perception code takes it), timed: the
  grab's latency, and the frame's age at delivery (the robot time right after r.cameras() returns, from a `ping`
  plus the 4 ms the physics is ahead of the control tick ping reports, minus the oldest frame's t; resolution 4 ms).

--camerad: the cameras rendered by the simulated camera process (robotd/camerad.py --sim, recording the frames
programs take as agent_run_real.py has it) instead of robotd: robotd gets --cameras and --control-addr. --idle: the
arms hold still instead of moving; --both: both arms move (the right one mirrored). --seed: the scene's seed.

OUT_DIR/result.json: robotd's timing.json (late ticks, max lateness, resyncs, physics per tick), the trace's lateness
percentiles and renders (trace.json; with --camerad, robotd's camera_state replies as "snapshot"), robotd's
control-loop stats (health), its peak RSS and CPU, camerad's, each process's GPU memory (nvidia-smi, the largest
sample), the looks, the load average.

    python scripts/host/rt_load.py OUT_DIR --seconds 60 [--streams | --cams top,left_wrist] [--fps 6 --depth-fps 3]
    python scripts/host/rt_load.py OUT_DIR --scene stack_bowls --seed 0 --streams --witness-s 10 --timelapse-s 0.5 \
        --look-s 5 [--camerad] [--idle]                                          # an episode's camera load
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


def gpu_mib(pids) -> dict:
    """pid -> GPU memory (MiB) as nvidia-smi lists it (graphics contexts included, which --query-compute-apps omits)."""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    got = {}
    for line in out.splitlines():
        x = line.strip("| ").split()
        if len(x) >= 6 and x[3].isdigit() and int(x[3]) in pids and x[-1].endswith("MiB"):
            got[int(x[3])] = int(x[-1][:-3])
    return got


def pct(xs, q):
    import numpy as np
    return round(float(np.percentile(xs, q)), 1) if len(xs) else None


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
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--camerad", action="store_true", help="the simulated camera process renders, not robotd")
    ap.add_argument("--idle", action="store_true", help="the arms hold still")
    ap.add_argument("--both", action="store_true", help="both arms move")
    ap.add_argument("--timelapse-s", type=float, default=0.0, help="the timelapse's period (0: none)")
    ap.add_argument("--look-s", type=float, default=0.0, help="an agent's RGB-D look of every camera, timed (0: none)")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out)

    def free():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return f"tcp:127.0.0.1:{s.getsockname()[1]}"
    addr = free()
    cam_addr, ctl = (free(), f"unix:{a.out}/control.sock") if a.camerad else (None, None)
    env = dict(os.environ, PYTHONPATH=REPO, MUJOCO_GL="egl", PYTHONUNBUFFERED="1",
               ROBOTD_CACHE=os.path.join(a.out, "robot-files"))
    env["RT_TRACE"] = os.path.join(a.out, "trace.npz")
    if a.skip_png:
        env["RT_SKIP_PNG"] = "1"
    rd = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt_robotd.py"),
                           "--sim", "yam", "--scene", a.scene, *(["--seed", str(a.seed)] if a.seed is not None else []),
                           "--realtime", "--addr", addr,
                           *(["--cameras", cam_addr, "--control-addr", ctl] if a.camerad else []),
                           "--record", os.path.join(a.out, "rec"), "--ready-file", os.path.join(a.out, "ready"),
                           "--gpu", str(a.gpu)], env=env, cwd=REPO,
                          stdout=open(os.path.join(a.out, "robotd.log"), "w"), stderr=subprocess.STDOUT)
    while not os.path.exists(os.path.join(a.out, "ready")):
        assert rd.poll() is None, "robotd exited"
        time.sleep(0.1)
    cd = None
    if a.camerad:                                        # as agent_run_real.start_sim_camerad starts it
        cd = subprocess.Popen([sys.executable, "-m", "robotd.camerad", "--sim", "--state", ctl, "--addr", cam_addr,
                               "--gpu", str(a.gpu), "--record", os.path.join(a.out, "camerad-rec"),
                               "--ready-file", os.path.join(a.out, "camerad.ready")], env=env, cwd=REPO,
                              stdout=open(os.path.join(a.out, "camerad.log"), "w"), stderr=subprocess.STDOUT)
        while not os.path.exists(os.path.join(a.out, "camerad.ready")):
            assert cd.poll() is None, "camerad exited"
            time.sleep(0.1)
    r = robot.connect(addr, name="rt_load")
    rec = None
    pids = [rd.pid] + ([cd.pid] if cd else [])
    gpu = {}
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
    looks = []

    def look():
        g = robot.connect(addr, name="agent-look")
        while not stop.wait(a.look_s):
            t0 = time.perf_counter()
            fs = g.cameras(None, depth=True)
            t1 = time.perf_counter()
            # the physics clock just after the frames came back: ping's t is the last control tick's, which the
            # physics has since advanced by one fast tick (the clock a frame's t is read from)
            now = g._call("ping")["t"] + g.description["fast_tick_s"]
            looks.append({"s": t1 - t0, "age_s": now - min(f.t for f in fs.values()), "cams": len(fs)})
        g.close()

    def gpu_watch():
        while not stop.wait(5.0):
            for p, mib in gpu_mib(set(pids)).items():
                gpu[p] = max(gpu.get(p, 0), mib)
    threads = [threading.Thread(target=gpu_watch, daemon=True)]
    threads[-1].start()
    if a.timelapse_s > 0:                                # its own process, as agent_run_real.py runs it
        tl = subprocess.Popen([sys.executable, "-u", os.path.join(REPO, "scripts", "record_episode.py"), "--out",
                               os.path.join(a.out, "video.mp4"), "--robot", addr, "--every", str(a.timelapse_s),
                               "--cameras", "top", "front"], env=env, cwd=REPO,
                              stdout=open(os.path.join(a.out, "video.log"), "w"), stderr=subprocess.STDOUT)
    else:
        tl = None
    if a.look_s > 0:
        threads.append(threading.Thread(target=look, daemon=True))
        threads[-1].start()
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
    R0 = r.T("right")
    q1, q2 = R0.copy(), R0.copy()                        # the right arm mirrored (+y is outward for the left)
    q1[1, 3] += 0.08
    q2[2, 3] += 0.05
    t0, c0, l0 = time.time(), cpu_s(rd.pid), os.getloadavg()
    cc0 = cpu_s(cd.pid) if cd else None
    moves, k = 0, 0
    while time.time() - t0 < a.seconds:
        if a.idle:
            time.sleep(min(1.0, max(0.0, a.seconds - (time.time() - t0))))
            continue
        if a.both:
            r.move(q1 if k % 2 == 0 else q2, ee="right", duration=2.0, wait=False)
        r.move(p1 if k % 2 == 0 else p2, ee="left", duration=2.0)
        moves, k = moves + 1, k + 1
    dt = time.time() - t0
    c1, l1 = cpu_s(rd.pid), os.getloadavg()
    cc1 = cpu_s(cd.pid) if cd else None
    health = r._call("health").get("loop")
    peak = hwm_mb(rd.pid)
    cpeak = hwm_mb(cd.pid) if cd else None
    stop.set()
    for th in threads:
        th.join(15)
    for p in (rec, tl):
        if p is not None:
            p.send_signal(signal.SIGTERM)
            p.wait(30)
    r.close()
    rd.send_signal(signal.SIGTERM)
    rd.wait(60)
    if cd is not None:
        cd.send_signal(signal.SIGTERM)
        cd.wait(30)
    timing = json.load(open(os.path.join(a.out, "rec", "timing.json")))
    tp = os.path.join(a.out, "trace.json")
    trace = json.load(open(tp)) if os.path.exists(tp) else None
    loaded = a.streams or a.cams
    ls = [x["s"] * 1000 for x in looks]
    ages = [x["age_s"] * 1000 for x in looks]
    res = {"scene": a.scene, "seed": a.seed, "camerad": a.camerad, "idle": a.idle, "both": a.both,
           "cams": a.cams, "witness_s": a.witness_s, "timelapse_s": a.timelapse_s, "look_s": a.look_s,
           "skip_png": a.skip_png, "grabs": grabs, "trace": trace, "streams": a.streams,
           "fps": a.fps if loaded else 0, "depth_fps": a.depth_fps if loaded else 0,
           "seconds": round(dt, 1), "moves": moves, "load_start": l0, "load_end": l1,
           "looks": {"n": len(looks), "cams": looks[0]["cams"] if looks else None,
                     "latency_ms": {"p50": pct(ls, 50), "p90": pct(ls, 90), "max": pct(ls, 100)},
                     "age_ms": {"p50": pct(ages, 50), "p90": pct(ages, 90), "max": pct(ages, 100)},
                     "each": [{k: round(v * 1000, 1) if k != "cams" else v for k, v in x.items()} for x in looks]},
           "gpu_mib": {"robotd": gpu.get(rd.pid, 0), **({"camerad": gpu.get(cd.pid, 0)} if cd else {})},
           "camerad_cpu_pct": round(100 * (cc1 - cc0) / dt, 1) if cd else None,
           "camerad_peak_rss_mb": round(cpeak, 1) if cd else None,
           "robotd_cpu_pct": round(100 * (c1 - c0) / dt, 1), "robotd_peak_rss_mb": round(peak, 1),
           "timing": timing, "late_pct": round(100 * timing["late_ticks"] / timing["ticks"], 2),
           "loop": {k: health.get(k) for k in ("period_ms", "work_ms", "busy_pct", "late", "stalls", "worst_ms")}
           if health else None}
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
