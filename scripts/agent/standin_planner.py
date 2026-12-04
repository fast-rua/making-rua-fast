"""A scripted stand-in for the agent with the planner (scripts/agent_run_real.py --agent planner-standin --planner):
Pi's sandbox exactly as an episode has it, this script in Pi's place, no model. Everything it does goes the way an
agent's code would: `python -m robot.kernel` calls (the persistent kernel), `import planner` and `planner.connect()`
through /run/robot-api/planner.sock ($CUROBO_BRIDGE_URL), the examples in /opt/robot-api/planner/examples run in the
kernel, and motions as kernel.queue actions running r.move(knots, joints=..., times=...).

1. the examples 01, 02, 03 and 05 run in the kernel (their names stay in its namespace);
2. the planner's TCP against the driver's measured TCP on both arms (01's check_frames);
3. the bowls found in the top camera's depth (points above the table, away from the arms, in clusters);
4. a pregrasp 10 cm above the first bowl an arm reaches: a world from the top and front cameras' depth (02),
   cuRobo's free path (01), retimed and queued with 03's run(), and where the TCP ended;
5. example 05 once: the grasp and lift of the bowl nearest the left arm as one action, and its place on the next
   bowl queued behind it, from one kernel call; a later call reads how both ended and where the bowls are.

It prints one JSON event per step (stdout, as the other stand-ins) and writes /workspace/standin-planner.json.
"""
import json
import subprocess
import sys
import time

OUT = {"steps": []}
EX = "/opt/robot-api/planner/examples"


def emit(step, ok, **data):
    OUT["steps"].append({"step": step, "ok": ok, **data})
    print(json.dumps({"type": "item.completed", "item": {"type": "standin_planner", "step": step, "ok": ok, **data}},
                     default=str), flush=True)
    with open("/workspace/standin-planner.json", "w") as f:
        json.dump(OUT, f, indent=1, default=str)


def kernel(code=None, path=None, timeout=600):
    """One kernel call (a file, or code on stdin): its exit code, output and the RESULT lines it printed."""
    t0 = time.time()
    done = subprocess.run([sys.executable, "-m", "robot.kernel", *([path] if path else [])], input=code or "",
                          capture_output=True, text=True, cwd="/workspace", timeout=timeout)
    results = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    return done.returncode, done.stdout[-3000:] + done.stderr[-3000:], results, round(time.time() - t0, 2)


for name in ("01_curobo_kinematics.py", "02_curobo_world.py", "03_move.py", "05_queued_motion.py"):
    rc, out, _, dt = kernel(path=f"{EX}/{name}")
    emit(f"example {name}", rc == 0, seconds=dt, **({} if rc == 0 else {"output": out}))

FIND = r'''
import json
r = robot.connect()
def frame_numbers(r, arm):
    state = PLANNER.compute_kinematics(joint_state(r, arm))
    T, M = tcp_world(arm, joint_state(r, arm).position)[0], r.state().ee[arm].T
    turn = np.clip((np.trace(M[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)
    return {"position_m": float(np.linalg.norm(T[:3, 3] - M[:3, 3])), "angle_rad": float(np.arccos(turn))}

def pixel_points(frame):
    """Every pixel's world point (H x W x 3, NaN where there is no depth)."""
    h, w = frame.depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, np.nan)
    K = frame.K
    cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], -1)
    return (cam @ np.asarray(frame.T).T)[..., :3]

def find_bowls(r):
    """Clusters of top-camera points above the table, the arms' points left out: centre, radius, top, pixel mask."""
    from scipy import ndimage
    f = r.cameras(["top"])["top"]
    P = pixel_points(f)
    pts = P.reshape(-1, 3)
    ok = np.isfinite(pts).all(axis=1)
    robotless = without_robot(r, pts[ok], margin_m=0.02)
    table_z = float(np.median(pts[ok][:, 2][np.abs(pts[ok][:, 2]) < 0.01])) if ok.any() else 0.0
    above = robotless[robotless[:, 2] > table_z + 0.008]
    cell = 0.005
    ij = np.floor(above[:, :2] / cell).astype(int)
    lo = ij.min(axis=0)
    grid = np.zeros(ij.max(axis=0) - lo + 1, bool)
    grid[tuple((ij - lo).T)] = True
    lab, n = ndimage.label(ndimage.binary_closing(grid, iterations=2))
    which = lab[tuple((ij - lo).T)]
    bowls = []
    for k in range(1, n + 1):
        p = above[which == k]
        if len(p) < 300:
            continue
        c = p[:, :2].mean(axis=0)
        radius = float(np.percentile(np.linalg.norm(p[:, :2] - c, axis=1), 97))
        top = float(np.percentile(p[:, 2], 98))
        near = np.isfinite(P).all(-1) & (np.linalg.norm(np.nan_to_num(P[..., :2]) - c, axis=-1) < radius + 0.01) & \
            (np.nan_to_num(P[..., 2]) > table_z + 0.004)
        bowls.append({"centre": c.tolist(), "radius": radius, "top": top, "points": int(len(p)), "mask": near})
    return table_z, sorted(bowls, key=lambda b: -b["points"])

TABLE_Z, BOWLS = find_bowls(r)
print("RESULT " + json.dumps({"frames": {arm: frame_numbers(r, arm) for arm in ("left", "right")},
                              "table_z": TABLE_Z, "bowls": [{k: v for k, v in b.items() if k != "mask"} for b in BOWLS]}))
'''
rc, out, res, dt = kernel(FIND)
found = res[0] if res else {}
frames_ok = rc == 0 and all(v["position_m"] < 0.005 and v["angle_rad"] < 0.02 for v in found.get("frames", {}).values())
emit("frames and bowls", frames_ok and bool(found.get("bowls")), seconds=dt, **found,
     **({} if rc == 0 else {"output": out}))

PREGRASP = r'''
import json, time
from planner import timing
r = robot.connect()
target = None
for b in BOWLS:
    arm = "left" if b["centre"][1] > 0 else "right"
    T = robot.pose([b["centre"][0], b["centre"][1], b["top"] + 0.10], rpy=[np.pi, 0.0, np.pi])
    if r.reachable([T], ee=arm)[0]["ok"]:
        target = (arm, T, b)
        break
arm, T, b = target
t0 = time.time()
WORLD = world_from_depth(r, arm, [0.30, 0.0, 0.30])
t_world = time.time() - t0
t0 = time.time()
rows = free_path(r, arm, T)
t_plan = time.time() - t0
t0 = time.time()
trajectory = timing.retime({arm: rows}, timing.NORMAL, r=r, planner=PLANNER)
t_retime = time.time() - t0
action, end = run(r, rows, arm=arm, caps=timing.NORMAL)
action.wait(120)
r.step(25)
here = r.state().ee[arm].T
turn = np.clip((np.trace(here[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)
print("RESULT " + json.dumps({"arm": arm, "bowl_centre": b["centre"], "target": T[:3, 3].tolist(),
                              "rows": int(len(rows)), "ticks": trajectory.ticks, "duration_s": trajectory.duration_s,
                              "action": action.status(), "error": repr(action.error) if action.error else None,
                              "miss_m": float(np.linalg.norm(here[:3, 3] - T[:3, 3])), "miss_rad": float(np.arccos(turn)),
                              "world_s": round(t_world, 3), "plan_s": round(t_plan, 3), "retime_s": round(t_retime, 3)}))
'''
rc, out, res, dt = kernel(PREGRASP)
pre = res[0] if res else {}
emit("pregrasp", rc == 0 and pre.get("miss_m", 1) < 0.01 and pre.get("miss_rad", 1) < 0.05, seconds=dt, **pre,
     **({} if rc == 0 and pre else {"output": out}))

# example 05 once: the bowl nearest the left arm grasped across its wall and lifted in one action, and its place on
# the next nearest bowl queued behind it, both from one kernel call that returns at once; a later call reads them
EX05 = r"""
import json
r = robot.connect()
base = np.asarray(PLANNER.arm_bases[ARM].position[0])[:2]
ORDER = sorted(BOWLS, key=lambda b: np.linalg.norm(np.asarray(b["centre"]) - base))
WORLD = world_from_depth(r, ARM, [0.30, 0.0, 0.30], cameras=("top",), carve={"top": ORDER[0]["mask"]})
t0 = time.time()
FIRST, SECOND = example(r, ORDER[0], ORDER[1], ARM)
print("RESULT " + json.dumps({"arm": ARM, "bowl": ORDER[0]["centre"], "onto": ORDER[1]["centre"],
                              "queued_in_s": round(time.time() - t0, 3), "queued": [FIRST.name, SECOND and SECOND.name],
                              "queue": [a.name for a in kernel.queued()]}))
"""
rc, out, res, dt = kernel("import time\n" + EX05)
q = res[0] if res else {}
emit("example 05 queued", rc == 0 and bool(q) and None not in q.get("queued", [None]), seconds=dt, **q,
     **({} if rc == 0 and q else {"output": out}))

READ05 = r"""
import json
r = robot.connect()
for a in (FIRST, SECOND):
    if a is not None:
        a.wait(240)
close = FIRST.result
_, after = find_bowls(r)
print("RESULT " + json.dumps({
    "grasp": {"status": FIRST.status(), "error": repr(FIRST.error) if FIRST.error else None,
              "close_reason": getattr(close, "reason", None), "close_width": getattr(close, "width", None),
              "close_empty": getattr(close, "empty", None)},
    "place": None if SECOND is None else {"status": SECOND.status(),
                                          "error": repr(SECOND.error) if SECOND.error else None},
    "bowls_before": len(BOWLS), "bowls_after": len(after),
    "bowl_tops_after": sorted(round(b["top"], 4) for b in after)}))
"""
rc, out, res, dt = kernel(READ05)
gl = res[0] if res else {}
emit("example 05 ended", rc == 0 and bool(gl), seconds=dt, **gl, **({} if rc == 0 and gl else {"output": out}))
kernel("r = robot.connect(); r.finish('planner stand-in: done')")
print(json.dumps({"type": "turn.completed", "usage": {}}), flush=True)
