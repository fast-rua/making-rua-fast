"""A scripted stand-in for the agent that exercises `vision` from inside the episode's sandbox
(scripts/agent_run_real.py --agent vision-standin --vision): Pi's sandbox exactly as an episode with --agent pi has
it, with this script in Pi's place, run as Pi runs a command there. No model call. It moves one arm, once.

On stack_bowls (seed 0: the blue bowl in front of the left arm), through $VISION_ADDR and the robot kernel
(`python -m robot.kernel`), in one kernel call:

1. vision.ground(top, "blue bowl") and vision.segment(top, [the mask's centre pixel]), from the call's thread;
2. an action, kernel.queue(fn): vision.grasps(top, mask) (Contact-GraspNet's whole answer, k=32) from inside the
   action's thread, its poses as TCP poses (vision.tcp_poses) with pregrasps 40 mm back along their approach,
   r.reachable() on every pregrasp and contact pose for the left arm, then the right, and r.move() to the first
   pregrasp whose pregrasp and contact are both reachable (else the first reachable pregrasp), then the TCP's distance
   from it after a second's settling;
3. the call waits for the action and prints one line, `VISION_STANDIN {...}`: every number it measured.

It prints one JSON event per step on stdout (the launcher writes them to RUN/pi/events.jsonl) and exits 0 when the
pregrasp was reached within REACHED_M, 1 otherwise. The launcher checks RUN/vision/calls.jsonl beside it
(agent_run_real.vision_standin_verdict).
"""
import json
import os
import subprocess
import sys

KERNEL = r'''
import json, time
import numpy as np
import vision

REACHED_M = 0.01
out = {"vision_addr": __import__("os").environ.get("VISION_ADDR")}
r = robot.connect()
frames = r.cameras()
top = frames["top"]

t = time.time()
found = vision.ground(top, "blue bowl", k=1)
out["ground"] = {"s": round(time.time() - t, 3), "n": len(found.scores)}
mask = found.masks[0]
out["ground"].update(score=round(float(found.scores[0]), 3), pixels=int(mask.sum()),
                     median_xyz=np.round(np.median(vision.world_points(top, mask), axis=0), 4).tolist())
v_px, u_px = np.argwhere(mask).mean(axis=0).round().astype(int)
t = time.time()
(point,) = vision.segment(top, [(int(u_px), int(v_px))], k=1)
out["segment"] = {"s": round(time.time() - t, 3), "n": len(point.scores), "point": [int(u_px), int(v_px)],
                  "iou_with_ground": round(float((point.masks[0] & mask).sum() / (point.masks[0] | mask).sum()), 3)}


def angle_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def vision_grasp(r):
    """The action: grasps from inside the action's thread, reachability, one pregrasp moved to."""
    import threading
    out["action_thread"] = threading.current_thread().name
    t = time.time()
    g = vision.grasps(top, mask, k=32)
    T = vision.tcp_poses(top, g.poses)
    pre = T.copy()
    pre[:, :3, 3] -= 0.04 * T[:, :3, 2]                   # 40 mm back along each approach
    out["grasps"] = {"s": round(time.time() - t, 3), "n": len(g.scores), "scores": np.round(g.scores[:8], 3).tolist(),
                     "widths": np.round(g.widths[:8], 4).tolist(), "input": g.info}
    out["arms"] = []
    for arm in ("left", "right"):
        rec = {"arm": arm}
        out["arms"].append(rec)
        if not len(T):
            break
        pre_ok = [bool(x["ok"]) for x in r.reachable(list(pre), ee=arm, free="yaw180")]
        con_ok = [bool(x["ok"]) for x in r.reachable(list(T), ee=arm, free="yaw180")]
        rec.update(pregrasp_ok=sum(pre_ok), contact_ok=sum(con_ok))
        both = [i for i in range(len(T)) if pre_ok[i] and con_ok[i]]
        some = [i for i in range(len(T)) if pre_ok[i]]
        if not some:
            continue
        i = (both or some)[0]
        rec["chosen"] = {"index": i, "contact_reachable_too": bool(both), "score": round(float(g.scores[i]), 3),
                         "pregrasp_xyz": np.round(pre[i][:3, 3], 4).tolist(), "approach": np.round(pre[i][:3, 2], 3).tolist()}
        r.gripper(arm, 0.09)
        t = time.time()
        res = r.move(pre[i], ee=arm, free="yaw180", duration=3.0)
        goal = np.asarray(res.goal[arm]) if getattr(res, "goal", None) and arm in res.goal else pre[i]
        time.sleep(1.0)
        now = r.state().ee[arm].T
        rec["moved"] = {"s": round(time.time() - t, 2), "status": res.status, "reason": res.reason,
                        "position_error_m": round(float(np.linalg.norm(now[:3, 3] - pre[i][:3, 3])), 4),
                        "orientation_error_deg": round(angle_deg(now[:3, :3], goal[:3, :3]), 2),
                        "approach_error_deg": round(float(np.degrees(np.arccos(np.clip(
                            now[:3, 2] @ pre[i][:3, 2], -1, 1)))), 2)}
        rec["reached"] = rec["moved"]["position_error_m"] < REACHED_M
        out["reached"] = rec["reached"]
        return
    out["reached"] = False


a = kernel.queue(vision_grasp, name="vision_grasp")
out["action_ok"] = bool(a.wait(300))
print("VISION_STANDIN " + json.dumps(out, default=str))
'''


def emit(kind: str, **fields) -> None:
    print(json.dumps({"type": "item.completed", "item": {"type": kind, **fields}}), flush=True)


def main() -> int:
    print(json.dumps({"type": "thread.started", "thread_id": "standin-vision"}), flush=True)
    if not os.environ.get("VISION_ADDR"):
        emit("agent_message", text="no VISION_ADDR: run with --vision")
        return 1
    p = subprocess.run([sys.executable, "-m", "robot.kernel"], input=KERNEL, capture_output=True, text=True,
                       cwd="/workspace", timeout=900)
    emit("command_execution", command="python -m robot.kernel <<PY (the vision stand-in's call)",
         aggregated_output=(p.stdout + p.stderr)[-20000:], exit_code=p.returncode)
    line = next((x for x in p.stdout.splitlines() if x.startswith("VISION_STANDIN ")), None)
    if line is None:
        emit("agent_message", text="vision stand-in: no result line")
        return 1
    result = json.loads(line[len("VISION_STANDIN "):])
    emit("agent_message", text="vision stand-in: " + json.dumps(result))
    subprocess.run([sys.executable, "-m", "robot.kernel", "--stop"], capture_output=True, cwd="/workspace", timeout=60)
    return 0 if result.get("reached") else 1


if __name__ == "__main__":
    sys.exit(main())
