"""Tutorial 05: a grasp and a lift as one action that decides in code, and the next stage queued behind it while it
runs. grasp_and_lift is fn(r) for kernel.queue: when its turn comes it plans and retimes the free approach from where
the arm is, goes down a straight line that stops at a touch (until=), closes the jaw and reads the close's Result at
once: holding something (reason "stalled") the planner takes the load and the arm lifts; closed on nothing (.empty)
it opens and backs off up, and raises, so that what was queued behind it on its success is dropped. No call waits
for a report between those steps. While it runs, the next stage (place_on) is checked from where the queue will
leave the arm (kernel.planned_end() as after=) and queued; its own precondition, at its top, is that the jaw holds
something. Run 01, 02 and 03 first in the same kernel.
"""
import numpy as np

import planner
from planner import timing
from robot import kernel, when

OPEN_M = 0.09                       # the jaw's opening before a grasp (r.description["gripper_width_range_m"])
LIFT_M, BACK_OFF_M = 0.06, 0.08


def lifted(T, dz):
    """T moved dz up in the world."""
    T = np.array(T, float)
    T[2, 3] += dz
    return T


def wall_grasp(arm, bowl, depth_m=0.015):
    """A grasp across a bowl's wall on the side facing the arm's base: jaws down, the jaw line radial, the TCP
    depth_m below the rim; and its hover, BACK_OFF_M above. bowl: {"centre": [x, y], "radius": m, "top": z}."""
    base = np.asarray(PLANNER.arm_bases[arm].position[0])[:2]
    c = np.asarray(bowl["centre"], float)
    d = (base - c) / np.linalg.norm(base - c)
    wall = c + (bowl["radius"] - 0.004) * d
    grasp = from_axes([wall[0], wall[1], bowl["top"] - depth_m], [0.0, 0.0, -1.0], [d[0], d[1], 0.0])
    return grasp, lifted(grasp, BACK_OFF_M)


def grasp_and_lift(r, arm, hover, grasp, held_size=(0.03, 0.006, 0.03), caps=timing.NORMAL):
    """One action: free path to hover (01, 02's world), a guarded line down to grasp, the close, then lift or back
    off as the close says. hover and grasp are world TCP poses. Returns the close's Result."""
    rows = free_path(r, arm, hover)                       # 01: from the joints the arm has now
    t = timing.retime({arm: rows}, caps, r=r, planner=PLANNER)
    r.gripper(arm, OPEN_M, wait=False)                    # opens while the arm travels (other joints)
    r.move(t.knots[arm], joints=planner.joints(r, arm), times=t.times)
    r.move(grasp, ee=arm, line=True, speed=0.05,
           until={"touch": (when.force(arm, "-z") > 4) | (when.deflection(arm, "z") > 0.004)})
    close = r.gripper(arm, 0.0, force=15)
    if close.empty or close.reason != "stalled":         # closed on nothing: open, back off, and stop the queue
        r.gripper(arm, OPEN_M)
        r.move(hover, ee=arm, line=True)
        raise RuntimeError(f"closed on nothing ({close.reason}, width {close.width})")
    hold(r, arm, held_spheres(r, held_size, arm))         # 02: every later plan carries what the jaw holds
    r.move(lifted(r.state().ee[arm].T, LIFT_M), ee=arm, line=True, speed=0.10)
    return close


def place_on(r, arm, above, release):
    """The next action: what the jaw holds carried above `above`, lowered toward `release` until it touches, let go,
    and the arm back off up; the planner lets go of it too."""
    if not r.state().grippers[arm].get("stalled"):        # precondition: something in the jaw
        raise RuntimeError("the jaw holds nothing: nothing to place")
    rows = free_path(r, arm, above)
    t = timing.retime({arm: rows}, timing.NORMAL, r=r, planner=PLANNER)
    r.move(t.knots[arm], joints=planner.joints(r, arm), times=t.times)
    r.move(release, ee=arm, line=True, speed=0.04, until={"touch": when.force(arm, "-z") > 3})
    r.gripper(arm, OPEN_M)
    PLANNER.attachment_manager.detach()
    PLANNER.update_locked_joints()
    r.move(lifted(r.state().ee[arm].T, BACK_OFF_M), ee=arm, line=True)


def example(r, bowl, onto, arm=ARM):
    """Queue the grasp of `bowl` and, behind it, its place on `onto` (both {"centre", "radius", "top"}), and return
    the two Actions at once: the arms move while you plan and think, and each report comes as it ends."""
    grasp, hover = wall_grasp(arm, bowl)
    first = kernel.queue(lambda r: grasp_and_lift(r, arm, hover, grasp), name="grasp",
                         ends={arm: lifted(grasp, LIFT_M)})        # where it leaves the arm, for planned_end()
    offset = np.asarray(onto["centre"]) - np.asarray(bowl["centre"])
    release = lifted(grasp, onto["top"] - bowl["top"] + 0.012)
    release[:2, 3] += offset
    above = lifted(release, BACK_OFF_M)
    check = r.reachable([above], ee=arm, after=kernel.planned_end())[0]   # from where the queue will be
    if not check["ok"]:
        print({"place not reachable from the grasp's end": check["why"]})
        return first, None
    second = kernel.queue(lambda r: place_on(r, arm, above, release), name="place")
    return first, second
