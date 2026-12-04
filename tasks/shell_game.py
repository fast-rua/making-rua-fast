"""Interactive Shell Game task on the bimanual YAM station.

Three identical upside-down blue cups and one bright yellow ball sit on the table.
At t=0, the yellow ball is uncovered in one of the three slots with its cup sitting
just behind it so the agent can see which cup will cover it.

During play (driven externally through robotd's privileged control socket by
`scripts/play_shell_game.py`):
  1. Round 1: The agent inspects the scene, sets up any recording/tracking it wants,
     and tells the human dealer it is ready.
  2. Shuffle: The dealer smoothly covers the ball with its cup and performs a sequence
     of non-colliding semicircular cup swaps on the table (~7-9 s), carrying the hidden
     ball beneath the winning cup.
  3. Round 2: The dealer tells the agent shuffling is done; the agent identifies and
     lifts the cup hiding the yellow ball (leaving the other two cups untouched),
     then calls `r.finish()`.
"""
from __future__ import annotations

import math
import numpy as np

from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.vessel import vessel

SCENE = "shell_game"

# Three identical opaque upside-down blue cups; base (top when inverted) is 56 mm wide
# and rim (on table) is 72 mm wide — both fit cleanly inside YAM's 94 mm gripper jaws.
CUP = {
    "kind": "cup",
    "rim_radius_m": 0.036,
    "base_radius_m": 0.028,
    "height_m": 0.074,
    "wall_m": 0.004,
    "floor_m": 0.005,
    "mass_kg": 0.06,
    "upside_down": True,
}
CUP_RGBA = (0.15, 0.42, 0.80, 1.0)
BALL_RADIUS_M = 0.015
BALL_RGBA = (0.98, 0.78, 0.08, 1.0)

SLOT_X = 0.25
SLOT_YS = (0.14, 0.00, -0.14)           # left (+y), center (0), right (-y)
PRE_COVER_DX = 0.10                     # winning cup sits 10 cm behind the uncovered ball at t=0
CUP_NAMES = ("cup_0", "cup_1", "cup_2")

INSTRUCTION = (
    "We are going to play a shell game! There are three identical upside-down blue cups and one "
    "bright yellow ball on the table. Right now the yellow ball is uncovered in front of one of the cups.\n\n"
    "Round 1 (get ready): Inspect the scene and set up whatever camera recording or tracking you want "
    "(note: while you wait for me to shuffle, you may leave a background Python script running to capture "
    "frames from the cameras, or record inside robot.kernel). When you are ready for me to cover the ball "
    "and shuffle the cups, simply reply to tell me you are ready — do NOT call r.finish() yet and do NOT "
    "touch the cups yet.\n\n"
    "Round 2 (after I tell you shuffling is done): Identify which cup now hides the yellow ball, lift ONLY "
    "that cup at least 8 cm off the table (or move it aside) so the yellow ball is clearly revealed while "
    "leaving the other two cups on the table, then call r.finish() with a short summary."
)


def cup_z(table_top_z: float = 0.0) -> float:
    return float(table_top_z) + CUP["height_m"] / 2.0


def ball_z(table_top_z: float = 0.0) -> float:
    return float(table_top_z) + BALL_RADIUS_M


def initial_ball_slot(seed: int = 0) -> int:
    rng = np.random.default_rng(int(seed))
    return int(rng.integers(0, 3))


def scene(seed: int = 0) -> S.SceneConfig:
    cfg = S.SceneConfig()
    tz = float(cfg.table_top_z)
    cz = cup_z(tz)
    bz = ball_z(tz)
    b_slot = initial_ball_slot(seed)

    objects = []
    for i, y in enumerate(SLOT_YS):
        x = SLOT_X + PRE_COVER_DX if i == b_slot else SLOT_X
        objects.append(vessel(CUP_NAMES[i], CUP, (x, y, cz), (1.0, 0.0, 0.0, 0.0), CUP_RGBA))

    objects.append(
        S.Obj(
            "ball",
            shape="sphere",
            size=(BALL_RADIUS_M, 0.0, 0.0),
            pos=(SLOT_X, SLOT_YS[b_slot], bz),
            quat=(1.0, 0.0, 0.0, 0.0),
            mass=0.02,
            rgba=BALL_RGBA,
            friction=(1.0, 0.05, 0.12),
            condim=6,
        )
    )
    cfg.objects = objects
    cfg.noise_info = {
        SCENE: {
            "seed": int(seed),
            "ball_slot": b_slot,
            "target_cup": CUP_NAMES[b_slot],
        }
    }
    return cfg


def _smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def generate_swaps(seed: int = 0, n_swaps: int = 5) -> list[tuple[int, int]]:
    """Deterministic sequence of distinct slot-index swaps (i, j), never repeating the same pair twice."""
    rng = np.random.default_rng(int(seed) + 10007)
    pairs = [(0, 1), (1, 2), (0, 2)]
    swaps: list[tuple[int, int]] = []
    b_slot = initial_ball_slot(seed)
    cur_ball_slot = b_slot
    ball_moves = 0

    for k in range(int(n_swaps)):
        cands = [p for p in pairs if not swaps or p != swaps[-1]]
        # On the very last swap, ALWAYS force final_slot != initial_slot first
        if k == int(n_swaps) - 1:
            non_start = [
                p for p in cands
                if (p[1] if cur_ball_slot == p[0] else p[0] if cur_ball_slot == p[1] else cur_ball_slot) != b_slot
            ]
            if non_start:
                cands = non_start
        else:
            # Ensure the cup hiding the ball moves at least twice before the last swap
            need_ball = (ball_moves < min(2, n_swaps - 1)) and (k >= n_swaps - 1 - (min(2, n_swaps - 1) - ball_moves))
            if need_ball:
                ball_cands = [p for p in cands if cur_ball_slot in p]
                if ball_cands:
                    cands = ball_cands
        pair = cands[int(rng.integers(0, len(cands)))]
        swaps.append(pair)
        if cur_ball_slot == pair[0]:
            cur_ball_slot = pair[1]
            ball_moves += 1
        elif cur_ball_slot == pair[1]:
            cur_ball_slot = pair[0]
            ball_moves += 1
    return swaps


def shuffle_keyframes(
    seed: int = 0,
    n_swaps: int = 5,
    cover_s: float = 1.4,
    swap_s: float = 1.4,
    pause_s: float = 0.25,
    dt: float = 0.02,
    table_top_z: float = 0.0,
) -> tuple[list[tuple[float, dict[str, list[float]]]], dict]:
    """Generate 50 Hz (t, {name: [x,y,z,qw,qx,qy,qz]}) frames for cover + smooth semicircular swaps.

    Returns (frames, summary_dict) where summary_dict records initial/final slot of each cup & the ball.
    """
    cz = cup_z(table_top_z)
    bz = ball_z(table_top_z)
    b_slot = initial_ball_slot(seed)
    target_cup = CUP_NAMES[b_slot]
    swaps = generate_swaps(seed, n_swaps=n_swaps)

    # Current mapping: slot_index -> cup_name
    slot_cup = list(CUP_NAMES)
    frames: list[tuple[float, dict[str, list[float]]]] = []
    t = 0.0

    def pose_dict(cup_xy_z: dict[str, tuple[float, float, float]], b_xy: tuple[float, float]) -> dict[str, list[float]]:
        out = {name: [float(x), float(y), float(z), 1.0, 0.0, 0.0, 0.0] for name, (x, y, z) in cup_xy_z.items()}
        out["ball"] = [float(b_xy[0]), float(b_xy[1]), float(bz), 1.0, 0.0, 0.0, 0.0]
        return out

    # Phase A: Cover the ball by lifting target_cup over it and setting it down smoothly
    n_cov = max(2, int(round(cover_s / dt)))
    for k in range(n_cov + 1):
        u = k / n_cov
        s = _smoothstep5(u)
        pos = {CUP_NAMES[i]: (SLOT_X, SLOT_YS[i], cz) for i in range(3)}
        cx = SLOT_X + PRE_COVER_DX * (1.0 - s)
        cy = SLOT_YS[b_slot]
        # Lift 9 cm high in the middle of the cover arc so the rim easily clears the 3 cm ball
        lift = 0.09 * math.sin(math.pi * s)
        pos[target_cup] = (cx, cy, cz + lift)
        frames.append((t, pose_dict(pos, (SLOT_X, SLOT_YS[b_slot]))))
        t += dt

    # Short pause after covering
    n_pause = max(1, int(round(pause_s / dt)))
    base_pos = {slot_cup[i]: (SLOT_X, SLOT_YS[i], cz) for i in range(3)}
    for _ in range(n_pause):
        frames.append((t, pose_dict(base_pos, (SLOT_X, SLOT_YS[b_slot]))))
        t += dt

    # Phase B: Semicircular non-colliding swaps
    n_step = max(2, int(round(swap_s / dt)))
    for i, j in swaps:
        cup_a, cup_b = slot_cup[i], slot_cup[j]
        ya, yb = SLOT_YS[i], SLOT_YS[j]
        ym = 0.5 * (ya + yb)
        half = 0.5 * (ya - yb)
        # Arc radius in x: 0.088 m clears stationary middle cup (diameter 0.072 m) with >16 mm margin
        arc_x = 0.088 if abs(i - j) == 2 else 0.065
        for k in range(n_step + 1):
            s = _smoothstep5(k / n_step)
            theta = math.pi * s
            pos = {slot_cup[m]: (SLOT_X, SLOT_YS[m], cz) for m in range(3)}
            pos[cup_a] = (SLOT_X + arc_x * math.sin(theta), ym + half * math.cos(theta), cz)
            pos[cup_b] = (SLOT_X - arc_x * math.sin(theta), ym - half * math.cos(theta), cz)
            bx, by, _ = pos[target_cup]
            frames.append((t, pose_dict(pos, (bx, by))))
            t += dt
        slot_cup[i], slot_cup[j] = slot_cup[j], slot_cup[i]
        settled = {slot_cup[m]: (SLOT_X, SLOT_YS[m], cz) for m in range(3)}
        bx, by, _ = settled[target_cup]
        for _ in range(n_pause):
            frames.append((t, pose_dict(settled, (bx, by))))
            t += dt

    final_ball_slot = slot_cup.index(target_cup)
    slot_names = ("left", "center", "right")
    summary = {
        "seed": int(seed),
        "target_cup": target_cup,
        "initial_slot": b_slot,
        "initial_slot_name": slot_names[b_slot],
        "final_slot": final_ball_slot,
        "final_slot_name": slot_names[final_ball_slot],
        "final_ball_xy": [SLOT_X, SLOT_YS[final_ball_slot]],
        "swaps": swaps,
        "final_slot_cups": list(slot_cup),
        "duration_s": round(t, 2),
    }
    return frames, summary


def check(backend) -> dict:
    """Evaluate whether the agent lifted/uncovered ONLY the winning cup to reveal the yellow ball."""
    info = (backend.cfg.noise_info or {}).get(SCENE) or {}
    target_cup = info.get("target_cup") or CUP_NAMES[initial_ball_slot(0)]
    tz = float(backend.cfg.table_top_z)
    cz = cup_z(tz)

    ball_T = backend.object_pose("ball")
    ball_xy = ball_T[:2, 3]
    cups = {}
    for name in CUP_NAMES:
        T = backend.object_pose(name)
        z = float(T[2, 3])
        xy = T[:2, 3]
        dist_ball = float(np.linalg.norm(xy - ball_xy))
        lifted = z > (cz + 0.065)
        moved_off_ball = dist_ball > 0.065
        cups[name] = {
            "xyz": [round(float(v), 4) for v in T[:3, 3]],
            "lift_m": round(z - cz, 4),
            "dist_to_ball_m": round(dist_ball, 4),
            "lifted": bool(lifted),
            "revealed": bool(lifted or moved_off_ball),
        }

    win_revealed = bool(cups[target_cup]["revealed"])
    decoys = [n for n in CUP_NAMES if n != target_cup]
    decoys_lifted = [n for n in decoys if cups[n]["lifted"]]
    # Also ensure no decoy cup was somehow placed on top of the ball
    any_decoy_covering = any(cups[n]["dist_to_ball_m"] < 0.045 and not cups[n]["lifted"] for n in decoys)
    shuffled = bool(info.get("shuffled"))               # set by the dealer's last frame: before it the ball lies
    success = bool(shuffled and win_revealed and not decoys_lifted and not any_decoy_covering)   # in view
    return {
        "success": success,
        "shuffled": shuffled,
        "target_cup": target_cup,
        "ball_xyz": [round(float(v), 4) for v in ball_T[:3, 3]],
        "winning_cup_revealed": win_revealed,
        "decoys_lifted": decoys_lifted,
        "cups": cups,
    }
