"""Batched IK in the client's own process: many target poses solved at once, vectorised in numpy over (targets x seeds),
on the arm's URDF from r.description (`arms[arm]`, written from the driver's own kinematic model, so its forward
kinematics is the driver's). It is a coarse filter: the driver's r.reachable gives the final answer (the fence, the
gripper floor, the arms' separation, line paths, the solutions it remembers).

The solve is the driver's damped least squares (robotd/core/kinematics.py, Kinematics.ik): the same seeds (the start,
halfway to the middle of the range, six fixed random ones), damping, step bound, weights, tolerances and free axes;
a seed whose error has stopped moving far from the target is given up, and a near miss is polished, as there. It
does not try the driver's turns about the tool axis for free='yaw' (only the masked solve) nor its remembered
solutions.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

TOL_POS, TOL_ROT = 2e-4, 2e-3          # as Kinematics.ik
WEIGHTS = (1.0, 0.6)
LAM, STEP = 0.05, 0.3
PINNED_ITERS, PINNED_SPREAD, NEAR_M, NEAR_RAD = 25, 1e-3, 0.01, 0.05
POLISH_MAX_M = 0.01                    # as the driver: a closest miss within this is polished

_chains: dict = {}


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    T = np.eye(4)
    o = el.find("origin")
    if o is not None:
        T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


class Chain:
    """One arm's serial chain from its URDF: base link to TCP link, the world pose of the base in front."""

    def __init__(self, urdf: str, base_link: str, tcp_link: str, joints: list, T_world_base):
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        steps, link = [], tcp_link
        while link != base_link:
            j = by_child[link]
            steps.append(j)
            link = j.find("parent").get("link")
        self.steps = []                       # (fixed 4x4 to the joint, index of the joint or None, unit axis)
        self.lo, self.hi, self.names = [], [], []
        for j in reversed(steps):
            if j.get("type") in ("revolute", "continuous"):
                ax = np.array([float(v) for v in (j.find("axis").get("xyz") if j.find("axis") is not None
                                                  else "1 0 0").split()])
                lim = j.find("limit")
                self.lo.append(float(lim.get("lower", -np.pi)) if lim is not None else -np.pi)
                self.hi.append(float(lim.get("upper", np.pi)) if lim is not None else np.pi)
                self.names.append(j.get("name"))
                self.steps.append((_origin(j), len(self.names) - 1, ax / np.linalg.norm(ax)))
            elif j.get("type") == "fixed":
                self.steps.append((_origin(j), None, None))
            else:
                raise ValueError(f"{urdf}: joint {j.get('name')} of type {j.get('type')} is not supported")
        if self.names != list(joints):
            raise ValueError(f"{urdf}: chain joints {self.names} are not the description's {list(joints)}")
        self.lo, self.hi = np.array(self.lo), np.array(self.hi)
        self.T_world_base = np.asarray(T_world_base, float)

    def fk(self, q: np.ndarray, tcp=None, jac: bool = False):
        """q (B, n) -> world poses (B, 4, 4) of the TCP link (times tcp), and with jac the (B, 6, n) Jacobian of that
        point (linear on top, world-aligned)."""
        B = q.shape[0]
        T = np.broadcast_to(self.T_world_base, (B, 4, 4)).copy()
        axes, anchors = [], []
        for Tf, k, ax in self.steps:
            T = T @ Tf
            if k is None:
                continue
            w = T[:, :3, :3] @ ax                                     # (B, 3) world axis
            axes.append(w)
            anchors.append(T[:, :3, 3].copy())
            T = T @ _rot(ax, q[:, k])
        if tcp is not None:
            T = T @ np.asarray(tcp, float)
        if not jac:
            return T
        p = T[:, :3, 3]
        J = np.empty((B, 6, len(axes)))
        for i, (w, a) in enumerate(zip(axes, anchors)):
            J[:, :3, i] = np.cross(w, p - a)
            J[:, 3:, i] = w
        return T, J


def _rot(ax, th):
    """(B, 4, 4) rotations by th (B,) about the fixed unit axis ax."""
    x, y, z = ax
    c, s = np.cos(th), np.sin(th)
    C = 1.0 - c
    R = np.zeros((len(th), 4, 4))
    R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = c + x * x * C, x * y * C - z * s, x * z * C + y * s
    R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = y * x * C + z * s, c + y * y * C, y * z * C - x * s
    R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = z * x * C - y * s, z * y * C + x * s, c + z * z * C
    R[:, 3, 3] = 1.0
    return R


def chain(description: dict, arm: str) -> Chain:
    a = description["arms"][arm]
    key = (a["urdf"], arm)
    if key not in _chains:
        _chains[key] = Chain(a["urdf"], a["base_link"], a["tcp_link"], a["joints"], a["T_world_base"])
    return _chains[key]


def _rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def _rows(free):
    if free in (None, "yaw180"):
        return [0, 1, 2, 3, 4, 5]
    if free == "yaw":
        return [0, 1, 2, 3, 4]
    if free == "rotation":
        return [0, 1, 2]
    raise ValueError(f"free must be one of ('yaw', 'yaw180', 'rotation'), got {free!r}")


def _errors(Tt, T, rows):
    """(B, len(rows)) errors as Kinematics.ik weighs them: position, and the rotation in the target's frame."""
    e = np.empty((len(T), 6))
    e[:, :3] = Tt[:, :3, 3] - T[:, :3, 3]
    rv = _rotvec(Tt[:, :3, :3] @ np.transpose(T[:, :3, :3], (0, 2, 1)))
    e[:, 3:] = np.einsum("bji,bj->bi", Tt[:, :3, :3], rv)           # R_target^T rotvec
    return e[:, rows]


def solve(ch: Chain, targets, q0, free=None, tcp=None, iters: int = 300, restarts: int = 6):
    """targets (B, 4, 4) -> (q (B, n), ok (B,), position error (B,), rotation error (B,), over the rows free= leaves
    constrained). Each target's answer is its first seed (in the driver's order) that reaches, else its closest miss."""
    Tt = np.asarray(targets, float).reshape(-1, 4, 4)
    B, n = len(Tt), len(ch.names)
    lo, hi = ch.lo, ch.hi
    q0 = np.clip(np.asarray(q0, float).reshape(n), lo, hi)
    rng = np.random.default_rng(0)
    seeds = [q0, np.clip(q0 * 0.5 + 0.5 * (lo + hi) / 2, lo, hi)]
    seeds += [rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)) for _ in range(restarts)]
    S = len(seeds)
    rows = _rows(free)
    r = len(rows)
    W = np.array([WEIGHTS[0]] * 3 + [WEIGHTS[1]] * 3)[rows]
    q = np.repeat(np.stack(seeds)[None], B, 0).reshape(B * S, n)
    tgt = np.repeat(Tt, S, 0)
    seed_of = np.tile(np.arange(S), B)
    target_of = np.repeat(np.arange(B), S)
    active = np.ones(B * S, bool)
    done = np.zeros(B * S, bool)
    first = np.full(B, S)                    # the lowest seed index that reached, per target
    hist = np.full((B * S, PINNED_ITERS), np.nan)
    reg = LAM ** 2 * np.eye(r)
    for it in range(iters):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        T, J = ch.fk(q[idx], tcp, jac=True)
        e = _errors(tgt[idx], T, rows)
        ep = np.linalg.norm(e[:, :3], axis=1)
        er = np.linalg.norm(e[:, 3:], axis=1) if r > 3 else np.zeros(len(idx))
        hit = (ep < TOL_POS) & (er < TOL_ROT)
        if hit.any():
            h = idx[hit]
            done[h] = True
            np.minimum.at(first, target_of[h], seed_of[h])
        c = np.linalg.norm(e * W, axis=1)
        hist[idx, it % PINNED_ITERS] = c
        spread = np.nanmax(hist[idx], 1) - np.nanmin(hist[idx], 1)
        pinned = (it >= PINNED_ITERS - 1) & (spread < PINNED_SPREAD * c) & ((ep > NEAR_M) | (er > NEAR_RAD))
        stop = hit | pinned | (seed_of[idx] > first[target_of[idx]])   # a lower seed of its target reached
        go = ~stop
        active[idx[stop]] = False
        if not go.any():
            continue
        g = idx[go]
        M = np.zeros((len(g), 6, 6))
        M[:, :3, :3] = np.eye(3)
        M[:, 3:, 3:] = np.transpose(tgt[g, :3, :3], (0, 2, 1))
        Jw = (M @ J[go])[:, rows, :] * W[None, :, None]
        ew = e[go] * W
        A = Jw @ np.transpose(Jw, (0, 2, 1)) + reg
        dq = np.einsum("bri,br->bi", Jw, np.linalg.solve(A, ew[..., None])[..., 0])
        nrm = np.linalg.norm(dq, axis=1)
        dq *= np.where(nrm > STEP, STEP / np.maximum(nrm, 1e-12), 1.0)[:, None]
        q[g] = np.clip(q[g] + dq, lo, hi)
    T = ch.fk(q, tcp)
    e = _errors(tgt, T, rows)
    ep = np.linalg.norm(e[:, :3], axis=1).reshape(B, S)
    er = (np.linalg.norm(e[:, 3:], axis=1) if r > 3 else np.zeros(B * S)).reshape(B, S)
    ok = first < S
    pick = np.where(ok, np.minimum(first, S - 1), np.argmin(ep, 1))
    qs = q.reshape(B, S, n)[np.arange(B), pick]
    ep, er = ep[np.arange(B), pick], er[np.arange(B), pick]
    near = np.flatnonzero(~ok & (ep <= POLISH_MAX_M))
    if len(near):                                             # the driver's last try: a polish from the closest miss
        qp, okp, epp, erp = _polish(ch, Tt[near], qs[near], rows, W, tcp, iters)
        qs[near], ok[near], ep[near], er[near] = qp, okp, epp, erp
    return qs, ok, ep, er


def _polish(ch, Tt, q, rows, W, tcp, iters):
    """Kinematics.ik_polish for many at once: Levenberg-Marquardt, the damping halved after a step that lowers the
    weighted error and tripled (the step undone) after one that does not."""
    lo, hi, r = ch.lo, ch.hi, len(rows)
    M = np.zeros((len(Tt), 6, 6))
    M[:, :3, :3] = np.eye(3)
    M[:, 3:, 3:] = np.transpose(Tt[:, :3, :3], (0, 2, 1))
    e = _errors(Tt, ch.fk(q, tcp), rows)
    cost = np.linalg.norm(e * W, axis=1)
    lam = np.full(len(Tt), LAM)
    for _ in range(iters):
        ep = np.linalg.norm(e[:, :3], axis=1)
        er = np.linalg.norm(e[:, 3:], axis=1) if r > 3 else np.zeros(len(e))
        live = ~((ep < TOL_POS) & (er < TOL_ROT))
        if not live.any():
            break
        g = np.flatnonzero(live)
        _, J = ch.fk(q[g], tcp, jac=True)
        Jw = (M[g] @ J)[:, rows, :] * W[None, :, None]
        A = Jw @ np.transpose(Jw, (0, 2, 1)) + (lam[g] ** 2)[:, None, None] * np.eye(r)
        dq = np.einsum("bri,br->bi", Jw, np.linalg.solve(A, (e[g] * W)[..., None])[..., 0])
        nrm = np.linalg.norm(dq, axis=1)
        dq *= np.where(nrm > STEP, STEP / np.maximum(nrm, 1e-12), 1.0)[:, None]
        qn = np.clip(q[g] + dq, lo, hi)
        en = _errors(Tt[g], ch.fk(qn, tcp), rows)
        cn = np.linalg.norm(en * W, axis=1)
        better = cn < cost[g]
        b = g[better]
        q[b], e[b], cost[b] = qn[better], en[better], cn[better]
        lam[b] = np.maximum(lam[b] * 0.5, 1e-4)
        w = g[~better]
        lam[w] = np.minimum(lam[w] * 3.0, 10.0)
    ep = np.linalg.norm(e[:, :3], axis=1)
    er = np.linalg.norm(e[:, 3:], axis=1) if r > 3 else np.zeros(len(e))
    return q, (ep < TOL_POS) & (er < TOL_ROT), ep, er


def ik_batch(description: dict, arm: str, targets, q0, free=None, tcp=None) -> dict:
    """Many targets at once (see the module): {"joints": names, "ok" (B,), "q" (B, n), "pos_err_m" (B,), "rot_err_rad"
    (B,: the rotation rows free= leaves), "limit_margin_rad" (B,: the closest joint limit)}."""
    ch = chain(description, arm)
    Tt = np.asarray(targets, float).reshape(-1, 4, 4)
    q, ok, ep, er = solve(ch, Tt, q0, "yaw" if free == "yaw" else "rotation" if free == "rotation" else None, tcp)
    if free == "yaw180":                                      # the half turn about the tool axis too
        Rz = np.diag([-1.0, -1.0, 1.0, 1.0])
        q2, ok2, ep2, er2 = solve(ch, Tt @ Rz, q0, None, tcp)
        use = ~ok & (ok2 | (ep2 < ep))
        q, ok, ep, er = np.where(use[:, None], q2, q), ok | ok2, np.where(use, ep2, ep), np.where(use, er2, er)
    margin = np.minimum(q - ch.lo, ch.hi - q).min(1)
    return {"joints": list(ch.names), "ok": ok, "q": q, "pos_err_m": ep, "rot_err_rad": er,
            "limit_margin_rad": margin}
