"""robotd.server with measurement probes (nothing else changes), for scripts/host/rt_load.py:

- every realtime tick's lateness, as MujocoYamBackend._pace computes it (now minus the tick's deadline, after its
  physics; negative = early), with the time;
- what else in the process could hold the interpreter (GIL) while a tick waits: every camera render on the EGL
  thread (_render_cameras: posing, colour, depth, copies), every large reply's JSON encoding (robot.rpc.dumps of over
  100 kB: the frames as base64) and every PNG the recorder writes (robotd.core.recorder: each grabbed frame, colour
  and depth); with --cameras (camerad renders), every camera_state read for camerad ("snapshot").

For the ticks more than 1, 4 and 10 ms late: how much of each one's wait ([now - lateness, now]) each activity
overlapped (they run in different threads and overlap each other), and which overlapped it most. RT_SKIP_PNG=1 (a
diagnostic): the recorder writes no frame PNGs, to see the lateness without them. At exit: $RT_TRACE (.npz: ticks,
intervals) and a summary JSON beside it (.json).

    RT_TRACE=OUT.npz python scripts/host/rt_robotd.py ROBOTD_ARGS...
"""
import atexit
import json
import os
import runpy
import sys
import time

import numpy as np

from robot import rpc
from robotd.backends import mujoco_sim as ms
from robotd.core import recorder as rec

OUT = os.environ["RT_TRACE"]
TICKS: list = []                                         # (perf_counter, lateness s)
SPANS = {"render": [], "encode": [], "png": [], "snapshot": []}   # (start, end) perf_counter
RENDER_KIND: list = []                                   # per render: (cameras, depth)

_pace0, _render0, _dumps0 = ms.MujocoYamBackend._pace, ms.MujocoYamBackend._render_cameras, rpc.dumps
_png0 = rec.write_png


def _pace(self, dt, t_wall):
    now = time.perf_counter()
    nt = self._next_tick
    _pace0(self, dt, t_wall)
    if nt is not None:
        TICKS.append((now, now - (nt + dt)))


def _timed(kind, fn, extra=None):
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            SPANS[kind].append((t0, time.perf_counter()))
            if extra is not None:
                extra(a)
    return wrapper


def _dumps(obj):
    t0 = time.perf_counter()
    out = _dumps0(obj)
    if len(out) > 100_000:
        SPANS["encode"].append((t0, time.perf_counter()))
    return out


ms.MujocoYamBackend._pace = _pace
ms.MujocoYamBackend._render_cameras = _timed(
    "render", _render0, lambda a: RENDER_KIND.append((len(list(a[1] or ms.S.CAMERAS)), bool(a[2]))))
rpc.dumps = _dumps
ms.MujocoYamBackend.camera_state = _timed("snapshot", ms.MujocoYamBackend.camera_state)
if os.environ.get("RT_SKIP_PNG"):
    rec.write_png = rec._write_depth = lambda *a, **k: None
else:
    rec.write_png = _timed("png", _png0)          # a depth frame's _write_depth calls write_png: one span each


def _union(s):
    out = []
    for a, b in sorted(map(tuple, s)):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return np.array(out, float).reshape(-1, 2)


def _pct(x, q):
    return round(float(np.percentile(x, q)) * 1000, 3) if len(x) else None


def _dump():
    t = np.array(TICKS, float).reshape(-1, 2)
    spans = {k: np.array(v, float).reshape(-1, 2) for k, v in SPANS.items()}
    merged = {k: _union(s) for k, s in spans.items()}
    late = np.clip(t[:, 1], 0, None)
    lt = late[late > 0]
    overlap = {}
    for thr in (0.001, 0.004, 0.010):
        most = dict.fromkeys(list(SPANS) + ["none"], 0)
        frac = dict.fromkeys(SPANS, 0.0)
        waits = t[t[:, 1] > thr]
        for now, x in waits:
            a, b = now - x, now
            over = {k: float(np.sum(np.clip(np.minimum(b, s[:, 1]) - np.maximum(a, s[:, 0]), 0, None)))
                    for k, s in merged.items()}
            most[max(over, key=over.get) if max(over.values(), default=0) > 0 else "none"] += 1
            for k in over:
                frac[k] += over[k] / x
        overlap[f"over_{thr * 1000:g}ms"] = {"ticks": int(len(waits)), "most": most,
                                             "mean_fraction_of_wait": {k: round(v / max(1, len(waits)), 2)
                                                                       for k, v in frac.items()}}
    span_s = (t[-1, 0] - t[0, 0]) if len(t) > 1 else 1.0
    dur = {k: (s[:, 1] - s[:, 0]) for k, s in spans.items()}
    busy = {k: round(100 * float((s[:, 1] - s[:, 0]).sum()) / span_s, 1) for k, s in merged.items()}
    kinds = np.array(RENDER_KIND, float).reshape(-1, 2)
    rd = dur["render"][:len(kinds)]
    summ = {"ticks": int(len(t)), "late_ticks": int(len(lt)), "late_pct": round(100 * len(lt) / max(1, len(t)), 2),
            "late_over_1ms": int((late > 0.001).sum()), "late_over_4ms": int((late > 0.004).sum()),
            "late_over_10ms": int((late > 0.010).sum()),
            "lateness_all_ms": {"p50": _pct(late, 50), "p90": _pct(late, 90), "p99": _pct(late, 99),
                                "p999": _pct(late, 99.9), "max": _pct(late, 100)},
            "lateness_late_ticks_ms": {"p50": _pct(lt, 50), "p90": _pct(lt, 90), "p99": _pct(lt, 99),
                                       "max": _pct(lt, 100)},
            "late_waits_overlapped_by": overlap, "skip_png": bool(os.environ.get("RT_SKIP_PNG")),
            "activity": {k: {"n": int(len(d)), "p50_ms": _pct(d, 50), "p90_ms": _pct(d, 90), "max_ms": _pct(d, 100),
                             "busy_pct": busy[k]} for k, d in dur.items()},
            "render_ms_by_kind": {f"{int(n)}cam_{'rgbd' if dp else 'rgb'}": {"n": int(m.sum()), "p50": _pct(rd[m], 50),
                                                                            "p90": _pct(rd[m], 90)}
                                  for n, dp in sorted({(x[0], x[1]) for x in kinds})
                                  for m in [(kinds[:, 0] == n) & (kinds[:, 1] == dp)]}}
    np.savez(OUT, ticks=t, **{f"span_{k}": s for k, s in spans.items()}, render_kind=kinds)
    with open(OUT.replace(".npz", ".json"), "w") as f:
        json.dump(summ, f, indent=1)


atexit.register(_dump)
sys.argv = ["robotd.server"] + sys.argv[1:]
runpy.run_module("robotd.server", run_name="__main__", alter_sys=True)
