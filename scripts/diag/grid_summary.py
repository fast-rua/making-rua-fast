"""The fork-versus-ORA grasp grid (scripts/diag/grasp_grid.py, ora_grasp_grid.py) as one table: per kind, close law and
offset, in each sim, the attempts, how many lifted the bowl (it rose LIFT_MM), how the closes ended, and the TCP at
the grasp against the one commanded (the true TCP; median and largest of |error|, and the median vertical error,
positive above). Targets that either sim did not attempt are left out of both (paired).

    python scripts/diag/grid_summary.py FORK.jsonl ORA_ROWS.jsonl [--offsets wall=0,5 across=0,5p]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

LIFT_MM = 20.0


def key(r):
    return (r["kind"], float(r["speed"]), float(r["force"]), str(r.get("offset", r.get("offset_mm"))))


def target(r):
    return (r["seed"], r["bowl"], r["arm"])


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def close_end(r):
    c = r.get("close") or {}
    return c.get("reason") or c.get("state") or c.get("code") or "?"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("fork")
    ap.add_argument("ora")
    a = ap.parse_args(argv)
    fork, ora = rows(a.fork), rows(a.ora)
    ok = {(target(r), key(r)) for r in ora if r.get("attempted")}
    ok &= {(target(r), key(r)) for r in fork if r.get("attempted")}
    cells = defaultdict(lambda: {"fork": [], "ora": []})
    for name, rs in (("fork", fork), ("ora", ora)):
        for r in rs:
            if (target(r), key(r)) in ok:
                cells[key(r)][name].append(r)
    skipped = sorted({(target(r), r.get("why") or r.get("error")) for r in ora if not r.get("attempted")}, key=str)
    print(f"{'kind':6s} {'speed':>5s} {'force':>5s} {'off':>4s} | {'fork lifted':>11s} {'closes':28s} "
          f"{'|err| med/max':>13s} {'dz med':>6s} | {'ORA lifted':>10s} {'closes':40s} {'|err| med/max':>13s} {'dz med':>6s} "
          f"{'tcp rise':>8s}")
    for k in sorted(cells):
        out = []
        for name in ("fork", "ora"):
            rs = cells[k][name]
            lifted = sum(r["rose_mm"] >= LIFT_MM for r in rs)
            ends = Counter(close_end(r) for r in rs)
            err = np.array([r["reached_err_mm"] for r in rs])
            dz = np.array([r["reached_minus_cmd_mm"][2] for r in rs])
            rise = np.array([r.get("tcp_rise_mm", np.nan) for r in rs], float)
            out.append((f"{lifted}/{len(rs)}", dict(ends), f"{np.median(err):.1f}/{err.max():.1f}",
                        f"{np.median(dz):+.1f}", f"{np.nanmedian(rise):.0f}" if np.isfinite(rise).any() else ""))
        (fl, fe, ferr, fdz, _), (ol, oe, oerr, odz, orise) = out
        print(f"{k[0]:6s} {k[1]:5.2f} {k[2]:5.0f} {k[3]:>4s} | {fl:>11s} {str(fe):28s} {ferr:>13s} {fdz:>6s} | "
              f"{ol:>10s} {str(oe):40s} {oerr:>13s} {odz:>6s} {orise:>8s}")
    print("not attempted in ORA (left out of both):", skipped)


if __name__ == "__main__":
    sys.exit(main())
