"""Sample a process tree's memory and CPU every PERIOD s until its root exits; print a summary JSON at the end
(docs/HOST-YAM.md: an episode's peak RSS and CPU per process, and its systemd scope's memory.peak).

    python scripts/host/procmon.py ROOT_PID OUT.jsonl [PERIOD]

Per sample: load average, the root's cgroup memory.current/memory.peak, and per process: VmRSS, VmHWM (peak RSS),
cumulative CPU s (utime+stime). The processes are those of the root's cgroup (run it under `heavy`, a scope of its
own, so a daemon that leaves the tree, as robot.kernel does, is still counted), else the root's descendants.
"""
import json
import os
import sys
import time

HZ = os.sysconf("SC_CLK_TCK")


def children_map():
    kids = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(name))
    return kids


def tree(root):
    kids, out, todo = children_map(), [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def proc_info(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            st = dict(line.split(":", 1) for line in f if ":" in line)
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:160]
    except OSError:
        return None
    kb = lambda k: int(st.get(k, "0 kB").split()[0]) if k in st else 0
    return {"pid": pid, "cmd": cmd, "rss_mb": kb("VmRSS") / 1024, "hwm_mb": kb("VmHWM") / 1024,
            "cpu_s": (int(fields[11]) + int(fields[12])) / HZ}


def cgroup_of(pid):
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            rel = f.read().strip().split("::", 1)[1]
        return "/sys/fs/cgroup" + rel
    except (OSError, IndexError):
        return None


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def main():
    root, out = int(sys.argv[1]), sys.argv[2]
    period = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    cg = cgroup_of(root)
    best = {}                       # pid -> last info (peak hwm, last cpu)
    first_cpu = {}
    t0 = time.time()
    cg_peak = 0
    loads = []
    with open(out, "w") as f:
        while os.path.exists(f"/proc/{root}"):
            now = time.time()
            la = os.getloadavg()
            loads.append(la[0])
            pids = tree(root)
            try:
                with open(f"{cg}/cgroup.procs") as cf:
                    pids = sorted(set(pids) | {int(x) for x in cf.read().split()} - {os.getpid()})
            except (OSError, TypeError, ValueError):
                pass
            procs = [p for p in (proc_info(x) for x in pids) if p]
            for p in procs:
                first_cpu.setdefault(p["pid"], (now, p["cpu_s"]))
                p["first"], p["last_t"] = first_cpu[p["pid"]], now      # the latest sample: VmHWM is the peak
                best[p["pid"]] = p
            cur, peak = (read_int(f"{cg}/memory.current"), read_int(f"{cg}/memory.peak")) if cg else (None, None)
            cg_peak = max(cg_peak, peak or 0)
            tot_rss = sum(p["rss_mb"] for p in procs)
            f.write(json.dumps({"t": round(now - t0, 2), "load": la, "cg_current_mb": (cur or 0) / 2**20,
                                "cg_peak_mb": (peak or 0) / 2**20, "tree_rss_mb": round(tot_rss, 1),
                                "procs": [{k: p[k] for k in ("pid", "cmd", "rss_mb", "hwm_mb", "cpu_s")}
                                          for p in procs]}) + "\n")
            f.flush()
            time.sleep(period)
    summ = []
    for pid, p in best.items():
        (ta, ca) = p["first"]
        dt = max(1e-6, p["last_t"] - ta)
        summ.append({"pid": pid, "cmd": p["cmd"], "peak_rss_mb": round(p["hwm_mb"], 1),
                     "cpu_s": round(p["cpu_s"] - ca, 2), "seen_s": round(dt, 1),
                     "cpu_pct_avg": round(100 * (p["cpu_s"] - ca) / dt, 1)})
    summ.sort(key=lambda x: -x["peak_rss_mb"])
    print(json.dumps({"cgroup": cg, "cg_peak_mb": round(cg_peak / 2**20, 1), "wall_s": round(time.time() - t0, 1),
                      "load1_min": min(loads) if loads else None, "load1_max": max(loads) if loads else None,
                      "procs": summ[:15]}, indent=1))


if __name__ == "__main__":
    main()
