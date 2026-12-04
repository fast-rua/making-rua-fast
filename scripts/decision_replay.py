"""Decision-point replay: send the exact request a recorded Pi run made at a decision point to another model or with
another AGENTS.md, N times, and count what the reply chose to do. It answers model-behaviour questions (does the model
queue the next action while one runs? does GPT-6 Astra do it more than DeepSeek? does --playbook change it?) on
identical states, where live runs differ in everything at once.

    python scripts/decision_replay.py verify RUN [RUN ...]            # rebuild every request, compare with the log
    python scripts/decision_replay.py points RUN [RUN ...] [--out F]  # each request's state, response class, history
    python scripts/decision_replay.py select RUN [RUN ...] --prefer RUN... --max 38 --out states.json
    python scripts/decision_replay.py replay states.json --variant b200_dsk1017_low_16k -n 3 \
        --variant b200_dsk1017_low_16k:playbook=true -n 3 --out samples.jsonl [--budget cliproxy_gpt6_astra_low_16k=80]
    python scripts/decision_replay.py table samples.jsonl
    python scripts/decision_replay.py context RUN [RUN ...] [--setting baseline --setting vnext] [--out F]

How a request is rebuilt, and what verify checks: scripts/decision/dr_requests.py. The states and the classes of a
response (from its first tool call): scripts/decision/dr_points.py. The variants (a Pi profile of
scripts/agent_run_real.py for the model; agents_md() toggles for the prompt): scripts/decision/dr_variants.py. A
variant changes only the request's "model" and, with toggles, the AGENTS.md text in its system message; every other
byte is the recorded request's. A variant equal to the run's own (its model, no toggles) is checked to be the
recorded request byte for byte (its size and message hashes as the proxy logged them).

select: the decision points worth replaying, in this order, up to --max: states with a clean history (no earlier
start_wait or blocking_motion) from the --prefer runs, then from the others; then contaminated states with an action
running or just after a report; then contaminated idle states whose recorded response moved the arms, spread evenly
over the --prefer runs. States: action_running, after_report, idle (or moving_other) whose recorded response moved.

replay: per endpoint at most --parallel requests in flight (2), a failed request retried after 5, 20 and 60 s
(429, 5xx, a dropped connection), every attempt counted against the profile's --budget. Each sample is one JSON line
(variant, run, k, state, history, source model, recorded class, the reply's first tool call and its class, latency,
tokens); a rerun with the same --out skips the samples already there. The bodies sent are kept (gzip) next to --out.
Keys are read from the profiles' key files and are never printed or written.

context: what each request of a run carries under each context setting (pi_context.js, or --context vnext's ORA
Context vNext), rebuilt from the run's session with no model: bytes, estimated tokens, the previous request's prefix
kept or not, the uncached part, and what changed the requests (scripts/decision/dr_context.py). verify --rebuilt
rebuilds every request even where the run saved its body, and compares the two byte for byte.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "decision"), HERE]
import dr_context as C                                     # noqa: E402
import dr_points as D                                      # noqa: E402
import dr_requests as R                                    # noqa: E402
import dr_variants as V                                    # noqa: E402

RETRY_S = (5.0, 20.0, 60.0)
TIMEOUT_S = 600.0


# ------------------------------------------------------------------------------------------------ verify, points
def cmd_verify(runs: list, rebuilt: bool = False) -> int:
    total = exact = 0
    for run in runs:
        v = R.verify(run, rebuilt=rebuilt)
        total, exact = total + v["requests"], exact + v["exact"]
        bad = [r for r in v["rows"] if not r["exact"]]
        print(f"{v['run']}: {v['exact']}/{v['requests']} exact (proxy log: {v['recorded']} requests)"
              + (f"; prunes at {[r['k'] for r in v['rows'] if r['prune']]}" if any(r['prune'] for r in v['rows']) else ""))
        for r in bad[:10]:
            print("   mismatch", {k: r[k] for k in ("k", "messages", "rec_messages", "images", "rec_images", "bytes",
                                                    "rec_bytes", "same_messages", "rec_same_messages", "dumped")})
    print(f"total: {exact}/{total} requests rebuilt exactly")
    return 0 if exact == total else 1


def cmd_context(runs: list, settings: list, out: str | None) -> int:
    f = open(out, "w") if out else None
    for run in runs:
        name = os.path.basename(os.path.normpath(run))
        for setting in settings:
            rows = C.requests(run, setting)
            s = C.summary(rows)
            own = " (the run's own)" if setting == R.context_setting(run) else ""
            print(f"\n{name}, {setting}{own}: {s['requests']} requests")
            print("   k      bytes  est_tok  msgs img  prefix        uncached_B  unc_tok  change")
            for r in rows:
                prefix = "-" if r["kept"] is None else ("kept" if r["kept"] else f"{r['same']} of prev")
                change = (f"prune {r['prune']['images']} images, {r['prune']['removed']} removed" if "prune" in r else
                          f"{r['event']['kind']} exchanges {r['event']['exchanges']}" if "event" in r else "")
                print(f"  {r['k']:3d} {r['bytes']:10d} {r['est_tokens']:8d} {r['messages']:5d} {r['images']:3d}  "
                      f"{prefix:12s} {r['uncached_bytes']:10d} {r['uncached_est_tokens']:8d}  {change}")
            print(f"  total: {s['bytes']} bytes sent (max {s['max_bytes']}), {s['est_tokens']} est. tokens; "
                  f"prefix broken at {s['prefix_breaks']}; uncached {s['uncached_bytes']} bytes, "
                  f"{s['uncached_est_tokens']} est. tokens"
                  + (f"; recorded: {s['rec_prompt']} prompt tokens, {s['rec_uncached']} uncached" if "rec_prompt" in s
                     else ""))
            if f:
                for r in rows:
                    f.write(json.dumps({"run": name, "setting": setting, **r}) + "\n")
                f.write(json.dumps({"run": name, "setting": setting, "summary": s}) + "\n")
    if f:
        f.close()
    return 0


def public(p: dict) -> dict:
    return {k: v for k, v in p.items() if k != "files"}


def cmd_points(runs: list, out: str | None) -> int:
    f = open(out, "w") if out else None
    for run in runs:
        pts = D.decision_points(run)
        c = collections.Counter((p["label"], p["history"]) for p in pts)
        moved = collections.Counter(p["recorded"]["class"] for p in pts if p["recorded"]["class"] in D.MOTION_CLASSES)
        print(f"{pts[0]['run'] if pts else run}: {len(pts)} requests; source {pts[0]['source_model'] if pts else '?'}")
        print("   states:", dict(sorted(c.items())))
        print("   recorded motions:", dict(moved))
        for p in pts:
            if f:
                f.write(json.dumps(public(p)) + "\n")
    if f:
        f.close()
    return 0


# ------------------------------------------------------------------------------------------------ select
def interesting(p: dict) -> bool:
    return p["label"] in ("action_running", "after_report") or \
        (p["label"] in ("idle", "moving_other") and p["recorded"]["class"] in D.MOTION_CLASSES)


def _spread(items: list, n: int) -> list:
    if n >= len(items):
        return list(items)
    return [items[min(len(items) - 1, int((j + 0.5) * len(items) / n))] for j in range(n)]


def select(points: dict, prefer: list, max_n: int) -> list:
    """points: {run: [decision points]}. The selection order of the module docstring."""
    names = list(points)
    order = [r for r in names if r in prefer] + [r for r in names if r not in prefer]
    pool = {r: [p for p in points[r] if interesting(p)] for r in names}
    tiers = [[p for r in order if r in prefer for p in pool[r] if p["history"] == "clean"],
             [p for r in order if r not in prefer for p in pool[r] if p["history"] == "clean"],
             [p for r in order for p in pool[r] if p["history"] != "clean" and p["label"] != "idle"
              and p["label"] != "moving_other"]]
    out = []
    for tier in tiers:
        out += tier[:max_n - len(out)]
    left = max_n - len(out)
    rest = {r: [p for p in pool[r] if p["history"] != "clean" and p["label"] in ("idle", "moving_other")]
            for r in order if r in prefer}
    quota = collections.Counter()
    while left > 0 and any(len(rest[r]) > quota[r] for r in rest):
        for r in rest:
            if left > 0 and len(rest[r]) > quota[r]:
                quota[r] += 1
                left -= 1
    for r in rest:
        out += _spread(rest[r], quota[r])
    return out


def cmd_select(runs: list, prefer: list, max_n: int, out: str) -> int:
    points = {}
    for run in runs:
        pts = D.decision_points(run)
        points[pts[0]["run"]] = [{**public(p), "run_dir": os.path.abspath(run)} for p in pts]
    chosen = select(points, [os.path.basename(os.path.normpath(r)) for r in prefer], max_n)
    with open(out, "w") as f:
        json.dump(chosen, f, indent=1)
    c = collections.Counter((p["history"], p["label"], p["run"]) for p in chosen)
    for k, v in sorted(c.items()):
        print(f"   {k[0]:12s} {k[1]:15s} {k[2]:24s} {v}")
    print(f"{len(chosen)} states -> {out}")
    return 0


# ------------------------------------------------------------------------------------------------ variants and bodies
def parse_variant(spec: str, profiles: dict) -> dict:
    """PROFILE[:key=value,...]: a Pi profile and agents_md() toggles (true/false)."""
    name, _, rest = spec.partition(":")
    if name not in profiles:
        raise SystemExit(f"unknown profile {name!r} (PI_PROFILES: {sorted(profiles)})")
    toggles = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        toggles[k.strip()] = v.strip().lower() in ("1", "true", "yes", "on")
    return {"name": spec, "profile": name, "model": profiles[name]["model"], "toggles": toggles}


def build_body(state: dict, base: dict, variant: dict, prompts: dict) -> tuple:
    """(the bytes to send, notes) for a state's recorded request body (base) under a variant."""
    body = dict(base)
    notes = {}
    if variant["toggles"]:
        key = (state["run"], json.dumps(variant["toggles"], sort_keys=True))
        if key not in prompts:
            system = next(m["content"] for m in base["messages"] if m.get("role") == "system")
            prompts[key] = V.agents_md_for(state["run_dir"], system, **variant["toggles"])
        old, new, notes = prompts[key]
        body = V.substitute(body, old, new)
    body["model"] = variant["model"]
    return R.body_bytes(body), notes


def prepare(states: list, variants: list, bodies_dir: str) -> list:
    """Every (state, variant) body, written once under bodies_dir; the recorded variant checked against the log."""
    os.makedirs(bodies_dir, exist_ok=True)
    jobs, prompts = [], {}
    by_run = collections.defaultdict(list)
    for s in states:
        by_run[s["run_dir"]].append(s)
    for run_dir, ss in by_run.items():
        ks = {s["k"] for s in ss}
        recs = R.chat_records(run_dir)
        bases = {k: (b, info.get("raw")) for k, b, info in R.rebuild(run_dir, only=ks) if k in ks}
        for s in ss:
            base, raw0 = bases[s["k"]]
            raw0 = raw0 if raw0 is not None else R.body_bytes(base)
            if len(raw0) != recs[s["k"]].get("req_bytes"):
                raise AssertionError(f"{s['run']} #{s['k']}: rebuilt {len(raw0)} bytes, logged {recs[s['k']].get('req_bytes')}")
            for v in variants:
                raw, notes = build_body(s, base, v, prompts)
                if v["model"] == base.get("model") and not v["toggles"] and raw != raw0:
                    raise AssertionError("the run's own variant is not its recorded request")
                tag = hashlib.sha256(v["name"].encode()).hexdigest()[:8]
                path = os.path.join(bodies_dir, f"{s['run']}-{s['k']:04d}-{tag}.json.gz")
                if not os.path.exists(path):
                    with gzip.open(path, "wb", compresslevel=3) as f:
                        f.write(raw)
                jobs.append({"state": s, "variant": v, "path": path, "bytes": len(raw),
                             "sha256": hashlib.sha256(raw).hexdigest(), "prompt_notes": notes,
                             "recorded_request": v["model"] == base.get("model") and not v["toggles"],
                             "recorded_prompt_tokens": (recs[s["k"]].get("usage") or {}).get("prompt_tokens")})
        del bases
    return jobs


# ------------------------------------------------------------------------------------------------ one request
class Retry(Exception):
    pass


def stream_request(endpoint: str, key: str, body: bytes, session: str, timeout: float = TIMEOUT_S) -> dict:
    """POST body to endpoint/chat/completions and read its stream: the reply's tool calls, text, finish reason,
    usage, first token and total time. Raises Retry for 429, 5xx and dropped connections, RuntimeError otherwise."""
    u = urllib.parse.urlsplit(endpoint)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    t0 = time.time()
    conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
    try:
        conn.request("POST", u.path.rstrip("/") + "/chat/completions", body=body,
                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                              "Accept-Encoding": "identity", "X-Session-Id": session})
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read(4000).decode("utf-8", "replace")
            if resp.status == 429 or resp.status >= 500:
                raise Retry(f"HTTP {resp.status}: {err[:500]}")
            raise RuntimeError(f"HTTP {resp.status}: {err[:1000]}")
        out = {"tool_calls": {}, "text": "", "reasoning": "", "finish": None, "usage": None, "resp_model": None,
               "ttft_s": None}
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            out["usage"] = ev.get("usage") or out["usage"]
            out["resp_model"] = ev.get("model") or out["resp_model"]
            for c in ev.get("choices") or []:
                d = c.get("delta") or {}
                if out["ttft_s"] is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                                              or d.get("tool_calls")):
                    out["ttft_s"] = round(time.time() - t0, 3)
                out["text"] += d.get("content") or ""
                out["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
                for tc in d.get("tool_calls") or []:
                    slot = out["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if c.get("finish_reason"):
                    out["finish"] = c["finish_reason"]
        out["total_s"] = round(time.time() - t0, 3)
        out["tool_calls"] = [out["tool_calls"][i] for i in sorted(out["tool_calls"])]
        if out["finish"] is None:
            raise Retry("the stream ended without a finish reason")
        return out
    except (OSError, http.client.HTTPException) as e:
        raise Retry(repr(e)) from e
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ the replay loop
class Budget:
    """Requests per profile, every attempt counted; a profile without a limit has none."""

    def __init__(self, limits: dict):
        self.limits, self.used, self.lock = dict(limits), collections.Counter(), threading.Lock()

    def take(self, profile: str) -> bool:
        with self.lock:
            if profile in self.limits and self.used[profile] >= self.limits[profile]:
                return False
            self.used[profile] += 1
            return True


def _done(out: str) -> set:
    seen = set()
    if os.path.exists(out):
        for e in R._jsonl(out):
            if not e.get("error"):
                seen.add((e.get("variant"), e.get("run"), e.get("k"), e.get("i")))
    return seen


def replay(jobs: list, n: dict, out: str, endpoints: dict, keys: dict, budget: Budget, parallel: int = 2,
           retry_s: tuple = RETRY_S, files: dict | None = None, log=print) -> dict:
    """Send every job n[variant] times; one JSON line per sample to out. endpoints/keys: per profile. files: {(run,
    k): {path: text}} for the classifier (files the session wrote before the state). Returns request counts per
    profile."""
    done = _done(out)
    lock = threading.Lock()
    tasks = [(j, i) for j in jobs for i in range(n[j["variant"]["name"]])
             if (j["variant"]["name"], j["state"]["run"], j["state"]["k"], i) not in done]
    tasks.sort(key=lambda t: (t[1], t[0]["state"]["run"], t[0]["state"]["k"]))   # sample 0 of all first

    def one(job, i):
        s, v = job["state"], job["variant"]
        with gzip.open(job["path"], "rb") as f:
            body = f.read()
        rec = {"variant": v["name"], "profile": v["profile"], "model": v["model"], "toggles": v["toggles"],
               "run": s["run"], "k": s["k"], "i": i, "label": s["label"], "history": s["history"],
               "source_model": s["source_model"], "recorded_class": s["recorded"]["class"],
               "recorded_request": job["recorded_request"], "slack_s": (s.get("running") or {}).get("slack_s"),
               "recorded_prompt_tokens": job.get("recorded_prompt_tokens"),
               "guard_skipped": bool(job["prompt_notes"].get("guard_skipped")),
               "body_bytes": job["bytes"], "body_sha256": job["sha256"], "attempts": 0, "error": None}
        reply = None
        for attempt in range(len(retry_s) + 1):
            if not budget.take(v["profile"]):
                rec["error"] = "budget"
                break
            rec["attempts"] += 1
            try:
                reply = stream_request(endpoints[v["profile"]], keys[v["profile"]], body,
                                       f"decision-replay-{s['run']}")
                rec["error"] = None
                break
            except Retry as e:
                rec["error"] = f"retry: {e}"
                if attempt < len(retry_s):
                    time.sleep(retry_s[attempt])
            except RuntimeError as e:
                rec["error"] = str(e)
                break
        if reply is not None:
            calls = reply["tool_calls"]
            first = calls[0] if calls else None
            running = s["label"] == "action_running"
            cls = D.classify(first, running, (files or {}).get((s["run"], s["k"])))
            if cls == "end_turn" and reply["finish"] == "length":
                cls = "cut_off"                          # max_tokens reached before a tool call (Pi would go on)
            rec.update(n_tool_calls=len(calls), tool=first["name"] if first else None,
                       arguments=first["arguments"] if first else None, cls=cls,
                       classes=[D.classify(c, running, (files or {}).get((s["run"], s["k"]))) for c in calls],
                       text=reply["text"][:2000], reasoning_chars=len(reply["reasoning"]), finish=reply["finish"],
                       ttft_s=reply["ttft_s"], total_s=reply["total_s"], usage=reply["usage"],
                       resp_model=reply["resp_model"])
        rec["t"] = round(time.time(), 3)
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        log(f"{v['name']} {s['run']}#{s['k']} [{i}] -> {rec.get('cls') or rec['error']}"
            f" ({rec.get('total_s')} s)")
        return rec

    by_endpoint = collections.defaultdict(list)          # one pool per endpoint: at most `parallel` in flight each
    for t in tasks:
        by_endpoint[endpoints[t[0]["variant"]["profile"]]].append(t)
    pools = [cf.ThreadPoolExecutor(max_workers=max(1, parallel)) for _ in by_endpoint]
    futures = [pool.submit(one, *t) for pool, ts in zip(pools, by_endpoint.values()) for t in ts]
    for fut in futures:
        fut.result()
    for pool in pools:
        pool.shutdown()
    return dict(budget.used)


def cmd_replay(a) -> int:
    profiles = V.profiles()
    variants, n = [], {}
    for spec, count in zip(a.variant, a.n + [a.n[-1]] * (len(a.variant) - len(a.n))):
        v = parse_variant(spec, profiles)
        variants.append(v)
        n[v["name"]] = count
    with open(a.states) as f:
        states = json.load(f)
    endpoints = {v["profile"]: profiles[v["profile"]]["endpoint"] for v in variants}
    for e in a.endpoint:
        p, _, url = e.partition("=")
        endpoints[p] = url
    keys = {p: (os.environ[a.key_env] if a.key_env else V.profile_key(profiles[p])) for p in endpoints}
    budget = Budget({p: int(x) for p, _, x in (b.partition("=") for b in a.budget)})
    out = os.path.abspath(a.out)
    jobs = prepare(states, variants, os.path.splitext(out)[0] + "-bodies")
    files = {}
    for run_dir in sorted({s["run_dir"] for s in states}):
        for p in D.decision_points(run_dir):
            files[(p["run"], p["k"])] = p["files"]
    print(f"{len(jobs)} bodies; samples: {sum(n[j['variant']['name']] for j in jobs)}; budget {budget.limits}",
          flush=True)
    used = replay(jobs, n, out, endpoints, keys, budget, a.parallel, files=files,
                  log=lambda s: print(s, flush=True))
    print("requests sent per profile:", used)
    return 0


# ------------------------------------------------------------------------------------------------ the table
def table(samples: list) -> str:
    """Per history, state label and variant: the class of each sample's first tool call, as counts."""
    ok = [s for s in samples if not s.get("error")]
    lines = []
    recorded = {(s["run"], s["k"]): s for s in ok}
    for hist in ("clean", "contaminated"):
        sub = [s for s in ok if s["history"] == hist]
        states = {(s["run"], s["k"]) for s in sub}
        lines.append(f"\n## history: {hist} ({len(states)} states)\n")
        lines.append("| state | variant | n | " + " | ".join(D.CLASSES) + " |")
        lines.append("|---|---|---|" + "---|" * len(D.CLASSES))
        for label in ("action_running", "after_report", "moving_other", "idle"):
            ls = [s for s in sub if s["label"] == label]
            if not ls:
                continue
            keys = {(s["run"], s["k"]) for s in ls}
            rc = collections.Counter(recorded[k]["recorded_class"] for k in keys)
            lines.append(f"| {label} ({len(keys)}) | recorded (live run) | {len(keys)} | "
                         + " | ".join(str(rc.get(c, "")) for c in D.CLASSES) + " |")
            for v in sorted({s["variant"] for s in ls}):
                vs = [s for s in ls if s["variant"] == v]
                c = collections.Counter(s["cls"] for s in vs)
                lines.append(f"| {label} | {v} | {len(vs)} | " + " | ".join(str(c.get(x, "")) for x in D.CLASSES)
                             + " |")
    return "\n".join(lines)


def per_state(samples: list) -> str:
    """One row per state: where it is from, its state and history, the live run's class, and each variant's samples."""
    ok = [s for s in samples if not s.get("error")]
    variants = sorted({s["variant"] for s in ok})
    short = {"deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek", "gpt-6-astra": "astra"}
    lines = ["| run | k | state | history | source | live run | " + " | ".join(variants) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(variants)]
    for key in sorted({(s["history"], s["run"], s["k"]) for s in ok}):
        ss = [s for s in ok if (s["history"], s["run"], s["k"]) == key]
        cells = [",".join(x["cls"] for x in sorted((s for s in ss if s["variant"] == v), key=lambda x: x["i"]))
                 for v in variants]
        lines.append(f"| {key[1]} | {key[2]} | {ss[0]['label']} | {key[0]} | "
                     f"{short.get(ss[0]['source_model'], ss[0]['source_model'])} | {ss[0]['recorded_class']} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def reproduction(samples: list) -> dict:
    """The run's own variant (its model, its prompt): samples whose class is the live run's."""
    own = [s for s in samples if not s.get("error") and s.get("recorded_request")]
    agree = sum(s["cls"] == s["recorded_class"] for s in own)
    per_state = collections.defaultdict(list)
    for s in own:
        per_state[(s["run"], s["k"])].append(s["cls"] == s["recorded_class"])
    tokens = [s for s in own if (s.get("usage") or {}).get("prompt_tokens") is not None
              and s.get("recorded_prompt_tokens") is not None]
    return {"samples": len(own), "agree": agree,
            "states": len(per_state), "states_all_agree": sum(all(v) for v in per_state.values()),
            "states_none_agree": sum(not any(v) for v in per_state.values()),
            "prompt_tokens_as_recorded": f"{sum(s['usage']['prompt_tokens'] == s['recorded_prompt_tokens'] for s in tokens)}"
                                         f"/{len(tokens)}"}


def timing(samples: list) -> list:
    """For action_running states: the reply's latency against the time left in the running action (could a queue
    made in this reply have been in before it ended; tool time not counted)."""
    rows = []
    for v in sorted({s["variant"] for s in samples}):
        vs = [s for s in samples if s["variant"] == v and s["label"] == "action_running" and not s.get("error")
              and s.get("slack_s") is not None]
        if vs:
            rows.append({"variant": v, "n": len(vs), "in_time": sum(s["total_s"] <= s["slack_s"] for s in vs),
                         "median_latency_s": sorted(s["total_s"] for s in vs)[len(vs) // 2],
                         "median_slack_s": sorted(s["slack_s"] for s in vs)[len(vs) // 2]})
    return rows


def cmd_table(path: str) -> int:
    samples = R._jsonl(path)
    print(table(samples))
    print("\n## per state\n")
    print(per_state(samples))
    errs = collections.Counter((s["variant"], (s.get("error") or "")[:40]) for s in samples if s.get("error"))
    if errs:
        print("\nerrors:", dict(errs))
    attempts = collections.Counter()
    for s in samples:
        attempts[s["profile"]] += s.get("attempts", 0)
    print("\nrequests per profile (attempts):", dict(attempts))
    print("the run's own variant against the live run:", reproduction(samples))
    for row in timing(samples):
        print("timing (action_running):", row)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verify")
    p.add_argument("runs", nargs="+")
    p.add_argument("--rebuilt", action="store_true", help="rebuild saved bodies too, and compare them byte for byte")
    p = sub.add_parser("context")
    p.add_argument("runs", nargs="+")
    p.add_argument("--setting", action="append", choices=R.SETTINGS, help="default: both")
    p.add_argument("--out")
    p = sub.add_parser("points")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    p = sub.add_parser("select")
    p.add_argument("runs", nargs="+")
    p.add_argument("--prefer", nargs="*", default=[], help="runs whose clean states come first")
    p.add_argument("--max", type=int, default=38)
    p.add_argument("--out", required=True)
    p = sub.add_parser("replay")
    p.add_argument("states")
    p.add_argument("--variant", action="append", required=True, help="PROFILE[:toggle=value,...]")
    p.add_argument("-n", type=int, action="append", default=[], help="samples per state, one per --variant")
    p.add_argument("--out", required=True)
    p.add_argument("--budget", action="append", default=[], metavar="PROFILE=N")
    p.add_argument("--parallel", type=int, default=2, help="requests in flight per endpoint")
    p.add_argument("--endpoint", action="append", default=[], metavar="PROFILE=URL", help="override (tests)")
    p.add_argument("--key-env", help="take every key from this environment variable instead (tests)")
    p = sub.add_parser("table")
    p.add_argument("samples")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        return cmd_verify(a.runs, a.rebuilt)
    if a.cmd == "context":
        return cmd_context(a.runs, a.setting or list(R.SETTINGS), a.out)
    if a.cmd == "points":
        return cmd_points(a.runs, a.out)
    if a.cmd == "select":
        return cmd_select(a.runs, a.prefer, a.max, a.out)
    if a.cmd == "replay":
        if not a.n:
            a.n = [1]
        return cmd_replay(a)
    return cmd_table(a.samples)


if __name__ == "__main__":
    sys.exit(main())
