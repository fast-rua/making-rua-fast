"""scripts/profile_run.py: the comparison's fields (docs/SPEC.md section 2) on small hand-made runs.

tests/data/profile/pi-run is a Pi run whose numbers were counted by hand (the comments below give the arithmetic):
the kernel's journal (workspace/.robot/events/queue.jsonl), robotd's requests, the model proxy's log
(pi/requests.jsonl, as scripts/agent_run.py's ModelProxy writes it), Pi's session and per-call timing records, the
push's deliveries in meta.json (Pi driver records) and a verdict with check parts and a rubric level.
"""
import datetime
import json
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import profile_run as P                                  # noqa: E402

PI_RUN = os.path.join(ROOT, "tests", "data", "profile", "pi-run")
B = 1796360400.0                                         # the fixture's 2026-12-04T05:00:00Z


@pytest.fixture
def pi_run(tmp_path):
    run = tmp_path / "pi-run"
    shutil.copytree(PI_RUN, run)
    return str(run)


def test_actions_from_the_journal(pi_run):
    a = P.reported(pi_run)["actions"]
    # started: a1..a5 (a6 was dropped behind a5's error); boundaries between them: 4
    assert (a["started"], a["boundaries"]) == (5, 4)
    # a2, a3 queued behind a1, a5 behind a4: started from the queue; a4 was started with the arms holding
    assert a["queued_ahead"] == 3 and a["queued_ahead_share"] == 0.75
    assert (a["queued_total"], a["dropped"], a["not_ok"]) == (4, 1, 1)


def test_gaps_end_of_one_to_first_command_of_the_next(pi_run):
    a = P.reported(pi_run)["actions"]
    # a1 ends 6.0 -> a2's first command starts 8.0 - 1.89 = 6.11: 0.11
    # a2 ends 8.0 -> a3's: the dry run at 8.02 does not count; 10.0 - 1.69 = 8.31: 0.31
    # a3 ends 10.0 -> a4's: the refused one at 15.05 and the other connection's at 12.0 do not count; 15.5: 5.5
    # a4 -> a5: a5 sent no command
    assert [(g["from"], g["to"], g["gap_s"]) for g in a["gaps"]] == [(1, 2, 0.11), (2, 3, 0.31), (3, 4, 5.5)]
    g = a["gap_s"]
    assert (g["n"], g["median"], g["without_command"]) == (3, 0.31, 1)
    assert g["p90"] == pytest.approx(0.31 + (5.5 - 0.31) * 0.8, abs=1e-3)     # linear interpolation at 1.8 of 0..2
    assert g["queued_ahead"]["median"] == pytest.approx(0.21) and g["not_queued"]["median"] == 5.5


def test_the_task_ends_at_finish_and_the_moving_share_is_over_it(pi_run):
    r = P.reported(pi_run)
    # the agent started at 0, r.finish() at 20.0 (meta.json finished.wall); the episode ran 30.0 s, so 10 s lingered
    assert (r["task_wall_s"], r["end"], r["episode_wall_s"], r["linger_s"]) == (20.0, "finish", 30.0, 10.0)
    # spans 3.9 + 1.89 + 0 (dry run) + 1.69 + 1.0 (another connection) + 0 (refused) + 1.5 = 9.98 s of the task's 20
    assert r["arm_moving_s"] == 10.0 and r["arm_moving_share"] == pytest.approx(9.98 / 20, abs=1e-3)
    assert r["arm"] == "pipelined"


def test_without_a_finish_the_task_ends_at_the_last_activity(pi_run):
    meta = json.load(open(os.path.join(pi_run, "meta.json")))
    del meta["finished"]
    json.dump(meta, open(os.path.join(pi_run, "meta.json"), "w"))
    r = P.reported(pi_run)
    # the last model reply ends at 14.0 + 0.52 (the proxy); the last robot command at 17.0: the later
    assert (r["task_wall_s"], r["end"], r["linger_s"]) == (17.0, "last_activity", 13.0)
    assert r["arm_moving_share"] == pytest.approx(9.98 / 17, abs=1e-3)
    os.remove(os.path.join(pi_run, "robotd", "requests.jsonl"))       # no robot command: the model's last reply
    r = P.reported(pi_run)
    assert (r["task_wall_s"], r["end"]) == (14.5, "last_activity")


def test_a_finish_recorded_only_in_the_verdict(pi_run):
    meta = json.load(open(os.path.join(pi_run, "meta.json")))
    del meta["finished"]
    json.dump(meta, open(os.path.join(pi_run, "meta.json"), "w"))
    verdict = json.load(open(os.path.join(pi_run, "verdict.json")))
    json.dump(dict(verdict, finished={"wall": B + 12.25}), open(os.path.join(pi_run, "verdict.json"), "w"))
    assert (P.reported(pi_run)["task_wall_s"], P.reported(pi_run)["end"]) == (12.2, "finish")


def test_model_calls_and_first_tokens_from_the_model_proxy_first(pi_run):
    m = P.reported(pi_run)["model"]
    # pi/requests.jsonl: a GET /v1/models and an empty connection (not calls), four chat completions with status 200
    # and one with 502 (failed)
    assert (m["source"], m["calls"], m["failed"], m["session_calls"]) == ("proxy", 4, 1, 4)
    # ttft_s 0.31 0.42 0.95 0.22: median 0.365, p90 0.42 + 0.53 * 0.7; dur_s 0.82 1.21 2.03 0.52
    assert m["ttft_s"]["source"] == "proxy" and m["total_s"]["source"] == "proxy"
    assert m["ttft_s"]["median"] == pytest.approx(0.365) and m["ttft_s"]["p90"] == pytest.approx(0.791)
    assert m["total_s"]["median"] == pytest.approx(1.015) and m["total_s"]["p90"] == pytest.approx(1.784)
    assert m["tokens"] == {"input": 4900, "cached": 3400, "output": 490, "reasoning": 250}
    assert m["models"] == ["deepseek-ai/DeepSeek-V4.1-Flash-1017"]
    assert m["finish"] == {"tool_calls": 3, "stop": 1}


def test_without_the_proxy_calls_from_the_pi_session_and_first_tokens_from_timing_records(pi_run):
    os.remove(os.path.join(pi_run, "pi", "requests.jsonl"))
    m = P.reported(pi_run)["model"]
    assert (m["source"], m["calls"], m["sessions"]) == ("pi-session", 4, 1)
    # totals 0.8 1.2 2.0 0.5: median 1.0, p90 1.2 + 0.8 * 0.7
    assert m["total_s"]["median"] == 1.0 and m["total_s"]["p90"] == pytest.approx(1.76)
    # first tokens 0.3 0.4 1.0 0.2: median 0.35, p90 0.4 + 0.6 * 0.7
    assert m["ttft_s"]["source"] == "call-timing"
    assert m["ttft_s"]["median"] == pytest.approx(0.35) and m["ttft_s"]["p90"] == pytest.approx(0.82)
    assert m["tokens"] == {"input": 4900, "cached": 3400, "output": 490, "reasoning": 250}
    assert m["models"] == ["deepseek-v4"]


def test_first_tokens_from_wall_stamped_rpc_events(pi_run):
    os.remove(os.path.join(pi_run, "pi", "requests.jsonl"))
    os.remove(os.path.join(pi_run, "pi", "model-calls.jsonl"))
    ms = lambda t: int(round((B + t) * 1000))
    msg = lambda t: {"role": "assistant", "timestamp": ms(t), "content": []}
    lines = [{"type": "agent_start", "wall": B + 0.9},
             {"type": "message_start", "message": msg(1.0), "wall": B + 1.0},
             {"type": "message_update", "message": msg(1.0), "assistantMessageEvent": {"type": "start"}, "wall": B + 1.1},
             {"type": "message_update", "message": msg(1.0), "assistantMessageEvent": {"type": "thinking_start"},
              "wall": B + 1.25},
             {"type": "message_update", "message": msg(1.0), "assistantMessageEvent": {"type": "thinking_delta"},
              "wall": B + 1.3},
             {"wall": (B + 3.5) * 1000, "in": {"type": "message_update", "message": msg(3.0),
                                               "assistantMessageEvent": {"type": "text_delta"}}}]
    with open(os.path.join(pi_run, "pi", "events.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    m = P.reported(pi_run)["model"]
    # call 1: its first content event at 1.25 ("start" is not content); call 2 at 3.5 (a ms stamp, wrapped under
    # "in" as pi_driver.py logs Pi's events)
    assert m["ttft_s"]["source"] == "rpc-events" and m["ttft_s"]["n"] == 2
    assert m["ttft_s"]["median"] == pytest.approx((0.25 + 0.5) / 2)


def test_pushes_cut_and_verdict(pi_run):
    r = P.reported(pi_run)
    # delivered - written 0.3 and 0.1; the third report never reached the session
    assert (r["pushes"]["n"], r["pushes"]["undelivered"]) == (3, 1)
    assert r["pushes"]["delivered_minus_written_s"]["median"] == pytest.approx(0.2)
    assert r["pushes"]["how"] == {"in_turn": 1, "new_turn": 1, "None": 1}
    assert r["cut"] == {"cut": False, "by": None, "end_reason": "agent_done"}
    row = P.table_row(r)
    assert (row["success"], row["parts"], row["rubric"]) == (True, "2/3", 0.5)


@pytest.mark.parametrize("end_reason,by", [("wall_limit", "time"), ("model_call_budget", "budget"),
                                           ("agent_done", None), (None, None)])
def test_cut_by(end_reason, by):
    assert P.cut_by({"end_reason": end_reason}) == by


def test_table_medians_per_arm_leave_out_cut_runs(pi_run, tmp_path):
    rows = [P.table_row(P.reported(pi_run))]
    meta = json.load(open(os.path.join(pi_run, "meta.json")))
    for tag, reason, finish, wall in (("off-1", "agent_done", 40.0, 100.0), ("off-2", "agent_done", 60.0, 120.0),
                                      ("off-cut", "wall_limit", None, 900.0)):
        run = tmp_path / tag
        shutil.copytree(pi_run, run)
        fin = {"wall": B + finish, "ok": True} if finish else None
        json.dump(dict(meta, staggered=False, end_reason=reason, agent_wall_s=wall, finished=fin),
                  open(run / "meta.json", "w"))
        rows.append(P.table_row(P.reported(str(run))))
    text = P.table(rows)
    off = [line for line in text.splitlines() if "median" in line and "one at a time" in line]
    # the task's wall time, to r.finish(): (40 + 60) / 2, not the episodes' 100 and 120, nor the cut run's
    assert len(off) == 1 and "2 of 3 uncut" in off[0] and "| 50.00 |" in off[0]
    assert "| time |" in text and "| task s |" in text and "| last_activity | time |" in text


def test_main_writes_profile_json_and_the_table(pi_run, tmp_path, capsys):
    out = tmp_path / "rows.json"
    assert P.main(["--table", "--json", str(out), pi_run]) == 0
    p = json.load(open(os.path.join(pi_run, "profile.json")))
    assert "error" not in p and p["reported"]["model"]["calls"] == 4
    text = capsys.readouterr().out
    assert "4 model calls (proxy)" in text and "| pi-run | pipelined |" in text and "| proxy |" in text
    assert json.load(open(out))[0]["queued_ahead"] == 3


def test_requests_fall_back_to_the_simulated_robotds_log_from_the_offset(pi_run):
    meta = json.load(open(os.path.join(pi_run, "meta.json")))
    os.makedirs(os.path.join(pi_run, "robotd-sim"))
    src = open(os.path.join(pi_run, "robotd", "requests.jsonl"), "rb").read()
    junk = json.dumps({"n": 0, "wall": B - 100, "dur_s": 50.0, "client": 1, "req": {"op": "command", "spec": {}},
                       "rep": {"ok": True}}).encode() + b"\n"       # an earlier episode's: before the offset
    with open(os.path.join(pi_run, "robotd-sim", "requests.jsonl"), "wb") as f:
        f.write(junk + src)
    os.remove(os.path.join(pi_run, "robotd", "requests.jsonl"))
    meta["robotd"] = {"requests_offset": len(junk)}
    json.dump(meta, open(os.path.join(pi_run, "meta.json"), "w"))
    reqs = P.robot_requests(pi_run, meta)
    assert len(reqs) == 10 and reqs[0]["n"] == 1


def _codex_run(tmp_path):
    """A Codex run as upstream's profile reads it: a rollout with two responses, the first calling a tool."""
    run = tmp_path / "codex-run"
    sessions = run / "codex" / "home" / "sessions" / "2026" / "12" / "04"
    sessions.mkdir(parents=True)
    (run / "robotd").mkdir()
    iso = lambda t: datetime.datetime.fromtimestamp(B + t, datetime.timezone.utc).isoformat()
    lines = [
        {"timestamp": iso(0.0), "type": "event_msg", "payload": {"type": "task_started"}},
        {"timestamp": iso(1.0), "type": "response_item", "payload": {"type": "reasoning"}},
        {"timestamp": iso(2.0), "type": "response_item",
         "payload": {"type": "function_call", "name": "shell", "call_id": "c1", "arguments": "{\"cmd\": \"ls\"}"}},
        {"timestamp": iso(2.1), "type": "event_msg", "payload": {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 282, "reasoning_output_tokens": 100}}}},
        {"timestamp": iso(3.0), "type": "response_item",
         "payload": {"type": "function_call_output", "call_id": "c1", "output": "ok"}},
        {"timestamp": iso(5.0), "type": "response_item",
         "payload": {"type": "message", "role": "assistant", "content": []}},
        {"timestamp": iso(5.1), "type": "event_msg", "payload": {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": 1200, "cached_input_tokens": 1000, "output_tokens": 141, "reasoning_output_tokens": 0}}}}]
    (sessions / "rollout-2026-12-04T05-00-00-x.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (run / "robotd" / "requests.jsonl").write_text("")
    json.dump({"agent": "codex", "staggered": False, "agent_started_utc": "2026-12-04T05:00:00Z",
               "agent_wall_s": 6.0, "end_reason": "agent_done"}, open(run / "meta.json", "w"))
    return str(run)


def test_a_codex_run_keeps_upstreams_profile_and_gains_the_fields(tmp_path):
    p = P.profile(_codex_run(tmp_path))
    for k in ("wall_s", "responses", "model_s", "first_token_s_est", "decode_s_est", "tool_s", "robot_moving_s",
              "by_kind", "output_tokens", "threads"):
        assert k in p
    assert p["responses"] == 2 and p["model_s"] == pytest.approx(4.0)   # 0 -> 2.0, then 3.0 (tool output) -> 5.0
    m = p["reported"]["model"]
    assert (m["source"], m["calls"]) == ("codex-rollout", 2)
    # each 2.0 s; decode 282 / 282 = 1.0 s and 141 / 282 = 0.5 s: first token 1.0 and 1.5
    assert m["ttft_s"]["median"] == pytest.approx(1.25) and m["ttft_s"]["source"].startswith("estimate")
    # no r.finish() and no robot command: the task ends with the last response (5.0); the episode ran 6.0 s
    assert (p["reported"]["task_wall_s"], p["reported"]["end"], p["reported"]["linger_s"]) == (5.0, "last_activity", 1.0)
    assert "reported:" in P.summary(p)


def test_a_run_without_a_model_or_a_journal(tmp_path):
    run = tmp_path / "standin"
    run.mkdir()
    json.dump({"agent": "standin", "agent_wall_s": 10.0, "agent_started_utc": "2026-12-04T05:00:00Z",
               "end_reason": "agent_exit"}, open(run / "meta.json", "w"))
    p = P.profile(str(run))
    assert p["error"] == "no model responses found"
    assert p["reported"]["actions"]["started"] == 0 and p["reported"]["model"]["calls"] == 0
    assert p["reported"]["arm_moving_s"] == 0 and p["reported"]["verdict"] is None
    assert (p["reported"]["task_wall_s"], p["reported"]["end"]) == (10.0, "episode_end")


def test_context_prefix_and_rewrites(tmp_path):
    """The requests' context: the proxy's extends_previous after the first request, the cached share, and the
    rewrites the driver logged (vnext's context events; pi_context.js's prunes)."""
    run = tmp_path / "run"
    (run / "pi").mkdir(parents=True)
    calls = [(False, 1000, 0), (True, 1500, 1000), (False, 1200, 100), (True, 1400, 1200)]
    with open(run / "pi" / "requests.jsonl", "w") as f:
        f.write(json.dumps({"path": "/v1/models", "status": 200}) + "\n")
        for ext, prompt, cached in calls:
            f.write(json.dumps({"path": "/v1/chat/completions", "status": 200, "extends_previous": ext,
                                "usage": {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}}})
                    + "\n")
    with open(run / "pi" / "driver.jsonl", "w") as f:
        f.write(json.dumps({"type": "request", "seq": 3}) + "\n")
        f.write(json.dumps({"type": "context_event", "request": 3, "event": "age", "aged": [1, 2], "folded": []}) + "\n")
    meta = {"pi": {"context": {"setting": "vnext"}}}
    c = P.context_stats(str(run), meta)
    assert c == {"setting": "vnext", "requests": 4, "prefix_kept": 2, "prompt_tokens": 5100, "cached_tokens": 2300,
                 "cached_share": 0.451, "changes": [{"request": 3, "kind": "age", "aged": [1, 2], "folded": []}]}
    assert P.context_stats(str(run), {}) is None                     # not a Pi run
    assert P.context_stats(str(run), {"pi": {}})["setting"] == "baseline"
