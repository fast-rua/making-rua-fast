"""scripts/agent/pi_driver.py against a fake Pi (tests/fake_pi.py: Pi 1.3.0's RPC mode and pi_reports.js, as JSON
lines over pipes; no model, no node, no robot). Each test puts messages at one moment of a run and checks that every
message reaches the session exactly once, is in every request after it got there, and was delivered the right way
(in_turn: at a boundary of the running turn; new_turn: starting one)."""
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "agent"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_pi import FakePi                                  # noqa: E402
from pi_driver import PiDriver                              # noqa: E402


class Harness:
    """The fake Pi, the driver on it, and the launcher's tick (poll_inbox every 50 ms)."""

    def __init__(self, tmp_path, **kw):
        self.pi = FakePi(**kw)
        self.drv = PiDriver(self.pi, str(tmp_path / "driver.jsonl"), str(tmp_path / "rpc.jsonl"), None,
                            "Do the task.", "/workspace", linger_s=0.2)
        self.stop = threading.Event()
        self.ticker = threading.Thread(target=self._tick, daemon=True)
        self.ticker.start()
        self.drv.start()

    def _tick(self):
        while not self.stop.is_set():
            self.drv.poll_inbox()
            time.sleep(0.05)

    def deliver(self, text):
        return self.drv.deliver(text, source="action")

    def wait_idle(self, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.pi.join_workers(0.05)
            if self.drv.state == "idle" and not self.drv.pending and not self.drv.handed and not self.pi.busy \
                    and not self.drv.nudge_out and not self.drv.unread and not self.drv.turn_expected \
                    and all(not w.is_alive() for w in self.pi.workers):
                return
            time.sleep(0.02)
        raise AssertionError(f"not idle: state {self.drv.state}, pending {len(self.drv.pending)}, "
                             f"handed {list(self.drv.handed)}, busy {self.pi.busy}")

    def close(self):
        self.stop.set()
        self.ticker.join(2)
        self.drv.close()

    def check(self, recs):
        """Every message once in the session, in every request from the first that carries it, none undelivered."""
        ids = [r["report"] for r in recs]
        got = self.pi.delivered_ids()
        assert sorted(got) == sorted(ids), (got, ids)
        assert len(got) == len(set(got)), f"given twice: {got}"
        for rid in ids:
            carried = [i for i, req in enumerate(self.pi.requests) if any(m.get("id") == rid for m in req)]
            assert carried, f"report {rid} is in no request"
            assert carried == list(range(carried[0], len(self.pi.requests))), \
                f"report {rid} missing from a later request: {carried} of {len(self.pi.requests)}"
        for r in recs:
            assert r["delivered"] is not None and r["delivered"] >= r["received"]
        assert self.drv.undelivered() == []
        assert self.drv.stats["duplicates"] == 0
        assert not any(c.get("type") in ("steer", "follow_up") for c in self.pi.commands)


@pytest.fixture
def h(tmp_path):
    x = Harness(tmp_path)
    yield x
    x.close()


def test_message_while_running_goes_in_the_running_turn(h):
    recs = []
    h.pi.run([(True, lambda: recs.append(h.deliver("[action a] done"))), (False, None)])
    h.wait_idle()
    assert [r["how"] for r in recs] == ["in_turn"] and recs[0]["phase"] == "turn_end"
    # it entered the session right after the tool's result, before the next model call
    roles = [m["role"] for m in h.pi.session]
    assert roles[:5] == ["user", "assistant", "toolResult", "custom", "assistant"]
    h.check(recs)


def test_message_while_idle_starts_a_new_turn(h):
    h.pi.run([(False, None)])
    h.wait_idle()
    n_runs = h.drv.runs
    recs = [h.deliver("[action b] done")]
    h.wait_idle()
    assert recs[0]["how"] == "new_turn" and recs[0]["phase"] == "idle"
    assert h.drv.runs == n_runs + 1
    h.check(recs)


def test_several_messages_in_one_turn_go_in_one_hand_over(h):
    recs = []
    h.pi.run([(True, lambda: recs.extend(h.deliver(f"[action {k}] done") for k in "abc"))])
    h.wait_idle()
    assert {r["how"] for r in recs} == {"in_turn"}
    assert len({r["pull"] for r in recs}) == 1, "one hand-over"
    assert [m.get("id") for m in h.pi.session if m["role"] == "custom"] == [r["report"] for r in recs]
    h.check(recs)


def test_several_messages_while_idle_start_one_turn(h):
    h.pi.run([(False, None)])
    h.wait_idle()
    runs = h.drv.runs
    with h.drv.lock:                       # all three before the driver can act on the first
        recs = [h.deliver(f"[action {k}] done") for k in "abc"]
    h.wait_idle()
    assert {r["how"] for r in recs} == {"new_turn"}
    assert h.drv.runs == runs + 1
    h.check(recs)


def test_message_during_the_last_model_call_is_taken_at_its_turn_end(h):
    recs = []
    h.pi.run([(False, lambda: recs.append(h.deliver("[action c] done")))])     # the reply ends the turn
    h.wait_idle()
    assert recs[0]["how"] == "in_turn" and recs[0]["phase"] == "turn_end"
    h.check(recs)


def test_message_between_the_last_request_and_agent_end_is_not_lost(h):
    """After the run's last turn_end, before agent_end: Pi's agent_before_settle takes it (one more call)."""
    recs = []
    h.pi.call(tool=False)
    h.pi.finish(between=lambda: recs.append(h.deliver("[action d] done")))
    h.wait_idle()
    assert recs[0]["how"] == "in_turn" and recs[0]["phase"] == "before_settle"
    h.check(recs)


def test_message_while_pi_settles_goes_out_as_a_new_turn_once_idle(h):
    """After agent_before_settle, before agent_settled: the command is a no-op while Pi settles, then starts a
    turn."""
    recs = []
    h.pi.call(tool=False)
    h.pi.finish(settling=lambda: (recs.append(h.deliver("[action e] done")), time.sleep(0.2)))
    h.wait_idle()
    assert recs[0]["how"] == "new_turn"
    assert any(w == "command while busy" for _, w in h.pi.log), "the command came while Pi was busy"
    h.check(recs)


def test_abort_with_pending_messages_loses_none(h):
    recs = []

    def during():
        recs.extend(h.deliver(f"[action {k}] done") for k in "xy")
        h.drv.abort()
    goes_on = h.pi.call(tool=True, during=during)
    assert goes_on is False                # the aborted call took nothing at its turn_end
    h.pi.finish()
    h.wait_idle()
    assert {r["how"] for r in recs} == {"new_turn"}
    assert any(c.get("type") == "clear_queue" for c in h.pi.commands)
    h.check(recs)


def test_abort_while_the_model_generates_keeps_pending_messages(h):
    recs = []

    def during():
        recs.append(h.deliver("[action g] done"))
        h.drv.abort()
    assert h.pi.call(tool=False, during=during) is False
    h.pi.finish()
    h.wait_idle()
    assert recs[0]["how"] == "new_turn"
    h.check(recs)


def test_an_abort_that_cuts_off_the_reading_request_resumes(h):
    """Handed over at turn_end, then the abort cuts off the request that would read it: a turn is started."""
    recs = []
    h.pi.abort_after_hand_over = True
    assert h.pi.call(tool=True, during=lambda: recs.append(h.deliver("[action h] done"))) is False
    h.pi.finish()
    h.wait_idle()
    assert h.pi.resumes == 1
    assert recs[0]["how"] == "in_turn"
    h.check(recs)


def test_a_hand_over_pi_drops_comes_back_at_the_next_pull(h):
    """A boundary handler that throws loses its entries: the messages go out at the next pull, once."""
    recs = []
    h.pi.lose_next_pull = True
    h.pi.run([(True, lambda: recs.append(h.deliver("[action f] done"))), (True, None)])
    h.wait_idle()
    assert h.drv.stats["returned"] >= 1
    assert recs[0]["how"] == "in_turn"
    h.check(recs)


def test_messages_at_every_moment_of_several_runs(h):
    recs = []
    h.pi.run([(True, lambda: recs.append(h.deliver("r1"))), (True, lambda: recs.append(h.deliver("r2")))])
    h.wait_idle()
    recs.append(h.deliver("idle 1"))
    h.wait_idle()
    h.drv.request({"type": "prompt", "message": "operator: go on"})
    h.pi.call(tool=True, during=lambda: recs.append(h.deliver("r3")))
    h.pi.finish(between=lambda: recs.append(h.deliver("r4")),
                settling=lambda: (recs.append(h.deliver("r5")), time.sleep(0.15)))
    h.wait_idle()
    assert [r["how"] for r in recs] == ["in_turn", "in_turn", "new_turn", "in_turn", "in_turn", "new_turn"]
    h.check(recs)


def test_finished_waits_for_the_turn_an_idle_hand_over_starts(h):
    """The window after an idle hand-over: the message is in the session and the command answered, but the turn's
    agent_start has not come yet. The episode must not end there, however long it takes."""
    h.pi.run([(False, None)])
    h.wait_idle()
    time.sleep(0.3)
    assert h.drv.finished()                       # linger_s 0.2 has passed: idle, nothing pending
    gate = threading.Event()
    h.pi.hold_agent_start = gate
    rec = h.deliver("[action w] done")
    t0 = time.time()
    while not (rec["delivered"] and h.drv.nudge_out is None and h.pi.busy):
        assert time.time() - t0 < 5
        time.sleep(0.01)
    assert h.drv.state == "idle" and not h.drv.pending and not h.drv.handed    # the window
    time.sleep(0.5)                               # longer than linger_s
    assert not h.drv.finished()
    h.pi.hold_agent_start = None
    gate.set()
    h.wait_idle()
    assert rec["how"] == "new_turn"
    h.check([rec])


def test_finished_waits_for_pending_messages(h):
    h.pi.run([(False, None)])
    h.wait_idle()
    time.sleep(0.3)
    assert h.drv.finished()
    with h.drv.lock:
        h.drv.pending.append({"id": 999, "source": "action", "text": "x", "images": [],
                              "rec": {"report": 999, "received": time.time()}})
        assert not h.drv.finished()
        h.drv.pending.clear()


def test_an_operator_stop_holds_the_agent_until_the_operators_message(h):
    """abort(hold=True) (the operator's stop): the report that comes after it starts no turn, the episode is not
    finished while held, and the operator's message goes out with it, in one new turn."""
    recs = []

    def during():
        h.drv.abort(hold=True)
    assert h.pi.call(tool=True, during=during) is False
    h.pi.finish()
    recs.append(h.deliver("[action g] stopped"))
    time.sleep(0.5)
    assert recs[0]["delivered"] is None and h.drv.state == "idle" and h.drv.held
    assert not h.drv.finished()
    recs.append(h.drv.deliver("try the other bowl", source="operator"))
    assert not h.drv.held
    h.wait_idle()
    assert [r["how"] for r in recs] == ["new_turn", "new_turn"]
    h.check(recs)


def _thread_errors(monkeypatch):
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(repr(args.exc_value)))
    return errors


def test_close_logs_what_pi_says_while_it_exits(tmp_path, monkeypatch):
    """close() closes Pi's stdin and waits for its stdout to end before it closes the logs: Pi's last lines are
    logged, and the reader never writes to a closed log (it did at the end of every episode: ValueError, I/O
    operation on closed file, printed by the launcher)."""
    errors = _thread_errors(monkeypatch)
    x = Harness(tmp_path)
    x.pi.exit_lines, x.pi.exit_s = 20, 0.3
    x.close()
    x.pi.wait(5)
    time.sleep(0.2)                                 # the reader's last lines, had close() not waited for them
    lines = (tmp_path / "rpc.jsonl").read_text().splitlines()
    assert sum('"exit_note"' in ln for ln in lines) == 20
    assert errors == []


def test_close_does_not_wait_long_for_a_pi_that_is_slow_to_exit(tmp_path, monkeypatch):
    """A Pi still talking after close()'s wait: the logs are closed and what it says later goes unlogged, without
    an error in the reader."""
    errors = _thread_errors(monkeypatch)
    x = Harness(tmp_path)
    x.pi.exit_lines, x.pi.exit_s = 10, 1.0
    x.stop.set()
    x.ticker.join(2)
    t0 = time.time()
    x.drv.close(wait_s=0.2)
    assert time.time() - t0 < 1.0 and x.drv.raw.closed and x.drv.events.closed
    x.drv.reader.join(5)
    assert not x.drv.reader.is_alive()
    assert errors == []
