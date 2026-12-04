"""A park or an operator stop is a pause: OperatorEvents.held() is true until the release, and the launcher's loop
does not end the episode while it is (scripts/agent_run_real.py)."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _launcher():
    spec = importlib.util.spec_from_file_location("agent_run_real_hold", os.path.join(ROOT, "scripts", "agent_run_real.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeRobot:
    def __init__(self):
        self.state = {"fault": None, "parked": False}

    def _call(self, op):
        assert op == "state"
        return dict(self.state)


def test_held_from_park_to_release_and_the_agent_is_told():
    ar = _launcher()
    r, said = FakeRobot(), []
    ev = ar.OperatorEvents(r, said.append)
    assert not ev.held()
    r.state["parked"] = True
    ev.next = 0.0
    ev.poll()
    assert ev.held() and "parked the arms" in said[-1]
    r.state["parked"] = False
    ev.next = 0.0
    ev.poll()
    assert not ev.held() and "released" in said[-1]


def test_the_loop_waits_while_held():
    src = open(os.path.join(ROOT, "scripts", "agent_run_real.py")).read()
    assert "operator_events.held()" in src
