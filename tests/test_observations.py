"""The dashboard's Model saw tab (robotd/dashboard/observations.py): the images the model received in the episode on
the dashboard's driver, newest first, each with its call, read from the run's files (no robot, no simulator)."""
import json
import os
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from robot.images import write_png
from robotd.dashboard.observations import Observations

T0 = 1796393351.5
ADDR = "tcp:127.0.0.1:7410"
RECORDED = os.path.join(os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "agent-runs",
                        "vxt-stack_bowls-s0-01")


def _png(path, value=90):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_png(str(path), np.full((48, 64, 3), value, np.uint8))


def _run(runs, tag, addr, state="running", started="2026-12-04T16:20:26Z"):
    run = runs / tag
    (run / "pi").mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"tag": tag, "state": state, "started_utc": started,
                                               "robotd": {"addr": addr}}))
    return run


def make_runs(tmp_path):
    """Two running episodes: ours on ADDR (a bash call whose result carried an image, an action's report with one)
    and a newer simulated one on another driver."""
    runs = tmp_path / "agent-runs"
    run = _run(runs, "real-a", ADDR)
    _run(runs, "sim-b", "tcp:127.0.0.1:50123", started="2026-12-04T16:25:16Z")
    ws = run / "workspace"
    _png(ws / ".robot" / "views" / "after-grasp.png")
    _png(ws / ".robot" / "events" / "sent" / "1-0001-action-grasp-0.png", value=150)
    rpc = [
        (1.0, {"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse", "content": [
            {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {
                "command": "cd /workspace && python - <<'EOF'\nimport robot\nviz.show('after-grasp', img)\nEOF"}}]}}),
        (1.1, {"type": "tool_execution_start", "toolCallId": "c1", "toolName": "bash"}),
        (2.0, {"type": "tool_execution_end", "toolCallId": "c1", "toolName": "bash", "isError": False,
               "result": {"content": [{"type": "text", "text": "[view] after-grasp: ..."}]}}),
        (9.0, {"type": "message_end", "message": {"role": "custom", "customType": "ora-async-pi.report", "content": [
            {"type": "text", "text": "[action grasp] done in 6.0 s\n[view] after-grasp: /workspace/x.png"}],
            "details": {"ora_async_pi": {"id": 1, "source": "action",
                                         "images": ["/workspace/.robot/events/sent/1-0001-action-grasp-0.png"]}}}}),
    ]
    (run / "pi" / "rpc.jsonl").write_text("".join(json.dumps({"wall": T0 + t, "in": m}) + "\n" for t, m in rpc))
    (run / "pi" / "driver.jsonl").write_text(json.dumps(
        {"wall": T0 + 2.0, "type": "views", "tool_call": "c1", "attached": 1,
         "images": [{"path": "/workspace/.robot/views/after-grasp.png", "bytes": 100}]}) + "\n")
    return runs, run


def test_the_episode_on_this_driver_newest_first_with_its_calls(tmp_path):
    runs, run = make_runs(tmp_path)
    obs = Observations(str(runs), ADDR)
    obs.refresh()
    s = obs.snapshot()
    assert (s["run"], s["state"], s["images"]) == ("real-a", "running", 2)    # not the newer run on another driver
    report, bash = s["entries"]                                                # newest first
    assert report["kind"] == "action message" and report["call"] == "[action grasp] done in 6.0 s"
    assert bash["kind"] == "bash" and bash["call"] == "import robot ⏎ viz.show('after-grasp', img)"   # no heredoc line
    assert bash["full"].startswith("cd /workspace && python - <<'EOF'\n")
    assert bash["images"] == [{"n": 1, "caption": "after-grasp", "label": "workspace/.robot/views/after-grasp.png"}]
    data, ctype = obs.image(1)
    assert ctype == "image/png" and data == open(run / "workspace/.robot/views/after-grasp.png", "rb").read()
    thumb, ctype = obs.image(2, thumb=True)
    assert ctype == "image/jpeg" and thumb[:2] == b"\xff\xd8"
    assert obs.image(3) == (None, None)                                        # only what the list names
    obs.refresh()
    assert obs.snapshot()["seq"] == s["seq"]                                   # nothing new: nothing changes


def test_the_tab_is_served_read_only(tmp_path):
    pytest.importorskip("PIL")
    from robotd.dashboard.server import Hub, serve as serve_http
    runs, run = make_runs(tmp_path)
    hub = Hub(ADDR, runs=str(runs))                                            # not started: no driver, no thread
    hub.obs.refresh()
    httpd = serve_http(hub, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        s = json.loads(urllib.request.urlopen(base + "/api/obs").read())
        assert s["run"] == "real-a" and [len(e["images"]) for e in s["entries"]] == [1, 1]
        assert urllib.request.urlopen(base + "/api/obs/img/1?thumb=1").read()[:2] == b"\xff\xd8"
        assert urllib.request.urlopen(base + "/api/obs/img/2").read()[:4] == b"\x89PNG"
        for bad in ("/api/obs/img/7", "/api/obs/img/..%2Fmeta.json", "/api/obs/img/x"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 404
        page = urllib.request.urlopen(base + "/").read()
        assert b'data-tab="obs"' in page and b"static/observations.js" in page
        assert b"api/obs" in urllib.request.urlopen(base + "/static/observations.js").read()
    finally:
        httpd.shutdown()
    none = Hub(ADDR)                                                           # without --runs: no tab content
    assert none.obs is None


@pytest.mark.skipif(not os.path.isfile(os.path.join(RECORDED, "meta.json")),
                    reason="the recorded run vxt-stack_bowls-s0-01 is not on this host")
def test_a_recorded_run_lists_every_image_the_model_received(tmp_path):
    """vxt-stack_bowls-s0-01 (read only, through a link): its ten bash calls with attached views, newest first, each
    image readable and named after its file."""
    runs = tmp_path / "agent-runs"
    runs.mkdir()
    os.symlink(RECORDED, runs / "vxt")
    addr = json.load(open(os.path.join(RECORDED, "meta.json")))["robotd"]["addr"]
    obs = Observations(str(runs), addr)
    obs.refresh()
    s = obs.snapshot()
    attached = [json.loads(ln) for ln in open(os.path.join(RECORDED, "pi", "driver.jsonl"))
                if '"type": "views"' in ln]
    assert s["run"] == "vxt" and s["state"] == "done"
    assert len(s["entries"]) == len(attached) == 10
    assert s["images"] == sum(len(r["images"]) for r in attached)
    walls = [e["wall"] for e in s["entries"]]
    assert walls == sorted(walls, reverse=True)
    assert all(e["kind"] == "bash" and e["call"] for e in s["entries"])
    for e in s["entries"]:
        for img in e["images"]:
            data, ctype = obs.image(img["n"])
            assert data and ctype in ("image/png", "image/jpeg"), img
    assert s["entries"][-1]["images"][0]["caption"] == "scene"
