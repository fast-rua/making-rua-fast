"""kernel.push: a message of the agent's own, sent at once through the events directory, rate-limited; printed
without one."""
import json
import os

import pytest

from robot import kernel


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(kernel, "_LAST_PUSH", [0.0])
    monkeypatch.setattr(kernel, "_PUSHES", [0])
    yield


def events(d):
    return sorted(n for n in os.listdir(d) if n.endswith(".json") and "-push-" in n)


def test_push_writes_one_event_with_text_and_images(tmp_path, monkeypatch):
    d = tmp_path / "events"
    monkeypatch.setenv(kernel.EVENTS_ENV, str(d))
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert kernel.push("near the rim\nsecond line", images=[str(img), str(tmp_path / "missing.png")]) is True
    (name,) = events(d)
    ev = json.load(open(d / name))
    assert ev["kind"] == "push" and ev["phase"] == "push" and ev["ok"] is True
    assert ev["images"] == [str(img)]
    assert ev["text"].splitlines()[:2] == ["[push 1] near the rim", "[push 1] second line"]
    assert "no such image" in ev["text"]
    journal = [json.loads(l) for l in open(d / "queue.jsonl")]
    assert journal[-1]["event"] == "push" and journal[-1]["number"] == 1


def test_push_is_rate_limited(tmp_path, monkeypatch):
    d = tmp_path / "events"
    monkeypatch.setenv(kernel.EVENTS_ENV, str(d))
    assert kernel.push("one") is True
    assert kernel.push("two, too soon") is False
    assert len(events(d)) == 1
    kernel._LAST_PUSH[0] -= kernel.PUSH_MIN_S
    assert kernel.push("three") is True
    assert len(events(d)) == 2


def test_push_caps_images_and_text(tmp_path, monkeypatch):
    d = tmp_path / "events"
    monkeypatch.setenv(kernel.EVENTS_ENV, str(d))
    imgs = []
    for k in range(6):
        p = tmp_path / f"{k}.png"
        p.write_bytes(b"x")
        imgs.append(str(p))
    kernel.push("x" * (kernel.PUSH_MAX_CHARS + 10), images=imgs)
    ev = json.load(open(d / events(d)[0]))
    assert len(ev["images"]) == kernel.PUSH_MAX_IMAGES
    assert "2 more images left out" in ev["text"] and "10 characters cut" in ev["text"]


def test_push_without_events_prints(monkeypatch, capsys):
    monkeypatch.delenv(kernel.EVENTS_ENV, raising=False)
    assert kernel.push("hello") is False
    assert capsys.readouterr().out == "[push 1] hello\n"


def test_push_takes_one_path_string_and_counts_the_camera_grid(tmp_path, monkeypatch):
    d = tmp_path / "events"
    monkeypatch.setenv(kernel.EVENTS_ENV, str(d))
    img = tmp_path / "one.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    kernel.push("one", images=str(img))
    ev = json.load(open(d / events(d)[0]))
    assert ev["images"] == [str(img)] and "no such image" not in ev["text"]
    grids = []
    monkeypatch.setattr(kernel, "_report_robot", lambda: object())
    import robot.viz as viz
    def grid(name, r, quiet=False):
        p = tmp_path / f"{name}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")
        grids.append(str(p))
        return str(p)
    monkeypatch.setattr(viz, "show_cameras", grid)
    kernel._LAST_PUSH[0] -= kernel.PUSH_MIN_S
    imgs = []
    for k in range(5):
        p = tmp_path / f"{k}.png"
        p.write_bytes(b"x")
        imgs.append(str(p))
    kernel.push("with grid", images=imgs, cameras=True)
    ev = json.load(open(d / events(d)[1]))
    assert len(ev["images"]) == kernel.PUSH_MAX_IMAGES and ev["images"][-1] == grids[0]
    assert "2 more images left out" in ev["text"]
