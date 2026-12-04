"""ActionEvents copies only images inside the sandbox's workspace or /tmp: an event file is written by code in the
sandbox, so the paths in it must not make the host read anything else (a `..`, an absolute host path, a symlink)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import agent_run as ar                                   # noqa: E402
import agent_run_real as arr                             # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def setup(tmp_path):
    ws, tmp, secret = tmp_path / "ws", tmp_path / "tmp", tmp_path / "secret"
    for d in (ws / ".robot" / "events", tmp, secret):
        d.mkdir(parents=True)
    (secret / "key.png").write_bytes(PNG)                # an image, even, but the host's
    (secret / "auth.json").write_text('{"key": "s3cret"}')
    sent = []
    ev = arr.ActionEvents(str(ws), lambda text, images: sent.append((text, images)) or "in_turn", tmp=str(tmp))
    return ws, tmp, secret, ev, sent


def event(ws, name, images):
    with open(ws / ".robot" / "events" / f"1-0001-{name}.json", "w") as f:
        json.dump({"name": name, "status": "push", "text": f"[push] {name}", "images": images}, f)


def test_images_in_the_workspace_and_tmp_are_sent(tmp_path):
    ws, tmp, _, ev, sent = setup(tmp_path)
    (ws / "a.png").write_bytes(PNG)
    (tmp / "b.png").write_bytes(PNG)
    event(ws, "push-1", [f"{ar.WS}/a.png", "/tmp/b.png"])
    ev.poll()
    (text, images), = sent
    assert len(images) == 2 and all(p.startswith(ar.WS + "/.robot/events/sent/") for p in images)
    assert "image not sent" not in text


def test_host_paths_dotdot_and_symlinks_are_refused(tmp_path):
    ws, tmp, secret, ev, sent = setup(tmp_path)
    os.symlink(secret / "key.png", ws / "link.png")
    os.symlink(secret, ws / "dir")
    (ws / "notimage.png").write_text("plain text")
    event(ws, "push-1", [str(secret / "key.png"), f"{ar.WS}/../secret/key.png", f"{ar.WS}/link.png",
                         f"{ar.WS}/dir/key.png", f"{ar.WS}/dir/auth.json", f"{ar.WS}/notimage.png",
                         "/etc/passwd", f"{ar.WS}/missing.png"])
    ev.poll()
    (text, images), = sent
    assert images == []
    assert text.count("image not sent") == 8
    sent_dir = ws / ".robot" / "events" / "sent"
    assert not any(b"s3cret" in p.read_bytes() or p.read_bytes() == PNG for p in sent_dir.iterdir())
