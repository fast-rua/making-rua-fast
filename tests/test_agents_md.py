"""AGENTS.md as scripts/agent_run_real.py writes it, against fixtures in tests/data/agents_md/.

The fixtures are AGENTS.md for a few launcher configurations, written at dc5e78b (before `--vision`). Without
`--vision` the launcher must write them byte for byte: a change to what the agent is told is a commit of its own
(docs/SPEC.md section 4, model-visible identity). After such a deliberate change, rewrite the fixtures in that commit:

    python tests/test_agents_md.py --write

tests/data/agents_md.json holds the length and SHA-256 of what `scripts/agent_run_real.py ... --print agents-md`
prints for a few command lines (the launcher's defaults included); a deliberate change updates them in its commit.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import agent_run_real as arr                             # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "data", "agents_md")
PRINTED = json.load(open(os.path.join(ROOT, "tests", "data", "agents_md.json")))["cases"]
STARTED = "2026-12-03 00:00:00 UTC"
# name -> (task, agents_md keyword arguments): the smoke and comparison runs' configurations, and the real cell's
CONFIGS = {
    "sim-realtime-pi-pipelined": ("stack_bowls", dict(sim="realtime", push=True, staggered=True, pi=True)),
    "sim-realtime-pi": ("stack_bowls", dict(sim="realtime", push=True, staggered=False, pi=True)),
    "sim-lockstep-codex-exec": ("pick_cube", dict(sim="lockstep", push=False, program_messages=False)),
    "real-codex": ("fold_flat_towel", dict(push=True)),
}


def render(name: str, **extra) -> str:
    task, kw = CONFIGS[name]
    if kw.get("sim"):
        instruction = arr.sim_task(task).instruction_for(0)
    else:
        instruction = arr.real_yam.TASKS[task].instruction(dict(arr.real_yam.TOWEL))
    return arr.agents_md(instruction, 0.5, STARTED, (3, 4), 0.0, **kw, **extra)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_agents_md_without_vision_is_as_it_was(name):
    want = open(os.path.join(FIXTURES, f"{name}.md"), encoding="utf-8").read()
    assert render(name) == want


@pytest.mark.parametrize("case", sorted(PRINTED))
def test_printed_agents_md_is_byte_identical(case):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "agent_run_real.py"), *PRINTED[case]["argv"]],
                         capture_output=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    assert out.returncode == 0, out.stderr.decode()[-2000:]
    assert (len(out.stdout), hashlib.sha256(out.stdout).hexdigest()) == \
        (PRINTED[case]["bytes"], PRINTED[case]["sha256"])


@pytest.mark.parametrize("name", ["sim-realtime-pi-pipelined", "real-codex"])
def test_agents_md_with_vision_adds_its_slots_and_manual_only(name):
    """--vision: the template's vision lines (the Python can import vision, the vision bullet, the vision socket,
    vision/ in the code to read) and docs/VISION.md after the robot manual; the rest as without it."""
    plain, seen = render(name), render(name, vision=True)
    manual = open(os.path.join(ROOT, "docs", "VISION.md"), encoding="utf-8").read().strip()
    assert seen.endswith(manual + "\n") and manual not in plain
    head = seen[:seen.index("# Vision manual")].rstrip("\n")
    assert "`import robot` and `import vision`" in head and "$VISION_ADDR" in head
    assert "and the vision socket." in head and "`robotd/core/` and\n  `vision/`" in head
    assert "VISION.md" not in plain and "import vision" not in plain
    assert head[head.index("# Robot manual"):] == plain[plain.index("# Robot manual"):].rstrip("\n")
    assert "Codex" not in seen or "pi" not in name


def test_discipline_is_the_file_before_the_text_and_nothing_else():
    """--pi-discipline: docs/agent/DISCIPLINE.md, byte for byte, before AGENTS.md as it is without it; it names no
    task, object or robot API (a general way of working)."""
    plain, seen = render("sim-realtime-pi-pipelined"), render("sim-realtime-pi-pipelined", discipline=True)
    text = open(os.path.join(ROOT, "docs", "agent", "DISCIPLINE.md"), encoding="utf-8").read()
    assert seen == text + plain
    for word in ("bowl", "kernel", "gripper", "r.move", "vision", "queue", "stack"):
        assert word not in text.lower(), word


def test_pipelined_manual_example_queues_and_the_others_start():
    """The manual's action example: kernel.queue under --pipelined (what the sections above it say), kernel.start
    otherwise, as upstream wrote it."""
    assert arr.MANUAL_QUEUE_EXAMPLE in render("sim-realtime-pi-pipelined")
    assert arr.MANUAL_START_EXAMPLE not in render("sim-realtime-pi-pipelined")
    assert arr.MANUAL_START_EXAMPLE in render("sim-realtime-pi")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit(__doc__)
    os.makedirs(FIXTURES, exist_ok=True)
    for n in sorted(CONFIGS):
        with open(os.path.join(FIXTURES, f"{n}.md"), "w", encoding="utf-8") as f:
            f.write(render(n))
        print("wrote", n)
