"""AGENTS.md as scripts/agent_run_real.py writes it, against fixtures in tests/data/agents_md/.

The fixtures are AGENTS.md for a few launcher configurations, written at dc5e78b (before `--vision`). Without
`--vision` the launcher must write them byte for byte: a change to what the agent is told is a commit of its own
(docs/SPEC.md section 4, model-visible identity). After such a deliberate change, rewrite the fixtures in that commit:

    python tests/test_agents_md.py --write
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import agent_run_real as arr                             # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "data", "agents_md")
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


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit(__doc__)
    os.makedirs(FIXTURES, exist_ok=True)
    for n in sorted(CONFIGS):
        with open(os.path.join(FIXTURES, f"{n}.md"), "w", encoding="utf-8") as f:
            f.write(render(n))
        print("wrote", n)
