"""tasks/shell_game.py: the dealer's shuffle ends where its summary says, and --interactive changes only AGENTS.md's
Ending bullet."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import agent_run_real as arr                             # noqa: E402
from tasks import shell_game as SG                       # noqa: E402


@pytest.mark.parametrize("seed", range(4))
def test_the_shuffle_ends_with_the_ball_under_the_target_cup_away_from_its_start(seed):
    frames, summary = SG.shuffle_keyframes(seed=seed, n_swaps=5)
    assert summary["final_slot"] != summary["initial_slot"] and len(summary["swaps"]) == 5
    last = frames[-1][1]
    cup = np.array(last[summary["target_cup"]][:2])
    np.testing.assert_allclose(cup, summary["final_ball_xy"], atol=1e-9)
    np.testing.assert_allclose(last["ball"][:2], cup, atol=1e-9)
    assert np.all(np.diff([t for t, _ in frames]) > 0)


def test_interactive_replaces_only_the_ending_line():
    instruction = arr.sim_task("shell_game").instruction_for(0)
    kw = dict(sim="realtime", push=True, staggered=True, pi=True)
    plain = arr.agents_md(instruction, 0.15, "x", (3, 4), 0.0, **kw)
    seen = arr.agents_md(instruction, 0.15, "x", (3, 4), 0.0, interactive=True, **kw)
    old = "Nobody answers questions during the episode, and no success signal comes back."
    assert old in plain and old not in seen
    i = plain.index(old)
    assert seen[:i] == plain[:i] and "interactive session with a human operator" in seen[i:]
    assert seen[seen.index("# Before you act"):] == plain[plain.index("# Before you act"):]


def test_the_check_counts_only_a_shuffled_game():
    """Before the dealer's last frame marks the game shuffled, the ball lies in view and no reveal counts."""
    import inspect
    from tasks import shell_game as SG
    src = inspect.getsource(SG.check)
    assert 'info.get("shuffled")' in src and "shuffled and win_revealed" in src
