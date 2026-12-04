# The terminal UI

`scripts/tui` shows an episode in the terminal as ORA's TUI does (its look, copied: docs/ORA-SOURCES.md): the model's
text, its reasoning (collapsed), each bash call condensed (the command, the head and tail of its output, its exit),
the harness's reports (`[action NAME] done`, `[queue]`, `[state]`, program and operator messages) and the images
they carry, inline. A prompt sends the operator's messages to the agent; slash commands stop it, show a camera, park
or freeze the arms and, in play mode, start the next episode. The same UI replays a finished run, paced by its
recorded times.

```bash
source $ROBOT_HOME/env.sh
scripts/tui live                         # the newest running episode (or: scripts/tui live RUN)
scripts/tui replay bs1-stack_bowls-s0-01 --speed 8
scripts/tui play --sim stack_bowls --seed 0 --agent pi --pipelined --vision --attach-views --wall-h 0.25
```

RUN is a run directory or a tag under `$ROBOT_HOME/agent-runs`. It needs Node.js 22.19 or later and Pi's install
(`$ROBOT_HOME/pi/node_modules`, or `$PI_MODULES`), which brings pi-tui.

## Modes

- **live [RUN]** follows a running episode's files as they grow; on a finished run it shows everything at once.
- **replay RUN** shows a finished run at its recorded pace: `--speed X` (0: all at once), `--max-gap S` (quiet
  stretches longer than S recorded seconds are cut to S, default 5).
- **play --sim SCENE [--seed N] [launcher flags]** starts the episode with `scripts/agent_run_real.py` (every flag
  but `--seed` and `--tag` is passed on; the tag is `tui-SCENE-sN-STAMP`, or `--tag PREFIX` for `PREFIX-sN-STAMP`)
  and follows it. `/reset` ends it and starts the next seed. The launchers' output and `session.json` (the episodes)
  are in `$ROBOT_HOME/tui-sessions/STAMP/`.

## Commands and keys

| | Mode | |
|---|---|---|
| a line | live, play | a message to the agent: appended to `RUN/steer/inbox.jsonl`; it reads it at its next step, and it appears in the transcript once it is in the agent's session |
| `/stop` | live, play | the agent's turn is aborted and every motion stopped (robotd's `stop`: the arms hold, nothing is latched); no new turn starts until your next message, which goes in with whatever came meanwhile (the stopped action's report) |
| `/view CAMERA` | live, play | that camera's frame now (`top`, `front`, `left_wrist`, `right_wrist`) |
| `/park`, `/freeze`, `/release` | live, play | the dashboard's PARK, FREEZE and RELEASE (latched until released; the agent is told) |
| `/reset` | play | end this episode (its check, evidence and log written as at any end) and start the next seed |
| `/speed N`, `/pause`, `/seek S`, `/next` | replay | pace, pause or resume, go to S seconds into the episode (back: the transcript starts again), the next event |
| `/status`, `/help` | all | the episode's counts and state; the commands |
| `/quit`, Ctrl+C, Ctrl+D | all | leave the UI; a running episode goes on (`scripts/tui live` comes back to it) |
| Ctrl+O | all | expand or collapse reasoning, commands, outputs and reports |
| Space, Right | replay | pause or resume, next event (with the prompt empty) |

## Images

pi-tui draws images inline with the kitty graphics protocol (kitty, Ghostty, WezTerm, Warp) or iTerm2's (iTerm2). It
finds the terminal from its environment, which ssh does not pass on: over ssh set `PI_IMAGE_PROTOCOL=kitty` (or
`iterm2`) for the terminal you sit at. Under tmux or screen, and in other terminals, each image is a line naming its
file (relative to the run). An image the agent showed again under the same name is drawn as it was when the call
showed it (`workspace/.robot/views/history/`).

## How it works

The UI is two processes of its own: `tui/app.mjs` (Node, pi-tui) draws, and `python -m tui.backend` reads the run's
files and runs the commands; the episode does not depend on either. They read `pi/rpc.jsonl` (Pi's RPC stream: the
prompt, replies, reasoning, tool calls and results, the messages delivered into the session), `pi/driver.jsonl` (the
images attached to a bash call), robotd's request log (`r.finish()`, the robot commands) and `meta.json` (the task,
the state, the verdict); `tui/adapter.py` turns them into what is drawn. They write only:

- `RUN/steer/inbox.jsonl`, the operator's messages, which `scripts/agent/pi_driver.py` delivers;
- `RUN/steer/control.jsonl`, `{"op": "stop"}` and `{"op": "end"}`, which the launcher reads every tick
  (`agent_run_real.Controls`): `stop` aborts the agent's turn and holds it (`PiDriver.abort(hold=True)`) and sends
  robotd `stop`; `end` ends the episode with end_reason `operator_end`. meta.json's `operator_controls` lists them.
- the operator's requests to robotd (park, freeze, release) and a camera frame, as one more client, as the dashboard
  sends them.

In play mode each launcher runs in a session of its own, so closing the UI leaves the episode running; `/reset`
appends `end` to its control file, waits until the launcher has exited and starts the next.

`node tui/app.mjs --snapshot COLSxROWS[:EVERY] -- replay RUN --speed 0` prints the screens without a terminal
(colours stripped, images as their file lines): tests/test_tui.py checks the first screens of a small run against
`tests/data/tui/replay-screens.txt`.

## Not yet

- Codex episodes: the UI reads Pi's records; a Codex run shows its header and verdict only.
- Model text arrives whole at the end of each reply (pi_driver.py does not log Pi's streaming deltas).
- `/stop` holds a Pi agent only; with Codex it stops the motions.
