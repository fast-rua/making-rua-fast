# ORA-Pico: a minimal asynchronous baseline for the YAM station (`ora-async-pi`)

**Status:** spec, 2026-12-03. Owner: freemty. Implementation repository: `ora-async-pi` (to be created in Phase 0).
Supersedes the withdrawn ORA-based draft (`docs/design/ora-pico-realtime.md` on `yuanbo/ora-pico-realtime`).

**Decision.** The asynchronous YAM runtime is not built by converting ORA's synchronous stack. It starts from
`making-rua-fast` as it is, in a repository of its own, with these changes:

- the Pi agent core in place of Codex;
- the first comparison on the real wall clock (robotd `--realtime`); a charged clock, which makes model speed a
  parameter, comes after it (Phase 2b);
- ORA's `stack_bowls` and its scoring.

ORA is a pinned library. Everything after the baseline is added one piece at a time and measured against it.

**The core, which no later step changes (owner, 2026-12-03):**

- a persistent kernel;
- continuous camera video the agent can look back into;
- an agent that freely chooses what it pulls (calls it makes when it wants) and what is pushed to it (action
  reports, hooks, watches, looks);
- one free session.

Nothing of ORA's synchronous design comes back:

- no Supervisor in the action path;
- no observation published per step;
- no typed tool layer or ToolSurface schemas;
- no `wait` tool or step lists;
- no mandatory call sequences.

What is taken from ORA is leaf code and facts only (6, "Rule").

---

## 0. Where it stands (2026-12-04)

**The default configuration, from what was measured.** Pi with DeepSeek-V4.1-Flash-1017 on B200, run with:
- `--pi-discipline` (default on): `docs/agent/DISCIPLINE.md`, 1 KB, a general way of working with no task knowledge;
- the full manual at the top of AGENTS.md;
- no sampling temperature in the request, so the server's default applies, as Codex's requests leave it (the B200
  profile's setting since 2026-12-04; `--temperature 0` gives the old shape);
- `--context vnext` (the default for `--agent pi` since 2026-12-04): ORA's Context vNext;
- `--attach-views`;
- `--vision`: ORA's SAM3 and Contact-GraspNet through their APIs;
- continuous camera video, served by camerad, which is the default in simulation;
- `--pipelined`.

`--planner` is available but off: no episode called the planner. The branch `planner-refcode` (`c9fed6b`,
`5475845`), which puts PLANNER.md and the examples' code in AGENTS.md (+38 KB), is not merged: its example 05 is a
bowl-stacking recipe (bowl measurement, wall grasp, place offsets), and in a `stack_bowls` prompt that is expert code
for the evaluated task. `main`'s example 05 is a bowl example too; it is made task-neutral before any `--planner`
measurement. `--pi-codex-rules` stays as an option, off: it did not beat the server temperature alone, and its runs
replay from their recorded files.

**Evidence** (`stack_bowls`, realtime simulation, single runs per seed, so these are spreads rather than means):

| configuration | seeds | successes (6/6) | notes |
|---|---|---|---|
| Pi, no discipline | 0-4 | 2/5 | the 2026-12-03 runs and the Antigravity ablations |
| Pi with the discipline, full manual (Antigravity B, at `418e051`) | 0-4 | 4/5 | about half the tokens of Codex |
| Pi with the discipline, manual with the gripper facts and the queue example (`1c5604b`) | 0-2 | 0/3 | rubric 1.0, 0.75, 0.75. s0 stacked but left the arms out; s1 and s2 left a bowl perched on a rim, 20 mm high |
| upstream Codex 0.165 harness on the same model | 0-4 | 5/5 | reference only; this repository stays on Pi |
| Pi with the discipline and the manual moved to disk (C) | 0 | 1/1 | 6× the tokens of B, 79 calls |
| `def`: discipline, vision, attach-views, temperature 0 | 0-4 | 3/5 | task median 234 s, longest 731 s |
| `vnx`: `def` with `--context vnext` | 0-4 | 2/5 | median 293 s |
| `tmp`: `def` with the server's temperature | 0-4 | 4/5 | median 172 s; s4 ran 1326 s, 129 calls |
| `cxt`: `tmp` with `--pi-codex-rules` | 0-4 | 3/5 | median 184 s |
| `vxt`: `tmp` with `--context vnext` (the default above) | 0-4 | 5/5 | median 160 s, longest 174 s; 95-98% of prompt tokens cached |

**What the runs showed:**
- The gap was the harness's base prompt, not the simulation or the model. Pi's own system prompt is 2.7 KB of
  coding-assistant text; Codex's is about 14 KB. The 1 KB discipline closes most of the difference.
- The sampling temperature is the other part: at the server's default 12 of 15 runs succeeded, at 0.0 5 of 10. Codex
  sends none.
- Context vNext does not lower the request size at these lengths (25-43 calls, prompts up to about 100k tokens with
  the baseline's image pruning); it keeps the prefix, so fewer tokens are prefilled uncached (median 52k against 77k
  per run). Its success difference to `tmp` (5/5 against 4/5) is within the spread.
- No configuration produced overlap through the queue. Every model, DeepSeek and Astra, in every harness, either
  blocks or starts an action and then waits; `--playbook` does not change that (decision-point replay, 216
  samples). Speed came from fewer retries, not from overlap. Model calls fill about 73% of the task's wall time;
  the arms move 33-53% of it.
- The failures left are placement precision (a bowl perched on a rim) and finishing details (arms not returned).
  These are task competence, not harness defects.

**Open, in this order:**
1. What the server's default sampling is on B200 (SGLang's sampling defaults or the model's generation config), so
   the setting is known and recorded rather than implied.
2. More seeds on the default configuration (5-9), 3-4 runs in parallel (only the success rate is compared).
3. Whether the `a.wait()`-raises arm (section 5) gets overlap without the escape routes.
4. The real cell (section 5, Phase 4).

## 1. Why a new baseline

Four groups of overnight runs on ORA's typed code mode (A–D, 2026-12-02/03, `stack_bowls`, DeepSeek on B200)
queued an action ahead of the running one 0 times. Even after the queue-first note reached the model (D1,
`09cb6a24f`), it was 0 of 20 boundaries. The model's pattern stayed "queue one action, wait, next".

The structural reason is in the queue itself: ORA's `robot.queue([...])` takes fixed-argument steps, not code. So no
step whose arguments depend on how the running step ends can be queued. Two more costs come from the synchronous
base:

- an observation publish between sub-steps (about 240 ms each in `ora-play-play-02e2ae4d2957`);
- one single-threaded Supervisor that every action passes. "Deferred code steps" on top of it would need re-entrancy
  it does not have.

`making-rua-fast` is the runtime this would converge to, and it already runs the same robot. Facts:

- upstream `fast-rua/making-rua-fast`, Apache-2.0;
- local clone `~/yuanbo/yam-data/ref/making-rua-fast` at `1162e7d`;
- robot: bimanual I2RT YAM, with a MuJoCo station scene and a real `i2rt` backend.

| Part | Where | Lines | What it does |
|---|---|---|---|
| driver | `robotd/` (`server.py`, `core/controller.py`, `backends/`) | ~8.0k | 250 Hz fast tick (4 ms); references (Ruckig goal, spline path, velocity, gripper); PD law; `until`/`on`/`then` conditions; per-tick guards: joint tracking clip, effort stop, gripper overload, workspace fence with planar speed cap, whole-gripper floor (`core/floor.py`), arm separation (`core/separation.py`); request and tick recorder |
| sim backend | `robotd/backends/mujoco_sim.py` | 651 | lockstep by default; `realtime=True` paces `advance()` to the wall clock (`_pace`, late-tick counts); cameras rendered on one EGL thread outside the physics lock; object poses only through the evaluator (`--control-addr`) and a developer-only `dev_truth` op |
| cameras | `robotd/camerad.py` | 267 | separate process for the real cell's RealSense grabs |
| client | `robot/` (`__init__`, `kernel`, `when`, `watch`, `viz`, `runner`) | ~5.4k | the agent's API; resident kernel with `kernel.queue(fn)`, `replace_from`, `planned_end()`, `after_motion` hooks, zero-gap handoff (next action first, then the report), drop-on-failure |
| harness | `scripts/agent_run.py`, `agent_run_real.py`, `agent/codex_driver.py`, `run_log.py`, `profile_run.py` | ~5.4k | bwrap sandbox, egress proxy, `AGENTS.md` from `docs/MANUAL.md`, action reports pushed into the running turn (`ActionEvents`), `look_if_idle` (`--pipelined`), image pruning, run log and profile |

The per-tick safety guards a Supervisor-free design needs already exist in `robotd/core/controller.py`.

## 2. The comparison this repository exists to make

Every comparison is between arms of this one system. The first one, and the model for later ones:

| | |
|---|---|
| Task | `stack_bowls`, simulated station, seeds 0–4 |
| Arms | `--pipelined` on (`kernel.queue(fn)` + `look_if_idle`) vs off (`kernel.start`, one action at a time) |
| Clock | real wall clock: robotd `--realtime`, so model time costs robot time as on the cell |
| Model | DeepSeek through one provider for every run (3.3) |
| Runs | ≥ 5 per arm, interleaved on/off, same host, same hours (the endpoint's latency changes over a day) |
| Cameras | continuous video on (upstream's `--streams-fps 6 --streams-depth-fps 3`, which the agent reads back through `robot.recording`). It is part of the core, not an optional recorder. The control-tick jitter it causes is fixed in the system: the simulated station renders in a camera process of its own, as upstream's `camerad` does on the real cell, not by turning video off. The runs of 2026-12-03 with `--streams-fps 0` lacked it. Measured with the camera process (docs/HOST-YAM.md, "Recording on"; `stack_bowls` seed 0, four cameras, the default recording, the witness, the timelapse and an RGB-D look every 5 s, 60 s, arms idle or moving): late ticks 0–0.04 %, none more than 2.1 ms late, no resyncs; rendered in robotd, 17.0–18.0 %, up to 35 ms late. |
| Episode end | the agent's `r.finish()`. Runs pass `--linger-s 5` (the default 60 s waits for an operator message after the last turn; in a-pi-pick-01 it was 60 of 113 s) |
| Reported | ORA check parts and rubric level; task wall time (agent start to `r.finish()`, `task_wall_s`), with the episode's wall and its linger apart; arm moving share over the task wall time; actions started while another ran (queued ahead); gap between consecutive actions; model calls; per-call model latency (TTFT and total, median and p90) per arm, so a difference in endpoint latency between arms is visible; episodes cut by a budget, separately |

ORA's D version (`09cb6a24f`) is a historical reference only. Its numbers came from B200 on a different clock and
are not a gate.

## 3. Changes to the fork

### 3.1 Agent driver: Pi in place of Codex

Replace `scripts/agent/codex_driver.py` (921 lines; `codex app-server --stdio`) with `scripts/agent/pi_driver.py`.
It keeps `CodexDriver`'s interface (`start`, `deliver`, `poll_inbox`, `finished`, `maybe_prune`, `close`), so
`agent_run_real.py` changes only where it constructs the driver.

- **Pi version and mode.** Pi RPC mode (`pi --mode rpc`, `@earendil-works/pi-coding-agent` 1.3.0, the version ORA
  pins), JSONL on stdio.
- **Upstream already ran Pi.** `scripts/agent_run.py` has an `--agent pi` path: Pi 1.3.0 in Codex's place,
  headless (`--mode json`, no steering), on `deepseek-ai/DeepSeek-V4.1-Flash-1017` with the request shape of ORA's Pi
  provider. Its helper files are not in the public release: `pi_shell.sh`, `pi_guard.js`, `pi_images.js`,
  `pi_timeout.js` and `pi_length.js`. They are, respectively:
  - commands in the sandbox;
  - write/edit confined to the workspace;
  - the image cap;
  - the 600 s bash limit;
  - a retry after a reply that spent all its tokens on reasoning.

  **First step of track A:** get those files from the upstream authors (same `fast-rua` organisation) or fs-mbz.
  Only what is missing is rewritten. Track A's own work is then the steered driver below, in place of `--mode json`.

**The driver contract: Pi's `steer` is not Codex's `turn/steer`.** Checked in Pi 1.3.0
(`core/agent-session.js` `_queueUserInput`, `pi-agent-core` `agent.js`):

- `steer` sent while Pi is idle only queues the message and returns `"queued"`. It starts no turn. Codex's
  `turn/steer` carries `expectedTurnId`, fails when the turn has ended, and `codex_driver.deliver` then starts a
  new turn. The same race in Pi leaves an action report unread and the agent asleep.
- Pi's steering queue hands over one message per turn by default (`one-at-a-time`). Its queue also survives an
  `abort`, and is injected after the next instruction.
- ORA's own Pi runtime met both and keeps reports out of Pi's steering queue altogether (`ora-pi/src/play/background.ts`,
  header comment).

So `pi_driver.py` must:

1. **Track the agent's state** from the RPC event stream (`agent_start` / `agent_end`), not assume it.
2. **Persist every event in the session; never only in a request.** A `context` handler's result changes one
   LLM call's messages and is not written to the session. A report injected there would be gone from the next
   request (the model forgets it, the prefix cache breaks) and missing from the session record. So, as ORA's
   `background.ts` does (`atTurnEnd`, `whileActionsRun`), a Pi extension delivers reports in one of two ways:
   - **running:** reports wait in a pending list. At the turn's `turn_end` the extension returns them as boundary
     entries (`custom_message`). Pi appends them after that turn's tool results, and the next call in the same
     run reads them. Nothing is returned after an assistant message that ended in `error` or `aborted`. A handler
     that throws loses its whole result, so the list is kept for the next boundary;
   - **idle:** `sendCustomMessage` for each report, the last with `triggerTurn: true`, which starts a turn.
3. **Close the race:** a report that arrives after a run's last `turn_end` but before its `agent_end` is sent the
   idle way right after `agent_end`.
4. **A report counts as delivered only once it is persisted** (boundary entry or `sendCustomMessage`), not when a
   request is built. Pi's `steer` queue is not used. The `context` extension does image retention only (6.1).
5. **Log each event** with how it was delivered (`in_turn` or `new_turn`) and when, in the `ActionEvents` delivery
   log.

| Codex app-server (today) | Pi |
|---|---|
| thread start + first turn | `prompt` |
| `turn/steer` into the running turn | pending list, returned as `custom_message` entries at `turn_end` (persisted) |
| `turn/steer` failing at a turn's end → `turn/start` | `agent_end` with pending events → `sendCustomMessage(..., triggerTurn: true)` |
| interrupt | `abort`, then `clear_queue` |
| `maybe_prune`: a new thread with history reloaded, all but the newest 4 images (+1 `monitor*`) replaced by a note | the same replacement in the `context` extension, in every request, with no restart (logic from `codex_driver.prune_images`) |
| Codex rollout as the agent record | Pi's session JSONL, read by `run_log.py` |

- **Where Pi runs (first comparison).** Inside the outer bwrap sandbox, as upstream's `--agent pi` did, with the
  model reached through upstream's egress proxy. This is the quickest path, and it is what upstream measured.
- **Pi moves out of the sandbox before Phase 2b and the real cell.** Pi then runs on the host with the key, and only
  the commands run in bwrap:
  - Pi's `bash` uses a `spawnHook` that wraps each command in the sandbox;
  - the resident kernel stays in a long-lived sandbox and is reached through its socket.

  This removes the credential-in-sandbox shortcut that the upstream README lists, and it gives the charged clock a
  gate the agent's code cannot reach.
- **Tools** are Pi's own (`bash`, `read`, `write`, `edit`). The agent's commands are unchanged
  (`python -m robot.kernel <<'PY' ... PY`).
- **Images:**
  - Programs print the images they showed as `[views] [...paths]` (`docs/MANUAL.md`). Codex opened them with its
    built-in `view_image`; Pi's `read` returns an image block for a PNG.
  - Neither the template nor the manual names `view_image`. Check whether Pi's built-in system prompt is enough for
    the model to `read` those paths. If not, add one line to `AGENTS.md.template` ("open a `[views]` path with
    `read`").
  - Pushed action reports carry their images already (`ActionEvents`).
  - Codex also needed a separate `view_image` call per `[views]` path, so this costs no more than upstream. The
    first Pi runs made 4–9 `read` calls an episode. Attaching the images to the `bash` result that printed them is
    Phase 3e, measured as its own arm.

### 3.2 Charged clock (Phase 2b, after the first comparison)

Not needed for the first comparison, which runs on the wall clock. It is built after it, so that results stop
depending on the endpoint's speed. It needs more than robotd: the kernel and the profile use the wall clock today.

- **Robot time in the client and profile:**
  - **Kernel** (`robot/kernel.py`): `Action.t0`/`t1`/`elapsed`, `_watchdog`, `actions.json`'s `deadline` and the
    durations in reports (`done in 9.8 s`) all use `time.time()`. Under a held clock a slow model call would let the
    watchdog stop a held action, and reports would count model time as motion time. They move to robotd's clock
    `t`, which the kernel reads from its connection.
  - **Profile** (`scripts/profile_run.py`): it intersects spans in wall time; it moves to robot time.
- **Idle is not held.** When Pi is idle, waiting for a pushed event, the world runs paced to the wall clock (table
  below). An action running while the agent waits therefore ends and pushes its report, as on the real robot. A
  rule that held the world whenever no model call or tool ran would deadlock exactly there.

A third pacing mode for robotd's simulated backend, next to lockstep and realtime: `--clock charged`.

- **Why lockstep and realtime are not enough.**
  - Lockstep cannot measure overlap. A queued action's blocking calls tick the world at CPU speed while the model
    thinks, so motion becomes free.
  - Realtime measures overlap, but the result depends on the endpoint's speed, which varies between providers and
    hours.
- **Semantics.** World time passes only by charges:

  | When | What happens to world time |
  |---|---|
  | Model is generating | Held: the control loop does not tick |
  | Model response ends | Advances by `ttft_s + output_tokens / tps` (output tokens include reasoning tokens). The tick loop runs normally during the grant: kernel threads see motions end, queued actions start and reports are made inside it, as on the real robot (the piecewise behaviour of ORA `01b31c364`). The grant is paced at `--charge-pace` × wall speed (default 1.0), so the kernel's handoff timing is the same as in realtime |
  | Tool call running, or Pi idle (turn over, waiting for a pushed event) | Runs paced to the wall clock, as in realtime |

- **Mechanism.**
  - A clock gate in robotd's control loop, in front of `backend.advance()`, with three states: `held`, `granted(dt)`
    and `running`.
  - It is driven only through the episode's `--control-addr` socket (`clock_hold`, `clock_grant {dt}`,
    `clock_run`), which is outside the sandbox.
  - A Pi extension in the host Pi process sends `clock_hold` on `before_provider_request`. On the assistant's
    `message_end` it sends `clock_grant` with the usage and awaits it before any tool runs, then sends `clock_run`.
  - Blocking requests in charged mode wait on the condition variable, as in realtime; they never tick the world
    themselves.
- **Recording.** Every hold, grant and run, with world time and wall time, in robotd's recorder
  (`clock.jsonl`). The profile computes model share and overlap in world time.
- **Required tests**, from ORA's two failures:
  - **No deadlock** (`a7c816fa9`): a background action blocked in a motion while the clock is held must not stop a
    later grant from advancing.
  - **Piecewise start** (`01b31c364`): an action queued behind one that ends inside a grant starts inside the same
    grant, and its first command's world time is within one tick plus the kernel handoff of the previous end.
  - World time at episode end equals the sum of grants plus run-time spans, within 1 tick per transition.
- **ORA reference code:** `ora/orchestrator/episode/charged_clock.py`, `ora/agent/pi/charged_clock.py`,
  `ora/environment/backends/yam/charged_world.py` on ORA branch `yuanbo/end-correction-D-keep` (`09cb6a24f`).

### 3.3 Model

- **Provider.** Pi's OpenAI-compatible provider, one per comparison, named in `meta.json`.
- **Default on M2:** the DeepSeek API, key in an environment variable, endpoint the only egress (Pi is on the host,
  so the egress proxy is no longer needed for the model).
- **B200** (`b200_dsk1017_low_16k`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`) is an alternative where its tunnel
  reaches. Results on one provider are never compared with results on the other.
- **Which checkpoint:** the API's model is probably not the B200 checkpoint. Record the model id the endpoint
  reports in every run.
- **On the wall clock (first comparison)**, the endpoint's latency is part of the result. So both arms run on the
  same provider, interleaved, in the same hours, and every run records each call's TTFT and total time. Once the
  charged clock exists (Phase 2b), latency changes only wall time.
- **Prefer a low-latency endpoint where M2 can reach one** (an internal replica through ora-router, or B200), over
  the public API, if its latency is steadier.
- `gpt` through Codex stays available on the unchanged upstream path, for one reference run showing that the fork
  reproduces upstream overlap. It is in no comparison.

### 3.4 Task: `stack_bowls` with ORA's scoring

- **Since 2026-12-04 no ORA at run time.** The layout (bowls, seeded start places, instruction) and the scoring (the
  `scenes/checks.py` parts and the `scenes/rubrics.stack_bowls` level) are this repository's own copy of ORA's at
  `ad39f728e`, `tasks/stack_bowls_ora.py`, each piece naming its ORA file. Fixtures ORA itself wrote at that commit
  (`tests/data/stack_bowls/`, by `scripts/dev/stack_bowls_fixtures.py`) lock it: seeds 0–19 laid exactly, and ORA's
  verdict on every recorded `stack_bowls` run (end and `r.finish()`) and on cases at each tolerance's edge, parts and
  rubric to 1e-9. `verdict.json` keeps its format; its `source` names the copy, the ORA files and the commit. The
  items below are how it was first built on the pinned ORA.

- **Bowls:** add `stack_bowls` to `tasks/yam_station.py`: three bowls with the sizes and seeded start places of
  ORA's `ora/environment/backends/yam/scenes/stack_bowls.py`.
- **Bowl geometry: port ORA's vessel builder; do not approximate it.**
  - **The constraint.** ORA's scoring takes an upper bowl as nested when it sits ORA's `nesting_step_m` above the
    lower within `RESTS_M` = 5 mm.
  - **How ORA meets it** (`ora/environment/backends/yam/scene_objects.py`):
    - a floor disc plus `WALL_WEDGES` = 20 convex wall wedges and a visual-only mesh;
    - wall geoms on their own collision bits (`WALL_CONTYPE, WALL_CONAFFINITY` = 2, 1), so walls do not catch on
      walls and a bowl's floor slides down into the one below;
    - `VESSEL_FRICTION` = 0.5.
  - **What upstream lacks.** Its `Part` (`robotd/robots/yam_station/scene.py`) has neither a mesh nor
    `contype`/`conaffinity`. So `Part`/`Obj` gain those fields, and ORA's builder is ported with its constants.
  - **Audit the bits.** Upstream already uses collision bits for the finger pads (`contype=1, conaffinity=1`) and an
    invisible geom (`contype=0, conaffinity=2`). Check every pair against the walls' bits before trusting a
    stack.
  - **Done when** a dropped upper bowl settles at ORA's nesting step within 2 mm.
- **Fourth camera.** Upstream's simulated station has three cameras (`CAMERAS`: `left_wrist`, `right_wrist`, `top`).
  The real cell and ORA's physics cell also have `front`, and an oblique view is what tells a bowl resting on a rim
  from one nested.
  - Add `front` at the pose ORA's physics station uses, in this track, before Phase 1, so every run of every arm
    has the same four cameras.
  - Upstream's own `docs/AGENT_PLAYBOOK.md` already refers to `front`.
- **Scoring:** the task's check builds ORA `Thing`s from `backend.object_pose` and the bowls' ORA item entries, then
  calls ORA's pure scoring (poses in, result out, no MuJoCo):
  - `scenes/checks.py`: the parts behind ORA's "6/6";
  - `scenes/rubrics.stack_bowls`: the RoboCurve level.

  It runs in robotd's evaluator, outside the sandbox, and is written to `verdict.json`, never returned to the agent.
- `pick_cube` and `two_cubes` stay, as the smoke and a two-stage check.

### 3.5 Profile

Extend `scripts/profile_run.py` to give every field in section 2's "Reported" row, from:

- robotd's requests (on the wall clock robotd's `t` keeps pace with wall time, so wall-time spans are valid; after
  Phase 2b, robot time and `clock.jsonl`);
- the kernel's journal (`queued`/`started`/`ended`/`dropped`);
- the `ActionEvents` delivery log;
- the Pi session (usage per call).

Output one JSON per run and a table per comparison.

## 4. ORA's rules, as they hold here

| Rule | How it holds | Remaining gap |
|---|---|---|
| No privileged information | Object poses stay in robotd (evaluator, tests); the agent API has none | `dev_truth` is served only with robotd's dev flag: runs start without it, and `meta.json` records the flag |
| Success from the official boundary | ORA's `checks`/`rubrics` on end-state poses, run by the evaluator | none |
| Safety on every motion | robotd's per-tick guards and fence, whatever code sends the command | Operator RELEASE/PARK share the agent's socket upstream. Sim only until a separate operator socket exists (Phase 4, 2) |
| Credentials outside agent code | First comparison: the key is inside the sandbox with Pi, as upstream; only the model endpoint is reachable | Pi moves to the host before Phase 2b and the real cell (3.1) |
| Model-visible identity | `AGENTS.md` and the client tree hashed into `meta.json` per run | no lock file; a change to either is a commit of its own, named in the comparison |
| Hash-bound evidence | robotd records, Pi session, `timeline.jsonl` (and `clock.jsonl` after Phase 2b) | `manifest.sha256` at episode end (Phase 3, evidence readers) |

## 5. Phases and parallel tracks

### Phase 0: the fork on M2 (serial, ~0.5 day, gates everything)

1. **Repository.** Create the private repository `ora-async-pi` from upstream `1162e7d`, keeping its history (push
   the clone to a new private repo; a GitHub fork of a public repository cannot be private). Add a `NOTICE` naming
   upstream. Copy this spec in as `docs/SPEC.md`. Add a remote `upstream`.
2. **Host checks on M2.** Record each in `docs/HOST-M2.md`:
   - OS and kernel;
   - unprivileged user namespaces for bwrap (`bwrap --unshare-all true`);
   - EGL rendering on the GPU (`MUJOCO_GL=egl`);
   - CPU count, RAM, GPU model and memory;
   - disk space for runs;
   - outbound HTTPS to the model endpoint.
3. **Install and test.** `scripts/install.sh`, then `pytest`.
4. **Sim smoke.** `python scripts/agent_run_real.py --sim pick_cube --agent standin --lockstep` and the same
   without `--lockstep` (realtime). Measure the realtime run's late ticks and resyncs while all cameras render
   (three upstream; four once track C adds `front`, measured again then), and peak RSS.
5. **Exit criteria:**
   - tests pass;
   - both standin episodes complete;
   - the realtime run holds real time (late ticks < 1%, no resyncs);
   - the number of parallel lanes M2 can hold is written down (one lane = one robotd + kernel + Pi).

### Tracks A, C, D (in parallel after Phase 0, ~1–2 days each)

| Track | Builds | Done when | Depends on |
|---|---|---|---|
| A. Pi driver | 3.1: upstream's Pi helper files (obtained or rewritten), `pi_driver.py` with the driver contract, the `context` extension (pending events, image retention), `run_log.py` on the Pi session, `meta.json` hashes and dev flag | `pick_cube` in realtime sim with the model completes. A scripted test of the driver delivers events while running, while idle and at `agent_end`, and none is lost or delivered twice. The harness takes a report within 0.5 s of its writing (`received − written`, median). The wait from there to the next Pi boundary, where the report enters the session (`delivered − written`), is reported, not gated: it lasts until the running model call or tool call ends, as Codex's `turn/steer` did (a-pi-pick-04: 0.81 and 3.10 s, the second behind a 3 s `a.wait()`) | Phase 0 |
| C. `stack_bowls` | 3.4: ORA's vessel builder ported (mesh and collision-bit fields), the `front` camera, seeded starts, ORA scoring adapter, ORA pinned in the environment | a scripted stack scores 6/6 parts and rubric 1.0; untouched bowls score the empty result; a dropped bowl settles at the nesting step within 2 mm; three seeds load; realtime still holds with four cameras | Phase 0 |
| D. Model and profile | 3.3 provider config and 3.5 profile | the profile reproduces hand-counted values (queued ahead, gaps, model latency) on one A run | A's first run |

Track B (charged clock) is not on the path to the first comparison; it is Phase 2b.

Each track is a branch in `ora-async-pi`, merged to `main` by pull request with its tests. Upstream code is changed
only where the track needs it, so upstream merges stay easy.

### Phase 1: integration (~0.5 day)

`two_cubes` in realtime sim, one run each with `--pipelined` on and off.

**Exit:**
- both complete;
- no event is lost or delivered twice (the driver log);
- the profile fills every field.

### Phase 2: the first comparison (~0.5–1 day)

Section 2, as specified: `stack_bowls`, ≥ 5 per arm, interleaved, on the wall clock, one provider. Results go to
`docs/RESULTS.md` in `ora-async-pi`, with a dated entry in ORA's `internal/yam-station/latency-log.md` pointing at
it.

### Phase 2b: charged clock (~3–4 days; deferred, not on the path to Phase 3)

Decided 2026-12-03: comparisons run on the wall clock against B200 (TTFT median 0.23–0.34 s in the first Pi runs),
so Phase 3 starts right after Phase 2. 2b is built only when a comparison needs model speed as a parameter.

Steps:
1. Pi out of the sandbox (3.1).
2. Robot time in the kernel and the profile (3.2).
3. The clock gate and its tests (3.2).
4. Rerun the Phase 2 comparison charged, at 1500 tok/s and TTFT 0.4 s (the values of ORA's 1500-series runs).

Later comparisons may then use either clock, and say which.

### Phase 3: the agent side, one arm at a time (section 6 gives each part's content)

Each step is an arm against the Phase 2 baseline: same task, seeds, clock, TPS and provider, ≥ 5 runs per arm,
interleaved. A step that does not improve success or wall time is not kept as the default, but its branch stays.

| Step | Arm | ~Effort | Main measure |
|---|---|---|---|
| 3a | Tool library: ORA perception behind `vision`, through ORA's services (6.3) | 0.5–1 day | success, steps to the first grasp |
| 3b | Tutorial layer: ORA's planner service, timing and examples (6.4) | 1–2 days | success, failed or refused moves, wall time |
| 3e | `[views]` images attached to the `bash` result that printed them, instead of a `read` call each (3.1) | 0.5 day | model calls, task wall time |
| 3c | System prompt: ORA's YAM manual content (6.2) | 1 day | success, refused moves |
| 3d | Context: ORA's Context vNext in place of the baseline retention (6.1) | 1–2 days | request bytes, cache hit rate, model time; success unchanged |

Order: 3a and 3b are built in parallel; 3a is measured first, because without perception the agent finds the bowls
by colour masks, and every later arm is measured with perception on. 3c–3e are independent of each other.

**ORA evidence readers** go in alongside Phase 3. They are needed before any result is shown in ORA's tools:

- `manifest.sha256` at episode end;
- a reader so ORA's `ora profile` / `ora web --runs` open these runs.

### Phase 4: physics and the real cell

1. **ORA's calibrated physics:** a backend behind `robotd/backends/base.py` that wraps ORA's `PhysicsWorld`. It
   carries the measured model error (link mass scale 1.21, joint friction), the arm landing short, and ORA's settle
   compensation (`77955b2de`). The Phase 2 comparison is rerun on it, to see if the result holds on the cell model
   ORA was tuned on.
2. **Operator socket:** a separate operator socket, not bound into any sandbox, on which an operator stop latches
   against the agent. Required before any real-cell episode.
3. **Real cell:**
   - bring-up of `backends/yam_i2rt.py` on our YAM with the owner present: guards, operator stop, park on SIGINT,
     camerad and control-tick jitter;
   - upstream runs 250 Hz MIT mode, while ORA's `RealRig` runs 50 Hz position control. Which one is decided at
     that bench test, from measured CAN load and tick timing;
   - then the Phase 3 default configuration on real tasks, attended.

## 6. The agent side: context, system prompt, tools, tutorial layer

**Rule (owner, 2026-12-03): reuse ORA's leaf code; do not build a parallel version, and do not bring back ORA's control flow.** ORA's prose is not leaf code. Its tool descriptions and policy texts were written for a synchronous,
tool-only model, and they carry behaviour rules: "look before the next step", "re-plan after any world action", "Does
not: ..." lists, required call orders, selection rituals. Of ORA's text the fork takes only:

- facts: signatures, returned fields and frames, error codes, measured numbers, and the cell's physical dimensions and
  limits;
- never its behaviour rules.

A manual the agent reads says what exists and what it returns; the agent decides how to use it. Each model-visible
addition reports its size in AGENTS.md. Leaf code means:

- service clients;
- perception and grasp math;
- the planner;
- retiming;
- context retention;
- physical facts about the cell.

Control flow means the Supervisor, typed tools, per-step observations, `wait`, and required sequences. For tools, context management and the
system prompt, the fork uses ORA's own modules and policy text from the pinned checkout (`ORA_PIN`), and writes only
the adapter the fork's API needs. Where that means:

- **TypeScript.** ORA's TypeScript (`ora-pi/src/context/vnext/`, `play/context_images.ts`) is imported from the pin by
  the Pi extensions; Node 24 runs `.ts` as ORA's own `ora-pi/src/main.ts` does.
- **Agent-side Python.** ORA's agent-side Python (`ora/agent/toolkit/` lib and tools, `curobo_client.py`,
  `open_timing.py`) is bound read-only into the sandbox, file by file, or, when it needs the trusted host, runs in
  the host-side proxy.
- **Policy text.** ORA's policy text (`ora/policy/...`) is used by path, with its SHA-256 recorded.
- **What stays hidden.** The scene checks and rubrics stay out of the sandbox.

Each part reports what could not be reused and why.

Self-built parts of the baseline (track A), to be replaced by ORA's where one exists:

- `pi_context.js`'s retention: by Context vNext in 3d.
- `[views]` handling: by ORA's image attachment in 3e.
- `pi_reports.js`/`pi_driver.py`: follow ORA's `play/background.ts` design. They stay until ORA's module can run
  without ORA's Supervisor.

The baseline takes upstream's agent side as it is. ORA's agent-side work comes in only in Phase 3, one part per
arm. Nothing from ORA's typed code mode (`ora/agent/code_mode/typed/`, the `steps.*` queue, the `wait` tool,
ToolSurface JSON schemas) is ported. Upstream's `robot` client is the Pythonic interface, and it replaces the
typed-interface rework.

### 6.1 Context

- **Baseline (track A):**
  - Pi's own session with auto-compaction off. The context window is 1M tokens, and an unplanned rewrite in the
    middle of a comparison is worse than a long request.
  - Image retention as upstream's Codex path: the newest 4 images plus the newest `monitor*` image are kept, across
    tool results and pushed action reports; older ones become `[image removed from the history: <path>]`.
  - Implemented as a Pi `context` extension, recorded per request (images kept, images dropped, request bytes).
- **Phase 3d:** ORA's Context vNext retention (`ora-pi/src/context/vnext/`: aging by byte and token hysteresis,
  `age.min_saving_ratio` 0.1, so a cached prefix is rewritten rarely), ported as a second `context` extension and
  selected by flag. Measured by request bytes, prefix-cache hit rate as the endpoint reports it, and model time.
  - **As built** (branch `phase3d-context`): `--context vnext` (default `baseline`). `scripts/agent/pi_context_vnext.js`
    imports ORA's engine, timeline model and Pi view from the pin. They are bound into the sandbox file by file, each
    checked against its sha256 (`scripts/context_vnext.py`; docs/ORA-PIN.md says what is imported and what is not).
  - The configuration is the scheme `context_vnext_keep`. Once the endpoint counted a request at 100,000 input tokens
    and 6 more exchanges have left the newest 6, every older exchange ages in one step. A result over 8,192 bytes
    keeps its size only (`{"externalized":true,"result_bytes":N}`). A result whose whole text is a JSON object also
    keeps its status fields; Pi's results are command output, so this is rare. An image becomes
    `[image removed from the history: PATH]`. An aging that would save less than a tenth of the request waits.
  - Images are vnext's: each image stays until its exchange ages. `pi_context.js`'s batches do not run. Operator
    messages are never changed.
  - Each request's record in `pi/driver.jsonl` has `context`: the event (the exchanges aged), the bytes before and
    after, and whether the previous request's messages are its prefix. `scripts/decision_replay.py context` rebuilds
    a run's requests in either setting, offline.

### 6.2 System prompt

- **Baseline (track A):**
  - Pi's built-in system prompt, plus `AGENTS.md` as its context file, as upstream's own `--agent pi` path did.
  - `AGENTS.md` comes from upstream's `AGENTS.md.template`: task, environment, Pi's bash time-limit line, and
    `docs/MANUAL.md` verbatim (410 lines).
  - The sim world paragraph replaces the cell description.
  - Both texts are saved per run, and their SHA-256 recorded in `meta.json`.
- **Phase 3c:** ORA's YAM content, compared section by section against upstream `MANUAL.md` and added only where it
  says something the manual does not. Only physical facts come in: pad and gripper dimensions, camera set and placement, depth noise by
  material, how far the real arm lands short, the fence. None of `boundary-v1.md`'s acceptance and behaviour rules
  come in. Budget: the addition stays under 3 KB. The candidates are:
  - `ora/policy/embodiments/yam-station/manual-public-geometry-v1.md`: pads, opening, TCP, camera set, the arm
    landing short;
  - `ora/policy/environments/yam/boundary-v1.md`: real depth noise, acceptance vs arrival vs grasp.

  One arm with the additions vs the baseline.
- **Rule:** prompt changes are made for task competence, never to fix latency or queueing behaviour, which are
  solved in the system.

### 6.3 Tool library

- **Baseline:**
  - Pi's `bash`, `read`, `write`, `edit`;
  - the upstream client library: `robot` (moves with `free=`, paths, `r.ik`, `r.reachable`, `dry_run`, guarded moves
    with `until`/`then`/`on`, compliance), `when`, `watch`, `viz` (ghost overlays, 3D views, marks) and `kernel`.
  - No perception models: the agent segments by colour and depth in its own code.
- **Phase 3a:** `vision`, the way ORA reaches its perception (decided 2026-12-03). The GPU services stay where and
  as ORA runs them, reached over their HTTP APIs. Nothing new is deployed, and no GPU is used on this host for
  perception.
  - **Services:** SAM3 and Contact-GraspNet on B200 (`ORA_SAM_PORT` 8314, `ORA_GRASP_PORT` 8315, through the same
    tunnel as the model), and PromptDA on this host (`:8770`). Readiness is ORA's own qualification report
    (`~/yuanbo/yam-data/services/b200/qualification/`, as `services/b200/env.sh` reads it).
  - **Host side:** a thin proxy outside the sandbox that uses the pinned ORA's
    `ora/agent/model_services/clients.py` as ORA's host does. It holds the endpoints and any credentials, and logs
    every request and result digest with its latency into the run.
  - **Agent side:** one Unix socket bound into the sandbox (`$VISION_ADDR`, the slot upstream's template already
    has). `vision/` is a client in the standard library plus numpy: it takes an in-memory frame (`r.cameras()`
    output) and returns masks, points and grasp poses as numpy, usable inside `kernel.queue(fn)`.
  - **Manual:** `docs/VISION.md`, in the template's vision slot.
  - Upstream's own vision service is not waited for.
  - **As built** (branch `phase3a-vision`): PromptDA is left out (down on this host, and simulated depth is exact).
    Only ORA's leaf code is reused, in the proxy: the two service clients, the mask measurement
    (`lib/perception/measurement.py`), the point-mask selection (`lib/perception/selection.py`), the scene fusion
    (`ora/contracts/rgbd_fusion.py`) and the grasp admission and YAM TCP compilation (`lib/grasp/learned.py`,
    `frames.py`). ORA's typed tool layer (declarations, host dispatch, data interface, published observations) is
    not; nothing binds a call to an observation or keeps state between calls. The agent's API is three functions on
    frames (`vision.ground`, `vision.segment`, `vision.grasps`); `docs/VISION.md` states facts only (signatures,
    returns and frames, error codes, measured times, physical limits), no usage rules. Grasp poses come back in the robot client's TCP convention (ORA's public
    TCP turned by ORA's `TCP_AXES_IN_SITE`), and ORA's YAM action box keeps its floor 7 mm under this table.
- **ORA tools not ported:** the rest of ORA's toolkit (`ora/agent/toolkit/tools/`: `move_pose`, `grasp_execute`,
  `preview_move`, `check_task` and the others) are motion and inspection wrappers that upstream's `robot` and
  `viz` already cover, or that would need privileged data.

### 6.4 Tutorial layer

- **Baseline:**
  - upstream's "Using libraries": the URDF and MJCF from `r.description`, cuRobo and PyRoKi in the libs Python, and
    `r.move(qs, joints=names, times=...)` to run a planner's path;
  - no ORA tutorial content.
- **Phase 3b:** ORA's tutorial mode as importable modules and runnable examples, not as a mode with its own
  ceremony. cuRobo is reached the way ORA reaches it, as a service, not run in the sandbox:
  - **Planner:** ORA's planner service (`ora planner serve`, a warm cuRobo V2 worker). `curobo_client.py` (standard
    library plus numpy, cuRobo's classes and calls forwarded unchanged) is bound into the sandbox and reaches the
    service through a socket the host proxies, as the vision client does. The agent keeps its planner object and
    voxel world in the kernel namespace, so the world is built once and updated.
  - **Timing:** `timing.py`, pure-NumPy retiming into `r.move(qs, times=t, joints=names)`. From
    `ora/agent/code_mode/typed/open_timing.py`.
  - **Examples:** `examples/`, the tutorial steps rewritten on upstream's API. From
    `ora/policy/tutorials/primitives-v1-background/`.
  - The ORA paths are on branch `yuanbo/end-correction-D-keep`.
  - Where the planner service runs (this host's 8 GB GPU next to MuJoCo's EGL, or B200) is decided when 3b starts,
    by measured GPU memory.

## 7. Merges

| What | Into | When | How |
|---|---|---|---|
| a track or Phase 3 step branch | `ora-async-pi` `main` | when its done criteria pass | pull request with its tests; one comparison result per Phase 3 step in `docs/RESULTS.md` |
| upstream `fast-rua/making-rua-fast` | `ora-async-pi` `main` | at phase boundaries only, never during a comparison | one merge commit, then Phase 0's smoke and Phase 1's `two_cubes` again |
| `ora-async-pi` runs | ORA's readers | Phase 3 | the evidence readers of Phase 3; ORA reads, never imports the runtime |
| a decision on ORA's synchronous YAM code mode | ORA `main` | after Phase 2, and only if pipelined beats unpipelined there with queued-ahead > 0 | ORA's H9–H11C YAM code-mode work stops; `main` is tagged `archive/yam-sync-codemode-<yyyymmdd>` before any of it is removed, as ORA's rules require |
| the runtime itself into ORA | ORA | after Phase 4 on the real cell, if at all | decided then. Either ORA launches the fork as an external runtime (an `ora` subcommand that starts it, with readers), or the runtime moves into ORA under ORA's rules (layers, prompt pinned by `policy.lock`, model-visible checks). The first is the default, because it keeps upstream merges possible |

## 8. Repository and dependency on ORA

- **Repository:** `ora-async-pi`, private, with upstream history kept and an `upstream` remote. Registered in ORA's
  `internal/INDEX.md` and `internal/catalog.yaml` when created.
- **ORA as a library:** a pinned ORA commit installed in the fork's environment. Allowed imports are the YAM scene
  checks and rubrics with their `controllers/yam_station` constants, and later the model-service clients and
  `PhysicsWorld`. ORA never imports the fork. Moving the pin is a commit of its own, with the reason.
- **ORA itself does not change** for Phase 0–2.

## 9. Handoff to M2

The session on M2 starts with:

```bash
git -C <ora-dev checkout> fetch origin yuanbo/ora-async-pi-spec yuanbo/end-correction-D-keep
git -C <ora-dev checkout> show origin/yuanbo/ora-async-pi-spec:internal/yam-station/pico-spec.md   # this file
```

Then Phase 0, step 1. The upstream clone is `https://github.com/fast-rua/making-rua-fast` (pin `1162e7d`).
Read in this order:

1. upstream `README.md`, `docs/ARCHITECTURE.md`, `docs/MANUAL.md`;
2. `robot/kernel.py`'s docstring;
3. `scripts/agent_run_real.py`'s docstring and `ActionEvents`;
4. `scripts/agent/codex_driver.py`.

House rules carried over from ORA:

- commit as `freemty <46865688+freemty@users.noreply.github.com>`;
- push only when the owner asks;
- no fixes for model slips in the harness;
- comparisons are interleaved arms on one provider, never single runs.

## 10. Open decisions

1. Whether upstream's Codex path is kept working after track A. Proposed: kept, untouched, for the one GPT
   reference run.
2. Bowl build (parts vs mesh), settled in track C by the nesting-step criterion.
3. The second TPS level for Phase 2 (800 tok/s, as ORA's 800-series), if the first comparison shows an effect.
