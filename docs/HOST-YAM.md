# Host checks: the YAM workstation (Phase 0)

Measured 2026-12-03 (PST) on branch `phase0-host` (base `a003f97`), environment `/home/ybyang/yuanbo/envs/ora-async-pi`
(`$ROBOT_HOME`). The spec's Phase 0 names `docs/HOST-M2.md`; this file is the same record for the YAM
workstation, which is where Phase 0 ran. The host is shared: during the measurements other sessions ran test
suites, track A's stress tests and track C's realtime checks, beside about ten Claude sessions and an IDE server.
The load average is given with every measurement.

Every command below runs after

```bash
source /home/ybyang/yuanbo/envs/ora-async-pi/env.sh
export PYTHONPATH=<this checkout> MUJOCO_GL=egl          # env.sh points PYTHONPATH at the main checkout
```

and through `~/.local/bin/heavy` (a systemd scope with a 9 GB memory cap), one simulator of ours at a time. Only the
gate measurement ("Phase 0 gate" below) ran under `flock $ROBOT_HOME/sim.lock`, which serialises simulators across
the tracks. The other runs did not, and track C's realtime checks may have overlapped some of them; the load average
beside each is what there is to judge that by.

## Machine

| | |
|---|---|
| OS | Ubuntu 26.04 LTS, kernel 7.0.0-43-generic (PREEMPT_DYNAMIC), x86_64 |
| CPU | 12th Gen Intel Core i7-12700KF: 12 cores (8 P + 4 E), 20 threads, up to 5.0 GHz |
| RAM | 14 GiB (15283 MiB); swap 4 GiB: full at 21:22, 2 GiB used at 21:34; available 5.5–8.5 GiB during the measurements |
| GPU | NVIDIA GeForce RTX 3070 Ti, 8 GiB, driver 595.99.02; 0.56–0.86 GiB in use by the desktop and others |
| Disk | `/` 915 GB, 46–47 GB free (95 % used); `/tmp` tmpfs 7.5 GB (RAM: large outputs go to `$ROBOT_HOME/tmp/`) |
| Python | 3.11.18 (the venv), MuJoCo 3.17.0, NumPy 2.4.6; Node 24.15.0 |
| Model endpoints | `https://api.deepseek.com/v1/models`: HTTP 401 without a key, 0.30 s (reachable). B200's tunnel listens on 127.0.0.1:8100 (not queried) |

## Sandbox: bubblewrap under AppArmor

`kernel.apparmor_restrict_unprivileged_userns = 1`, `kernel.unprivileged_userns_clone = 1`. As upstream's
`scripts/agent_run_real.py` docstring describes for its cell:

| Check | Result |
|---|---|
| `/usr/bin/bwrap --unshare-all --ro-bind / / true` (bubblewrap 0.11.1) | works: the AppArmor profile `bwrap-userns-restrict` lets the system bwrap create namespaces |
| Codex's bundled bwrap (`$ROBOT_HOME/codex/0.165.0/codex-resources/bwrap`), same command | fails: `loopback: Failed RTM_NEWADDR: Operation not permitted` |
| the system bwrap inside the system bwrap | fails: `No permissions to create a new namespace` |

So there is one sandbox layer, the system bwrap, as upstream runs it (`agent_run_real.py` picks `/usr/bin/bwrap`).
The stand-in episodes below confirm it (`p0-standin-rt-a/codex/events.jsonl`): the repository, `runs/`, `~/.ssh` and
the Codex home are not there; `agent-runs/` exists only as the parent of the bound model files; `/workspace` and
`/tmp` are writable, `/opt/robot-api` and the camera recordings read-only; robotd and its cameras are reached
through the bound sockets; the only network is the egress proxy (chatgpt.com 200, anything else 403); and
`/codex-home/auth.json` is readable, the known one-layer shortcut (with the stand-in an empty file). For
track A and Phase 2b: Pi on the host wrapping each command in `/usr/bin/bwrap` is one layer and works; anything that
runs bwrap inside the episode's sandbox does not.

## Rendering: EGL on the GPU

`MUJOCO_GL=egl` renders on the RTX 3070 Ti (`robotd/backends/egl.py` picks the EGL device of GPU 0). A simulated
robotd's EGL context holds 169 MiB of GPU memory (`nvidia-smi`, a `G` process). The first render (the context) takes
about 110 ms, before the realtime clock starts. Per grab, on the render thread (640x480):

| Grab | p50 | p90 |
|---|---|---|
| 1 camera, colour | 9.0 ms | 9.9 ms |
| 1 camera, colour and depth | 12.3 ms | 13.3 ms |
| 2 cameras, colour | 15.0 ms | 15.2 ms |
| 2 cameras, colour and depth | 22.0 ms | 23.7 ms |
| 3 cameras, colour | 20.8–21.4 ms (11.0 ms in one run) | 21.4–36 ms |
| 3 cameras, colour and depth | 24.8–29.4 ms | 30–34 ms |

About 6 ms per camera for colour and 8–10 ms per camera with depth (from the `m-c*`, `m-streams` and `b-streams`
runs below; the render thread's own time, posing included).

## Install and tests

`scripts/install.sh` with `mujoco>=3.2` installs MuJoCo 4.1.0, on which 81 of the 174 upstream tests fail
(`MjSpec.add_geom`'s arguments changed). The fork pins 3.17.0, the version ORA's YAM interpreter runs on this host,
on which all 174 pass (both from the setup step, commit `a003f97`). On this branch, MuJoCo 3.17.0:
`flock $ROBOT_HOME/sim.lock heavy python -m pytest -q -p no:cacheprovider tests` at `e8bf30a` gave 190 passed in
96 s (the 174 upstream tests and the 16 of `tests/test_profile_run.py`).

## Sim smoke: the stand-in episodes

| Run (`$ROBOT_HOME/agent-runs/`) | Command | Result |
|---|---|---|
| `p0-standin-lockstep` (the first) | `scripts/agent_run_real.py --sim pick_cube --agent standin --lockstep --tag ... --no-video` (from the main checkout) | `agent_exit_code: -15` after 2 s, "the simulated robotd had exited before the success check" |
| `p0-standin-lockstep-2` | the same, from this branch | completes: agent exit 0, 10.0 s of agent time, verdict `{"success": false}` (the stand-in sends no robot command) |
| `p0-standin-realtime`, `p0-standin-rt-a` | without `--lockstep` (realtime) | complete: exit 0, 10.0 s each |
| `p0-standin-rt-b` | realtime, `--streams-fps 0 --streams-depth-fps 0` (no camera recording) | completes: exit 0, 10.0 s |

**Why the first one stopped.** Every process of the episode got SIGTERM at the same moment: robotd's log ends in
`robotd: signal 15`, the sandbox's bwrap exited with -15, and the launcher (which turns SIGTERM into a clean stop)
went on to write `meta.json`. robotd and the sandbox run in sessions of their own (`start_new_session=True`), so a
signal to the launcher's process group would not reach them; a kill of the whole process tree, as a tool session
does when it ends, would. No memory kill was logged (mem-guard's journal has nothing between 18:52 and the run;
the scope's memory peak was 771 MB). The same command run again completes. The sender was not identified; the
run does not reproduce the stop.

Three upstream details found on the way (not changed):
- `--seed` fails for `pick_cube`: `robotd.server` calls `task.scene(seed=0)` and the scene's lambda takes no seed
  (`TypeError: <lambda>() got an unexpected keyword argument 'seed'`, `python -m robotd.server --sim yam --scene
  pick_cube --seed 0`). Only scenes with a seed parameter take `--seed`.
- In lockstep, `scripts/run_log.py` waits its full 90 s for a tick file that never comes (`WINDOW.json`
  `complete: false`): the episode's window is converted to robot time with the wall-to-robot offset, and in lockstep
  the robot clock lags far behind the wall clock. It costs 90 s at the end of a lockstep episode, nothing else.
- The stand-in's recording probe, about 2 s into a realtime episode, fails: `robot.recording.Recording().frame_at`
  runs ffmpeg on `top.mp4` while that file is still its 758-byte header (no fragment yet), and ffmpeg exits 183.

## Real time

Realtime simulation paces each 4 ms tick to the wall clock (`MujocoYamBackend._pace`). robotd writes
`robotd-sim/timing.json` at shutdown (`robotd/server.py` `Driver.close`): ticks, late ticks (a tick whose physics
ended after its deadline), the largest lateness, resyncs (a tick more than 100 ms late: the clock is reset, the world
falls behind) and physics time per tick. `scripts/host/rt_load.py` adds the lateness of every tick and what else ran
in robotd's process while a tick waited (`scripts/host/rt_robotd.py`).

### Phase 0 gate: continuous recording off

The configuration for comparisons until the camera process ("Recording on" below, which keeps the recording on):
`agent_run_real.py ... --streams-fps 0 --streams-depth-fps 0` (no continuous camera recording); the witness (`top` every 10 s; `front` too once the scene has it) and the agent's own grabs
stay. Three cameras: `front` is not on this branch (track C adds it). All measured under
`flock $ROBOT_HOME/sim.lock heavy ...` (`$ROBOT_HOME/tmp/p0-host/gate.sh`, `gate2.sh`), 2026-12-03 21:30–21:42; the
user journal shows no other job in `g1b`'s window.

| Run | Camera load in robotd's process | Load avg (1 min) | Late ticks | Lateness, all ticks p50 / p99 / max (ms) | Late ticks only p50 / p99 | Resyncs | robotd CPU, peak RSS |
|---|---|---|---|---|---|---|---|
| `g0-witness`, 60 s | the witness only | 0.64 → 3.08 (track A's stress tests began in its last 20 s) | 0 of 15364 (0 %) | 0 / 0 / 0 | – | 0 | 20 %, 542 MB |
| `g1b-agent033`, 120 s | the witness, and every camera in colour 0.33/s and RGB-D 0.33/s (an agent grabbing about six times as often as track A's real one below) | 0.48 → 0.57 | 260 of 30641 (0.85 %) | 0 / 0 / 15.3 (p99.9 12.1) | 5.3 / 14.7 | 0 | 22 %, 584 MB |
| `g2-agent1`, 120 s | the witness, and every camera in colour 1/s and RGB-D 1/s (a heavy agent) | 10.0 → 1.9 | 841 of 30588 (2.75 %) | 0 / 8.6 / 18.8 | 5.4 / 15.9 | 0 | 30 %, 567 MB |
| `p0-standin-gate`, the stand-in episode | the witness and the stand-in's probe | 0.4–1.9 | 9 of 3173 (0.28 %) | max 13.3 | – | 0 | 33 %, 549 MB |
| track A's `a-pi-pick-01` (a real Pi episode on DeepSeek, 113 s; not under the lock) | the witness, 10 agent grabs (8 of them `top` RGB-D) and 2 end reports | – | 20 of 30057 (0.07 %) | max 15.5 | – | 0 | – |

The rt_load runs move the left arm in 2 s moves the whole time; "agent" grabs are `r.cameras()` of all three
cameras, as a kernel action's end report (colour) and perception code (RGB-D) take them. The real Pi episode grabbed
far less than the agent loads above: about 0.1 grabs a second, mostly one camera.

**Gate figure: late ticks 0–0.85 %, resyncs 0, with the witness and an agent's grabs up to an all-camera colour and
an all-camera RGB-D grab every 3 s (`g1b`: p99 lateness 0 ms, p99.9 12.1 ms, max 15.3 ms); physics 0.10–0.14 ms per
tick; robotd 20–33 % of a core and 540–585 MB.** The real Pi episode had 0.07 %. A heavy agent (every camera in
colour and RGB-D each second) reaches 2.75 %, with p99 lateness 8.6 ms and no resync: the < 1 % holds for an
agent's ordinary grab rate, not for any rate. Every tick more than 4 ms late in `g2-agent1` waited while
robotd was grabbing frames: rendering them, encoding them or writing their PNGs (562 of 562).

A saturated host is a different matter. The first run of G1 (`g1-agent033`, kept for this) overlapped track A's CPU
stress tests (`tmp/a-stress/run.sh` twice and `rpc.sh`, not under the lock: 3–16 CPU-minutes in 19–56 s each, the
load average went to 10.9). It had 41 resyncs, a maximum lateness of 128 ms and 12.7 % late ticks, and 2495 of its
3382 ticks more than 1 ms late overlapped none of robotd's camera work. Comparison runs must not share the host
with such jobs; the lock only helps if every heavy job takes it.

### Why recording is off: late ticks by camera load

**Resyncs are 0 in every run in this subsection** (the largest lateness was 37 ms): the simulated world keeps up
with the wall clock. The late ticks are jitter: around a camera grab the loop runs up to 10–37 ms late and then
catches up with several ticks back to back. Physics is 0.12–0.16 ms per tick in every run.

Controlled runs, 60 s unless noted (`pick_cube`, the left arm moving in 2 s moves the whole time):

| Camera load in robotd's process | Load avg (1 min) | Late ticks | > 4 ms | Lateness, all ticks p50 / p99 / max (ms) | Late ticks only p50 / p99 | robotd CPU, peak RSS |
|---|---|---|---|---|---|---|
| none (`rt-off`) | 0.05 → 0.09 | 0 of 15350 (0 %) | 0 | 0 / 0 / 0 | – | 18 %, 522 MB |
| none, 30 s (`m-off`) | 1.16 → 0.84 | 3 of 8046 (0.04 %) | 0 | 0 / 0 / 0.4 | 0.4 / 0.4 | 18 %, 522 MB |
| the episode's recording: 3 cameras, colour 6/s + RGB-D 3/s (`m-streams`) | 0.13 → 1.16 | 1572 of 15365 (10.2 %) | 903 | 0 / 13.3 / 22.6 | 4.8 / 16.7 | 64 %, 566 MB |
| the same (`rt-on`, no trace) | 0.25 → 0.22 | 1555 of 15363 (10.1 %) | – | max 22.4 | – | 65 %, 568 MB |
| the same (`b-streams`) | 3.20 → 2.06 | 1660 of 15377 (10.8 %) | 983 | 0 / 14.2 / 25.4 | 5.1 / 19.1 | 65 %, 579 MB |
| the same (`r3-streams`) | 1.61 → 4.03 | 1939 of 15379 (12.6 %) | 1293 | 0 / 19.5 / 37.0 | 6.5 / 25.9 | 66 %, 554 MB |
| the same, the recorder writing no frame PNGs (`r3-streams-nopng`, a diagnostic) | 4.03 → 1.98 | 1659 of 15382 (10.8 %) | 1005 | 0 / 13.2 / 30.6 | 5.2 / 18.0 | 47 %, 543 MB |
| 1 camera (`top`), colour 6/s + RGB-D 3/s, 45 s (`m-c1`) | 0.78 → 0.53 | 161 of 12119 (1.33 %) | 13 | 0 / 0.8 / 9.5 | 1.7 / 6.2 | 37 %, 544 MB |
| 2 cameras, the same rates, 45 s (`m-c2`) | 0.56 → 0.32 | 532 of 12120 (4.39 %) | 233 | 0 / 6.3 / 10.5 | 3.0 / 9.3 | 50 %, 544 MB |
| 3 cameras, the same rates, 45 s (`m-c3`) | 0.37 → 4.46 | 1233 of 12119 (10.2 %) | 688 | 0 / 12.6 / 24.0 | 4.5 / 17.0 | 57 %, 564 MB |
| 3 cameras, colour 6/s only, 45 s (`m-c3rgb`) | 4.42 → 3.84 | 472 of 12078 (3.91 %) | 115 | 0 / 4.0 / 14.2 | 2.4 / 7.7 | 36 %, 534 MB |

The stand-in episode (`agent_run_real.py --sim pick_cube --agent standin --no-video`, about 15 s of robot clock):

| Recording | Load avg | Late ticks | Max lateness | Resyncs | robotd loop period p99 (worst 5 s window), max |
|---|---|---|---|---|---|
| default, `--streams-fps 6 --streams-depth-fps 3` (`p0-standin-realtime`) | 0.11–0.18 | 369 of 3844 (9.6 %) | 22.2 ms | 0 | 12.7 ms, 25.8 ms |
| default (`p0-standin-rt-a`) | 1.6–2.1 | 370 of 3876 (9.5 %) | 24.6 ms | 0 | 13.3 ms, 18.8 ms |
| none, `--streams-fps 0 --streams-depth-fps 0` (`p0-standin-rt-b`) | 0.7–1.6 | 11 of 3143 (0.35 %) | 17.8 ms | 0 | 5.4 ms, 13.9 ms |

Without the recording the episode still grabs frames: the stand-in's probe (three grabs) and the witness (`top`
every 10 s). (b)'s 11 late ticks were not traced to either.

**What makes the ticks late.**
- Not the host: with no camera load, 0–0.04 % at load averages up to 1.2; with the recording, 10.1 % at a load
  average of 0.2 and 10.8–12.6 % at 2–4. Other processes add a little; they are not the cause.
- Not the physics: 0.12–0.16 ms of the 4 ms tick.
- The camera work inside robotd's process, which shares the interpreter (GIL) with the 250 Hz control thread: the
  render on the EGL thread, the reply's JSON/base64 encoding (the raw arrays: 3.7 MB for three colour frames, 8.6 MB
  with depth; p50 9–10 ms, p90 20–24 ms) and the recorder's PNG of every grabbed frame (36 a second at the default
  rates, p50 5 ms each). In `r3-streams`, 1735 of the 1766 ticks more than 1 ms late, and all 1293 more than 4 ms
  late, waited while at least one of the three ran. They run on different threads and overlap, so overlap alone
  does not split the blame: the ticks more than 10 ms late had on average 74 % of their wait covered by a render,
  73 % by a reply encoding and 42 % by a PNG write. robotd's own loop statistics show the control thread blocked
  inside its own Python work, not on the driver lock (a 25.8 ms period: 17.2 ms in the tick's `measure` phase, 0 ms
  lock wait).
- Without the frame PNGs (a diagnostic): p99 lateness 19.5 → 13.2 ms, ticks more than 10 ms late 682 → 366, but
  late ticks only 12.6 → 10.8 %. The render and the reply encoding are most of it.
- Depth: 3 cameras at colour 6/s only, 3.9 %; with RGB-D 3/s on top, 10.2 %.

**Per camera.** At the recording's rates, late ticks go 1.3 % → 4.4 % → 10.2 % for 1 → 2 → 3 cameras, about N²:
each grab renders and encodes every camera back to back, so a longer stretch without the control thread makes more
consecutive ticks late. Each camera adds about 6 ms of render per colour grab and 8–10 ms per RGB-D grab, and
1.2 MB (colour) or 2.9 MB (colour and depth) to the reply. Track C's fourth camera (`front`) at the same rates is
not measured. If the N² trend holds, expect 16–20 % late ticks and a maximum of 30–45 ms with the recording on,
still far from the 100 ms resync. Once `front` exists, measure the gate again with four cameras (the `g0` and `g1b`
commands below, `--cams` with `front` added; the witness grabs `top` and `front` by itself), and the recording with
`--streams`.

**Against the Phase 0 exit criterion** (late ticks < 1 %, no resyncs): with the continuous recording on, late
ticks are 9.5–12.6 %, with no resyncs. That is why comparisons run with it off (the gate figure above). Recording
could come back from outside robotd's process, or by re-rendering from robotd's tick files after the episode
(`scripts/render_run.py` does that for its replay video); neither is done here. The camera process ("Recording on"
below) takes it out of robotd's process.

Commands:

```bash
heavy python scripts/host/rt_load.py OUT --seconds 60 --witness-s 10          # the gate: the witness ...
heavy python scripts/host/rt_load.py OUT --seconds 120 --witness-s 10 --cams top,left_wrist,right_wrist \
    --fps 0.33 --depth-fps 0.33                                               # ... and an agent's grabs
heavy python scripts/host/rt_load.py OUT --seconds 60                         # none
heavy python scripts/host/rt_load.py OUT --seconds 60 --streams               # the episode's recording
heavy python scripts/host/rt_load.py OUT --seconds 60 --streams --skip-png    # ... without the frame PNGs
heavy python scripts/host/rt_load.py OUT --seconds 45 --cams top,left_wrist   # N cameras, 6/s + RGB-D 3/s
heavy python scripts/host/rt_load.py OUT --seconds 45 --cams top,left_wrist,right_wrist --depth-fps 0
# the stand-in episode with its process tree's memory and CPU (scripts/host/procmon.py, in the same scope)
heavy bash -c 'python scripts/agent_run_real.py --sim pick_cube --agent standin --no-video --tag T & \
  python scripts/host/procmon.py $! T.procmon.jsonl 0.5 > T.procmon.json; wait'
# ... and with --streams-fps 0 --streams-depth-fps 0; RUN/robotd-sim/timing.json has the late ticks
# every simulator run: flock $ROBOT_HOME/sim.lock heavy ...
```

The episode runs also polled robotd's `health` every 2 s for its loop statistics (5 s windows).

### Recording on: the cameras in a process of their own (camerad)

Branch `sim-camerad`: the simulated station renders in a camera process of its own, as upstream's `camerad` serves
the real cell's cameras. robotd is started with `--cameras ADDR --control-addr CTL` and names camerad in its
description, so `r.cameras()`, the recordings, the witness, the timelapse and `robot.recording` fetch from camerad;
`python -m robotd.camerad --sim --state CTL` builds the same scene with its own MuJoCo model and EGL context and, at
each grab, reads the robot clock and the whole configuration (`camera_state`: every `qpos`, mocap bodies if any) from
robotd's control socket, poses its model and renders with the backend's own code. robotd renders, encodes and
writes no frame; what it does per grab is answer `camera_state` (median 7 µs under the physics lock, about 13 a
second at these rates). `agent_run_real.py --sim` starts it by default (`--no-sim-camerad`: robotd renders, as
before).

Measured 2026-12-03 23:45–23:53 under `flock $ROBOT_HOME/sim.lock heavy` (the lock held by this batch throughout; load
average 1.6–3.5 from other sessions), 60 s each: `stack_bowls` seed 0, four cameras (`front` included), the episode's
camera load: the recording at its defaults (every camera's colour 6/s and RGB-D 3/s), the witness (`top` and
`front` every 10 s), the timelapse (`top` and `front` every 0.5 s) and an agent's look every 5 s (every camera,
RGB-D, timed). "Moving": both arms in 2 s moves the whole time. Late ticks and lateness from `rt_robotd.py`'s trace;
resyncs from `timing.json`; CPU and peak RSS over the window; GPU memory the largest `nvidia-smi` sample.

| Run | Rendered by | Arms | Late ticks | Lateness, all ticks p50 / p99 / max (ms) | Late ticks only p50 / p99 (ms) | Resyncs | robotd CPU, peak RSS | camerad CPU, peak RSS | GPU memory | A look (4 RGB-D): latency p50 / max | Frame age at delivery p50 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `rd-idle` | robotd | idle | 2553 of 15044 (16.97 %) | 0 / 20.7 / 31.1 | 7.4 / 23.4 | 0 | 98.5 %, 632 MB | – | robotd 176 MiB | 113 / 159 ms | 108 / 124 ms |
| `cd-idle` | camerad | idle | 6 of 15044 (0.04 %) | 0 / 0 / 1.7 | 0.6 / 1.7 | 0 | 16.4 %, 472 MB | 52.3 %, 533 MB | robotd 0, camerad 176 MiB | 99 / 168 ms | 96 / 128 ms |
| `cd-idle-2` | camerad | idle | 4 of 15076 (0.03 %) | 0 / 0 / 2.1 | 2.0 / 2.1 | 0 | 16.6 %, 480 MB | 52.1 %, 526 MB | robotd 0, camerad 176 MiB | 118 / 174 ms | 108 / 128 ms |
| `rd-move` | robotd | moving | 2831 of 15725 (18.00 %) | 0 / 22.3 / 35.4 | 8.2 / 26.9 | 0 | 99.1 %, 642 MB | – | robotd 176 MiB | 98 / 155 ms | 96 / 116 ms |
| `cd-move` | camerad | moving | 0 of 15733 (0 %) | 0 / 0 / 0 | – | 0 | 18.2 %, 461 MB | 52.7 %, 524 MB | robotd 0, camerad 176 MiB | 103 / 164 ms | 104 / 132 ms |
| `cd-move-2` | camerad | moving | 3 of 15742 (0.02 %) | 0 / 0 / 1.4 | 0.7 / 1.4 | 0 | 18.3 %, 475 MB | 51.8 %, 557 MB | robotd 0, camerad 176 MiB | 110 / 143 ms | 104 / 112 ms |
| `off-idle` (reference: no camera load) | – | idle | 0 of 15013 (0 %) | 0 / 0 / 0 | – | 0 | 17.7 %, 477 MB | 0 %, 409 MB (idle) | robotd 0, camerad 176 MiB | – | – |

**Goal met: with continuous video on, late ticks 0–0.04 % (at most 6 ticks a minute, none more than 2.1 ms late)
and no resyncs, against 17.0–18.0 % (up to 35 ms late) when robotd renders.** The recordings kept their rates in
every run (360 colour frames per camera and 180 RGB-D grabs in 60 s). robotd's CPU falls from a whole core
(98.5–99.1 %) to 16–18 %, about what it spends with no camera load at all (17.7 %); camerad takes about half a core
(52 %) and the 176 MiB EGL context robotd no longer has. robotd's peak RSS falls by 150–180 MB; camerad's is 520–560 MB. The robotd-rendered figures (17.0 % idle, 18.0 % moving) agree with track C's
unlocked `on-4` (17.8 %, `tmp/c-bowls/rt/`).

A look and the age of its frames are the same either way: a grab of all four cameras with depth takes about 100 ms
(p50 98–118 ms, max 143–174 ms) and its frames are about 100 ms old when `r.cameras()` returns (the robot time then,
from a `ping` plus the 4 ms the physics runs ahead of the control tick, minus the frames' `t`; 4 ms resolution).
On the wall clock camerad reads the state just before it renders, so the age is the grab itself. With nothing
else grabbing (one process, 20 grabs, medians; `breakdown.py` in `$ROBOT_HOME/tmp/cam/`), four cameras with
depth take 9.0 ms to render, 25.0 ms to encode (`robot.rpc.dumps`, 12.4 MB) and 15.3 ms for the client to decode;
in colour only 4.0, 10.5 and 6.6 ms (5.3 MB). That is about 50 of the 100 ms; the rest, not traced, is the 12 MB
transfer and the look waiting in camerad for its one render thread and its interpreter, which the recording's
grabs (about 13 a second) share.

Where camerad's frames differ from robotd's own: depth, K, T and `t` are equal; colour is within the renderer's own
repeatability (robotd rendering one state twice in one EGL context differs in up to 18 pixels by 1 of 255; camerad
against robotd for the same state, the same: `tests/test_sim_camerad.py`). robotd's own render of its live state
shows the body positions the last 2 ms physics step began with (MuJoCo computes positions before it integrates);
camerad computes them from the state's `qpos`, so its frame is up to one physics step newer for the same `t`.

The stand-in episode with camerad (`agent_run_real.py --sim stack_bowls --seed 0 --agent standin`, `cam-standin-01`,
the default recording and the timelapse on): 2 late ticks of 3968 (max 1.6 ms), no resync; the agent's grabs, its
pause's four cameras, the recording, the witness and the timelapse all came from camerad; inside the sandbox
`camera_state` and `camera_scene` were refused on the robot socket and on the camera socket, and `meta.json`
records `camera_state_served: false`.

Commands (`$ROBOT_HOME/tmp/cam/rt/`, each under `flock $ROBOT_HOME/sim.lock heavy`):

```bash
LOAD="--scene stack_bowls --seed 0 --seconds 60 --streams --fps 6 --depth-fps 3 --witness-s 10 --timelapse-s 0.5 --look-s 5"
python scripts/host/rt_load.py rd-idle $LOAD --idle               # robotd renders
python scripts/host/rt_load.py rd-move $LOAD --both
python scripts/host/rt_load.py cd-idle $LOAD --camerad --idle     # camerad renders
python scripts/host/rt_load.py cd-move $LOAD --camerad --both
python scripts/host/rt_load.py off-idle --scene stack_bowls --seed 0 --seconds 60 --camerad --idle
```

## Memory and CPU of one lane

One lane = one robotd + kernel + agent (spec 5). Peak RSS (`VmHWM`) and mean CPU of each process, realtime. With
the continuous recording off (the gate configuration): `g0-witness`, `g2-agent1` and `p0-standin-gate`; with it
on: `p0-standin-realtime` and `p0-standin-rt-a`. The kernel from `d-standin-queue-02` (six kernel actions with their
end reports).

| Process | Peak RSS | CPU (one core = 100 %) |
|---|---|---|
| robotd (simulated, realtime), recording off | 542–567 MB | 20–33 % |
| robotd, the default recording on (3 cameras) | 585–587 MB | 64–67 % |
| robotd, the recording on (4 cameras), camerad rendering (`cd-*` runs, "Recording on") | 461–480 MB | 16–18 % |
| camerad (simulated, the same runs: recording, witness, timelapse, a look every 5 s) | 524–557 MB, 176 MiB GPU | 52 % |
| `agent_run_real.py` (the launcher, its proxies, the witness) | 166 MB | 3 % (20 % with the recording on) |
| `record_episode.py --streams` + 3 ffmpeg (recording on only) | 116 MB + 3 × 31 MB | 14–17 % + 3 × 3.5 % |
| `robot.kernel` (the resident kernel) | 219 MB | 14 % while acting |
| Pi in RPC mode, idle (no session, no model call; `/usr/bin/time -v`) | 140 MB | – |
| the agent's own programs (`python -m robot run ...`) | 18–45 MB each | – |
| whole episode, the systemd scope's `memory.peak` (`p0-standin-realtime`, recording on, no video) | 738 MB | – |

Not measured: Pi with a real session (it grows with the context and the images), the video recorder (`--no-video`
was used throughout), the agent's perception code. The sandbox caps the agent at 4 GB (3 GB per process).

## Lanes

For the gate configuration (continuous recording off):

| Resource | Per lane | Host | Lanes |
|---|---|---|---|
| Memory | ~1.1 GB measured (robotd 0.55 + launcher 0.17 + kernel 0.22 + Pi idle 0.14), plus Pi's session and the agent's programs (0.1–0.5 GB typical; capped at 4 GB) | 5.5–8.5 GiB available while the other sessions run, swap 2–4 GiB used; `heavy` caps a scope at 9 GB | 3–4; 2 while the host is shared as now; 1 if an agent's programs approach the cap |
| CPU | ~0.5 core (robotd 0.2–0.33, kernel 0.15, launcher 0.03), Pi unmeasured | 20 threads; load average 0.1–4 from other sessions, 10 during track A's stress tests | not the limit while the host is otherwise quiet |
| GPU | 169 MiB per robotd EGL context (176 MiB in camerad's, robotd none, with the camera process) | 8 GiB, 0.6–0.9 GiB in use | not the limit |
| Disk | ~12 MB per minute (track A's `a-pi-pick-01`: 23 MB for a 2 min episode; robotd's ticks and the agent's grabs) | 46 GB free | not the limit (~60 h of lane time) |

So **2 lanes** while the host is shared as it is today, **3** if the other sessions are stopped. Memory is what
limits it. With the continuous recording on, a lane costs ~1.3 GB and ~1.3 cores and writes ~105 MB per minute
(robotd's frames 67 MB, ticks 7 MB, the camera streams 31 MB; `m-streams`), which would make the disk the second
limit (~7 hours of lane time).

Not measured: two lanes at once. Each robotd is its own process with its own interpreter, so a second lane's
camera work cannot block the first's control thread through the GIL; the lanes share the CPU and the GPU. A lane
needs about half a core, so CPU contention between lanes should be small. A host whose CPUs are saturated by other
jobs is not: `g1-agent033` above fell behind (41 resyncs). Check it when two lanes first run together.
