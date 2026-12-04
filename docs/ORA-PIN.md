# ORA as a pinned library

The `stack_bowls` task (docs/SPEC.md, 3.4) took its bowls, their seeded start places and its scoring from ORA's
YAM physics cell. Since 2026-12-04 it no longer reads the pin: they are this repository's own copy of ORA's at the pin
(`tasks/stack_bowls_ora.py`), and `tests/test_stack_bowls.py` compares the copy and the ports below with fixtures ORA
wrote at the pin (`tests/data/stack_bowls/`), not with a checkout. What this page says about the task's imports and its
check is how it stood before. This page says which ORA, how it is installed, what is imported from it, what is ported
from it, and how the ported bowls collide here.

## The pin

ORA (`freemty/ora-dev`) at `ad39f728e9a115f4816f291d2416a262864e770a` (origin/main, "Merge pull request #356").
`tasks/ora_pin.py` holds it as `PIN`. Moving the pin is a commit of its own, with the reason; then run
`tests/test_stack_bowls.py`, which compares everything ported or copied below with the pinned ORA.

## Installing it

A checkout of ORA at the pin, outside anything the agent's sandbox mounts, named by `ORA_PIN` (default
`$ROBOT_HOME/ora-pin`):

```bash
git -C <an ORA checkout> worktree add --detach $ROBOT_HOME/ora-pin ad39f728e   # or clone and check out the pin
export ORA_PIN=$ROBOT_HOME/ora-pin                                             # in env.sh
```

It is **not** installed into the robot venv. The agent's sandbox mounts that venv read-only, and with it every
directory the venv's `.pth` files and editable-install finders name (`scripts/agent_run.py`, `library_paths`). An
editable install (`uv pip install --no-deps -e`) would therefore mount the ORA checkout into the sandbox, and a regular
install would copy `ora` into the venv's site-packages: either way the agent could import ORA's scoring.

Instead `tasks/ora_pin.load()` appends the checkout to `sys.path` of the process that asks for it (robotd building
the `stack_bowls` scene or running its check; a test). It refuses a checkout that is not at the pin or that has
changes to tracked files. No other task touches ORA, so robotd for any other scene needs no ORA checkout.
`test_the_agent_sandbox_cannot_import_ora` checks that no path the sandbox mounts holds the checkout and that the
venv's own Python cannot import `ora`.

## An interpreter for the vision proxy

`--vision` (docs/VISION.md) runs `scripts/vision_proxy.py` outside the sandbox. It imports the pinned ORA's service
clients and leaf code (the same `load()`), and they need httpx, which the robot venv does not have and should not get
(the sandbox mounts that venv). So the proxy runs under an interpreter of its own, named by `ORA_PYTHON`; there is no
default, and `--vision` refuses to start without one. Do not point it at another ORA checkout's venv: that venv
follows that checkout's lock, and its editable install of `ora` names that checkout (the proxy refuses an `ora` that is
not the pin's, but every other package would still be that checkout's).

Make a dedicated venv, outside anything the sandbox mounts, with Python 3.11 and the packages the proxy imports at the
versions the pin's `uv.lock` holds:

```bash
uv venv --python 3.11 $ROBOT_HOME/vision-venv
uv pip install --python $ROBOT_HOME/vision-venv/bin/python \
    httpx==0.28.1 numpy==1.26.4 pillow==12.3.0 scipy==1.17.1 opencv-python-headless==4.11.0.86
export ORA_PYTHON=$ROBOT_HOME/vision-venv/bin/python                 # in env.sh
```

ORA itself is not installed into it: the proxy puts the pin on `sys.path` with `load()`. Moving the pin is the time to
compare these versions with the pin's `uv.lock` again (`grep -A1 'name = "httpx"' $ORA_PIN/uv.lock`, and so on). The
list is what the proxy imports, measured by running it (`sys.modules` after a ground, a segment and a grasps call):
httpx and its dependencies, numpy, pillow, scipy and OpenCV.

## What is imported

Only ORA's pure modules, in robotd's process (the evaluator and the scene builder), never in the sandbox:

| Module | Used for |
|---|---|
| `ora.environment.backends.yam.scenes` | the `stack_bowls` preset (bowl entries, task facts) and its seeded sampler, `build` |
| `.scenes.checks` | `check` (the parts behind ORA's "6/6") and `things` |
| `.scenes.rubrics` | `stack_bowls`, RoboCurve's level |
| `.scene_objects` | `start_quat_xyzw` (and, through `checks`, the outline and nesting step) |
| `.scene_look` | `MATERIALS`: the bowls' colours |
| `ora.environment.controllers.yam_station` | the station's constants, through the modules above |

Through `controllers/__init__.py` these also load `ora.contracts.*` and `controllers.motion_transaction`,
`plan_validation` and `hybrid_motion`. Measured in the robot venv (Python 3.11, numpy 2.4): they load nothing outside
the standard library but numpy, and no MuJoCo.

## What is ported or copied

Copied into this repository, each compared with the pin by a test:

- **The vessel builder**, `robotd/robots/yam_station/vessel.py`: ORA's `_vessel`, `_lathe`, `_turned_volume`,
  `_capsule_ring` and `nesting_step_m` with their constants (`WALL_WEDGES` = 20, `SECTORS_SEEN` = 48,
  `WALL_ABOVE_BASE_M`, `VESSEL_FRICTION` = 0.5, hidden group 3). A bowl is a seen-only lathed mesh, a floor disc and
  20 convex wall wedges, each part weighing its share of the bowl's mass as ORA gives it.
  `test_the_vessel_port_builds_oras_parts` compares every part (kind, size, place, turn, mesh points and faces,
  mass share, friction, wall flag) with ORA's `scene_objects.parts` for a bowl, a bowl upside down and two cups. The
  one change is the walls' contact type (below). To carry it, `scene.Part` and `scene.Obj` gained `mesh`,
  `contype`, `conaffinity` and `group`.
- **The front camera**, `scene.FIXED_CAMERAS["front"]`: ORA's physics cell's `front` (`sim_cell.DEFAULT_WORLD`), at
  its 42 degree vertical field of view and 848 x 480 image (`scene.SIM_FOVY_DEG["fixed"]`, `SIM_IMAGE_SIZE`), so its K
  is ORA's `camera_intrinsic(42, 848, 480)`. The other three cameras stay 640 x 480; one renderer serves all four, each
  rendering into a window of its own size.
- **ORA's table top**, `tasks/stack_bowls.ORA_TABLE_TOP_Z_M` = -0.093, and **the instruction**, ORA's preset's
  sentence followed by this repository's "Then call r.finish() with a short summary."

## Frames

ORA's `yam_station_world` and this station's world share the origin midway between the arm bases, +x forward, +z up.
They differ in the table: ORA's physics cell has its top 93 mm below the bases, this station has it on them
(`SceneConfig.table_top_z` = 0). `stack_bowls` lays the scene with ORA's sampler on ORA's table and raises every place
by 93 mm, so each bowl stands where ORA's does on the table (x and y unchanged). The front camera is raised by the same
93 mm, so it sees the table and the bowls as ORA's does; relative to the arm bases it is 93 mm higher than ORA's.

## Collision bits

MuJoCo collides two geoms when `(contype1 & conaffinity2) || (contype2 & conaffinity1)`. ORA gives a wall wedge
`contype, conaffinity = 2, 1`: it meets what has bit 1 and offers bit 2, "which nothing takes". Here bit 2 is taken:
it is the cloth's. The cloth is `2, 2`, the cloth pads `0, 2`, the gripper housing boxes `2, 2`, and `build_spec` adds
bit 2 to the conaffinity of the table, the floor and every object geom (and bit 4 for ropes when a scene has one). On
ORA's bits a wall would become `2, 3` and meet every other wall and the cloth pads. So the walls here are `8, 1`:
bit 8 is one no geom offers. After `build_spec` they are `8, 3` (`8, 7` with a rope), and the seen mesh stays `0, 0`
(the object bit loops now skip geoms that touch nothing).

| Geom (contype, conaffinity as compiled) | A wall `8, 3` meets it | As ORA's cell / any object here |
|---|---|---|
| another bowl's wall wedge `8, 3` | no | ORA: walls never meet |
| a bowl's floor disc, every other object `1, 3` | yes | yes |
| table, floor `1, 3` | yes | yes |
| arm bases and links, camera bodies (i2rt's meshes) `1, 1` | yes | yes |
| finger pads `<arm>_tip_<side>_pad<k>` `1, 1` (`1, 5` with a rope) | yes | yes |
| fingertip meshes `0, 0` | no | nothing meets them |
| cloth pads `<arm>_tip_<side>_cloth` `0, 2` | no | no rigid object meets them |
| gripper housing boxes `<arm>_housing` `2, 2` | yes | every object here meets them (they take bit 2) |
| cloth (flex) `2, 2` | yes | yes |
| rope links `4, 4` (a scene with a rope) | yes | yes |
| a bowl's seen mesh `<bowl>_geom` `0, 0` | no | it meets nothing |

So a wall meets exactly what its bowl's floor disc meets, except other walls
(`test_collision_bits_walls_meet_all_a_rigid_object_meets_but_each_other`, with a cloth and with a rope). On ORA's own
bits here, a bowl let go 2 cm off another's middle and 1 cm above its nested place stood on that bowl's rim, wall on
wall, with wall-wall contacts in 500 of 500 ticks; on bit 8, none
(`test_on_oras_own_wall_bits_the_walls_would_meet_here`).

## Nesting, measured

`nesting_step_m` of ORA's bowl is its floor, 10 mm. Each of the six ordered pairs of the three bowls, the upper let
go 3 cm above its nested place, centred or 1 cm off the lower's middle, came to rest 9.99 mm above the lower, level
(z axis within 1e-6 of vertical), 0.00 mm or 0.99 mm off its middle, with no wall-wall contact
(`test_a_bowl_dropped_on_another_settles_at_oras_nesting_step`; the criterion is within 2 mm).

The same drops in ORA's own physics model (`physics_scene.build_physics_model` on `DEFAULT_WORLD`, ORA's YAM
interpreter, MuJoCo 3.17.0, the arms held by gravity compensation), sweeping the offset from 0 to 20 mm in 1 mm steps:
both nest at 9.99 mm from 0 to 13 mm; at 14 and 15 mm each wedges once (ORA at 14 mm, here at 15 mm: the edge of
sliding in, where a small difference decides); from 16 mm both end on the rim, tilted (at 20 mm both 19.61 mm high,
tilt 0.4347). The compiled bowls' masses, inertias, contact parameters and the solver options are identical in the two
models; only the walls' bits and the seen mesh's unused friction differ.

## The check

`tasks/stack_bowls.check` runs in robotd's evaluator. It builds ORA's `world` (the bowls' ORA entries at their start
places, the table top, the arms' start as their rest) and `physics` (each bowl's pose from `backend.object_pose`,
`[x, y, z, qx, qy, qz, qw]`), and calls `checks.check` with each arm's start and current joints, then
`rubrics.stack_bowls`. `verdict.json` gets `success` (all six parts hold), `held` and `measured`, ORA's `parts`
(`one_stack`, `centred`, `rise`, `upright`, `base_flat`, `arms_back`, each with its value), the `rubric` (level,
condition, detail, values), the bowls' `poses` and the `ora` pin. A stack built by hand reads 6/6 and level 1.0; the
bowls untouched read 3/6 (`upright`, `base_flat` and `arms_back` hold) and level 0.0.

## The planner's ORA (Phase 3b, `--planner`)

`ora planner serve`, the planner worker's raw engine command (`ora/environment/planners/curobo_v2/engine_calls.py`)
and the agent's cuRobo client exist on ORA's branch `yuanbo/end-correction-D-keep`, not at the evaluator's pin above.
The planner therefore has a pin of its own, `scripts/planner_service.py` `PIN` = `09cb6a24fac1df99e6bdff0c67d5384c5ca3e9c0`
(the branch's head on 2026-12-03), a separate checkout named by `ORA_PLANNER` (default `$ROBOT_HOME/ora-planner`), made
without touching any other checkout:

```bash
git clone --depth 1 --branch yuanbo/end-correction-D-keep file://<an ORA checkout> $ROBOT_HOME/ora-planner
git -C $ROBOT_HOME/ora-planner checkout --detach 09cb6a24fac1df99e6bdff0c67d5384c5ca3e9c0
export ORA_PLANNER=$ROBOT_HOME/ora-planner CUROBO_V2_PYTHON=<cuRobo V2 venv>/bin/python CUROBO_V2_ROOT=<cuRobo V2 at d17b54ce>
```

`planner_service.check()` refuses a checkout at another commit or with changed tracked files. The service (host and
worker) runs under `CUROBO_V2_PYTHON` with the checkout on its `PYTHONPATH`, outside the sandbox; nothing of it is on a
path the sandbox mounts (`tests/test_planner_launcher.py`).

**What runs unchanged, and how it gets there.** ORA's service, worker and engine run as processes from the checkout.
ORA's files of the agent's package are not copied into this repository: `scripts/planner_service.py` `ORA_FILES` lists
each (`curobo_client.py`; `typed/open_timing.py`, `timing.py`, `errors.py`, `motion.py`, `wire.py`) with its sha256 at
the pin, and at launch each is bound read-only from `$ORA_PLANNER` to its place in the sandbox
(`/opt/robot-api/planner/...`, over an empty placeholder in the run's copy of the agent code) after its hash is
checked; `meta.json` `planner.ora_files` records the list. Outside the sandbox `planner_service.assemble` puts the same
package together (the tests use it: `tests/conftest.py`).

**The adapters (the fork's own code).** `planner/transport.py` (HTTP over the Unix socket, given to the client through
its `TRANSPORT` hook); `planner/__init__.py` (`connect`, `joints`, `TCP_TO_PLANNER`); `planner/timing.py` (this
station's facts and the planner's FK handed to ORA's `open_timing.time_path`, its answer as `knots` and `times` for
`r.move`); `planner/ora_typed/__init__.py` and `results.py` (a stand-in for ORA's `results.Record`, which `timing.py`
subclasses and which would pull in ORA's whole sandbox library); `scripts/planner_service.py` (the service, the robot
file, the binds, the proxy and its log).

**Timing facts, against ORA's own spec for its YAM** (`ora/agent/code_mode/robot_spec.py`, `ora/contracts/yam_station.py`):
ORA times the YAM at 0.02 s a row (`CONTROL_PERIOD_S`), with one joint speed ceiling for every joint (0.6 rad/s,
`MAX_JOINT_SPEED_RAD_S`; `Facts` holds one number), an acceleration ceiling of that speed over `TIMING_RAMP_S` (0.25 s:
2.4 rad/s2) and no jerk stated (`UNSTATED_JERK_RAD_S3`), and `unwind_check` on by default everywhere it times
(`open_timing.retime`, `typed/timing.retime`, the host's `primitives.retime`). `planner/timing.py` does the same with
this station's numbers: 0.02 s, the slowest arm joint's `velocity_limit` (3 rad/s; per-joint ceilings do not fit ORA's
`Facts` without changing ORA's code), that over 0.25 s (12 rad/s2; this driver's own joint moves ramp alike, 4 x vmax),
no jerk, `unwind_check=True`. The acceleration ceiling was missing until 2026-12-04.

**Held spheres.** ORA's tutorial (`primitives-v1/02_curobo_world.py` `held_spheres`) gives a load's spheres in the tool
frame. The engine takes them in the held link's frame (`attachment_manager.update`, as `curobo_client.py` says), and
on the YAM the held link `attached_object` is fixed to `left_gripper`, 144.65 mm behind the TCP: a sphere given at the
origin lands there (`tests/test_planner_live.py`, measured -0.14465 m along the approach). ORA's tutorial spheres
would hang 14.5 cm behind the jaw on the YAM. `02_curobo_world.py` here carries them from the TCP into the held link's
frame (the URDF's `<arm>_tcp_joint`); a 2 cm block at the contact centre is then centred on the TCP (0.0 mm).

**The tutorial and the policy text.** The examples began as ORA's background tutorial set (primitives-v1's 01, 02,
04 with primitives-v1-background's 00, 03, 05, verbatim in commit `8daa238`), and `docs/PLANNER.md` as ORA's
`code-mode-tutorial-v2.md` and `code-mode-background-primitives-v1.md` (verbatim there too); `git diff 8daa238 --
planner/examples docs/PLANNER.md` shows every change. The files the agent sees carry no notes on them; these are:

- *All files.* ORA's typed `robot` package is module-level (`robot.spec()`, `robot.joint_state(arm)`,
  `robot.current().pose(arm)`, `robot.Pose`); here every function that reads the robot takes `r` (a kernel call
  closes the connections it opens), poses are 4 x 4 TCP matrices, and the facts come from `r.description` and the
  planner. The files run in the kernel, in order, and share its namespace (ORA's are not importable).
- *01.* `PLANNER` kept in the kernel; `LIMITS` from the planner (ORA: `spec.joint_limits_rad`); `CONTACT_M` = 0, the
  TCP is the pads' centre (ORA: the descriptor's `contact_center_distance_m`); new `joint_state`, `from_axes` (ORA:
  `robot.Pose.from_axes`; approach = TCP z, jaw line = TCP y), `tcp_world` (FK to world TCP poses); `goal` turns by
  `TCP_TO_PLANNER`; `free_path` and `straight_path` take a start row (where the queue leaves the arm).
- *02.* Depth from a `r.cameras()` frame (`frame.points`) where ORA takes a camera name (`robot.depth`,
  `robot.calibration`); the cup's mask from the caller (ORA: `robot.vision.ground`); `SUPPORT_TOLERANCE_M` = 0.01, ORA's
  `robot.checks` value; `PAD_INTERVAL_M` this gripper's (ORA: the descriptor); `thin_object_claim` without ORA's own
  world (`robot.world.edit`); held spheres carried into the held link's frame (above); `hold` locks
  `left_joint7/8` at half the measured opening (ORA: `spec.finger_joints_at`); new `world_from_depth` (every fixed
  camera in one grid, kept as `WORLD`) and `for_arm` (the grid moved to the other arm's base).
- *03.* ORA's `follow_joint_trajectory` queue becomes `kernel.queue` of an action running `r.move(knots, times=)`; no
  budget; ORA's `robot.checks` screen becomes an optional `check=True` with cuRobo's own checker; `arrived` reports the
  miss instead of judging it.
- *04.* The planner and IK sections are ORA's; the checks, the re-check, the receipts and the jaw sections name the
  driver's refusal, `Result.reason`/`.empty` and the queue instead of ORA's host.
- *05.* Rewritten (2026-12-04): ORA's three scripts (open, hover and descend queued as separate motions; stop after
  the close for its report; a 1 cm tolerance that raises) become one action that plans and retimes the approach,
  descends a guarded line (`until=` force or deflection), closes and decides in code (lift and hold, or open and back
  off), with the place queued behind it, checked from `kernel.planned_end()` (`after=`).
- *00.* Rewritten as an index of what each file shows, the frames, units and facts of this station.

Dropped from ORA's text, as rules of ORA's synchronous code mode that do not hold here (the driver checks every move
on every tick; the planner is optional; the kernel, the queue and the pushes decide the pace):

- "A move is plan, check, time, queue, verify" and the five required steps; "Execute only a path you retimed and
  checked"; "always `retime`"; the re-check described as a safety net behind checks the agent must run;
- the screen of every path before it runs and any dry run;
- "05 is the way to move here" / "build your own moves on it", "plan the next segment ... in the same script, then end
  your turn", "do not sleep or poll", and 05's split into separate scripts around each report;
- "Begin each turn with `Plan:`", the `BEFORE ACTUAL`/`AFTER ACTUAL` comparison, `robot.handoff` rules, the allowances
  (`budget`, `script_query_limit`), "pass no tolerances", "declare contact only ...", the episode's external judgment
  and `finish_episode` (this fork ends with `r.finish`).

## Context vNext in the agent's requests (Phase 3d, `--context vnext`)

`scripts/agent/pi_context_vnext.js`, the Pi extension `--context vnext` puts in `pi_context.js`'s place, imports ORA's
Context vNext from the evaluator's pin above (`$ORA_PIN`): the engine `ora-pi/src/context/vnext/fold.ts`, its timeline
model `model.ts` and ORA's Pi view `play.ts`. Node runs them as ORA's `ora-pi` does (`require` of the `.ts` files, types
stripped). Their import closure is 18 files, measured with a module load hook (`tests/test_context_vnext.py`):
`aging.ts`, `config.ts`, `core.ts`, `fold.ts`, `history.ts`, `measure.ts`, `model.ts`, `play.ts`, `receipt.ts` and `text.ts`
under `vnext/`, and `context/canonical.ts`, `continuation.ts`, `limits.ts`, `pyutil.ts`, `core/continuations.ts`,
`provider/continuation.ts`, `provider/py.ts` and `pyjson.ts`. `play.ts` takes its image size reader from ORA's
benchmark adapter `core.ts`, and `core.ts` brings in the run-history writer and the provider continuation modules; they
load and are never called. `scripts/context_vnext.py` `ORA_FILES` lists these files with `ora-pi/package.json` (it makes
Node read `.ts` as ES modules) and the scheme `ora/policy/context_schemes/vnext-keep.json`, each with its sha256 at the
pin. At launch each is checked and bound read-only at `/opt/harness/ora-vnext/<its path in ORA>`; `meta.json`
`pi.context` records them. The extension reads its configuration from the scheme's `policy.context_vnext`. The
scheme's prompt text (`vnext-keep.md`) is not used.

**Not used, and why.** ORA's play runtime (`ora-pi/src/play/`: the Supervisor's acts and turns, its observations, its
episode records) is not imported. `VNextPlayView` is used only to set up the configuration (`config.ts`, history off,
the hard input limit). Its `project` and its fold cache are not used, for three reasons. They map every custom message
to ORA's play kinds. They fold without the request's fixed bytes (system prompt and tools). They key their cache on
the copies of the session that Pi 1.3.0 makes for every request. The extension makes the same calls (`fold`,
`ingest`, `layout`, `play.ts` `toVMsg` and `render`) through its own adapter. The adapter maps this harness's messages
to the engine's kinds, passes the fixed bytes as the fold's `toolsBytes` as ORA's benchmark core does, keeps the first
copy of each message, and words a removed image as `pi_context.js` does. Folding whole exchanges into receipts
(`receipt.ts`) is the engine's and stays as it is. It happens only above 0.6 of the hard input limit (618,086 tokens
with the 1,048,576-token window), and its receipt text is ORA's.
