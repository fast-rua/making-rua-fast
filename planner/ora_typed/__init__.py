"""ORA's own retiming, bound unchanged: `open_timing.py` and the modules it imports from ORA's typed robot package
(`ora/agent/code_mode/typed/` at the planner's pin, scripts/planner_service.py PIN): `timing.py` (its paces, `Pace`,
`CAPS`, `SLOW_APPROACH_M`, `UNBOUNDED`), `errors.py`, `motion.py`, `wire.py`, each byte for byte ORA's
(tests/test_planner_library.py). `results.py` is the one file that is not ORA's (see it).

What runs here is `open_timing.time_path` with `facts=` and `fk=` given (`planner/timing.py` gives them). Its
`retime`, `curobo_fk` and `_spec` read ORA's robot spec and planner through ORA's code-mode host, which this
sandbox does not have, so they are not used.
"""
