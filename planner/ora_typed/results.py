"""Not ORA's file: ORA's typed `results.py` holds every result record of its robot package and imports ORA's whole
sandbox library (`ora_lib`, its frames and vision). `timing.py` (ORA's, unchanged) imports one name from it, `Record`,
the base of `timing.Trajectory`. `Trajectory` reads the robot's joint count from ORA's robot spec, which only ORA's
host serves, so it is never built here: `Record` only has to exist for that class statement."""


class Record(dict):
    """Stands in for ORA's `results.Record` in the class statement of `timing.Trajectory`; never instantiated here."""

    FIELDS: tuple = ()
    OPTIONAL: dict = {}
