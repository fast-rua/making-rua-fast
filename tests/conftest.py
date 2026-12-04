import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MUJOCO_GL", "egl")


def _planner_package():
    """The agent's planner package as the sandbox has it: this repository's adapters (planner/) with ORA's own files
    from $ORA_PLANNER beside them, hash-checked (scripts/planner_service.py assemble), first on sys.path for the tests
    that import it. None without an ORA checkout for the planner: those tests skip."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    try:
        import planner_service
        dest = planner_service.assemble(tempfile.mkdtemp(prefix="planner-package-"))
    except Exception:                                    # noqa: BLE001 -- no checkout, another commit, no git
        return None
    sys.path.insert(0, dest)
    import planner                                       # cached now: a test that puts the repository first on
    import planner.timing                                # sys.path later still gets this package
    import planner.transport
    return dest


PLANNER_PACKAGE = _planner_package()


def pytest_configure(config):
    config.addinivalue_line("markers", "live: on the GPU with ORA's planner service (tests/test_planner_live.py); "
                                       "run under the host's simulation lock")
