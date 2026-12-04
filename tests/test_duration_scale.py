from types import SimpleNamespace

from robotd.core.controller import Controller


def test_duration_scale():
    c = SimpleNamespace(desc={"duration_scale": 0.7})
    assert abs(Controller._dur(c, 2.0) - 1.4) < 1e-9
    assert Controller._dur(c, None) is None
    assert Controller._dur(c, 0.1) == 0.2                    # never under 0.2 s
    assert Controller._dur(SimpleNamespace(desc={}), 3.0) == 3.0
