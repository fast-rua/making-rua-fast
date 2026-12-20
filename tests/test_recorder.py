import numpy as np
import pytest

from robotd.core.recorder import load_ticks


@pytest.mark.parametrize("sparse_part", [0, 1])
def test_load_ticks_keeps_cloth_samples_across_short_parts(tmp_path, sparse_part):
    ticks = tmp_path / "ticks"
    ticks.mkdir()
    vertices = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    for part in range(2):
        columns = {"t": np.array([part])}
        if part == sparse_part:
            columns["cloth/towel"] = vertices
            columns["cloth_t/towel"] = np.array([part])
        np.savez_compressed(ticks / f"{part:05d}.npz", **columns)

    recorded = load_ticks(str(tmp_path))
    np.testing.assert_array_equal(recorded["t"], [0, 1])
    np.testing.assert_array_equal(recorded["cloth_t/towel"], [sparse_part])
    np.testing.assert_array_equal(recorded["cloth/towel"], vertices)
