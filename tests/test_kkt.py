import numpy as np
import pytest

from pigrid.data import load_samples
from pigrid.kkt import KKTSolver, compute_kkt_multipliers, dual_slices
from pigrid.system import PowerSystem


@pytest.mark.parametrize("case", [14, 39])
def test_matches_reference_implementation(case, data_dir, golden_kkt):
    system = PowerSystem.load(case, data_dir)
    samples = load_samples(case, data_dir)

    result = compute_kkt_multipliers(
        system, samples.generation[:6], samples.voltage[:6], n_workers=1
    )

    expected = golden_kkt[f"case{case}"]
    # The least-squares problem is ill-conditioned, so allow BLAS-level noise.
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-8 * np.abs(expected).max()
    )


def test_output_layout(system14, samples14):
    result = compute_kkt_multipliers(
        system14, samples14.generation[:3], samples14.voltage[:3], n_workers=1
    )
    n, g, line = system14.n_bus, system14.n_gen, system14.n_line

    assert result.shape == (3, 4 * n + 4 * g + line)
    assert [s.stop - s.start for s in dual_slices(system14)] == [
        2 * n, 2 * g, 2 * g, n, n, line,
    ]  # fmt: skip
    assert dual_slices(system14)[-1].stop == result.shape[1]


def test_solver_is_deterministic(system14, samples14):
    solver = KKTSolver(system14)
    args = (samples14.generation[0], samples14.voltage[0])
    np.testing.assert_array_equal(solver.solve(*args), solver.solve(*args))


def test_parallel_matches_serial(system14, samples14):
    generation, voltage = samples14.generation[:200], samples14.voltage[:200]
    serial = compute_kkt_multipliers(system14, generation, voltage, n_workers=1)
    parallel = compute_kkt_multipliers(system14, generation, voltage, n_workers=2)
    np.testing.assert_allclose(
        parallel, serial, rtol=0, atol=1e-8 * np.abs(serial).max()
    )
