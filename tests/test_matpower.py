import urllib.error
from unittest.mock import patch

import numpy as np
import pytest

from pigrid.matpower import (
    fetch_pglib,
    load_matpower,
    parse_matpower,
    to_power_system,
)
from pigrid.system import PowerSystem

from .conftest import FIXTURES


@pytest.fixture(scope="module")
def tiny():
    return load_matpower(FIXTURES / "tiny3.m")


@pytest.fixture(scope="module")
def converted(tiny):
    return to_power_system(tiny)


def complex_admittance_by_hand(case):
    """Bus admittance matrix of ``tiny3``, written out branch by branch."""
    ids = sorted(case.bus[:, 0].astype(int))
    pos = {b: i for i, b in enumerate(ids)}
    y = np.zeros((3, 3), dtype=complex)
    for f, t, r, x, b, *_, ratio, angle, status, _, _ in case.branch:
        if status == 0:
            continue
        i, j = pos[int(f)], pos[int(t)]
        ys = 1 / (r + 1j * x)
        tap = (ratio or 1.0) * np.exp(1j * np.deg2rad(angle))
        y[i, i] += (ys + 1j * b / 2) / abs(tap) ** 2
        y[j, j] += ys + 1j * b / 2
        y[i, j] -= ys / np.conj(tap)
        y[j, i] -= ys / tap
    for row in case.bus:
        y[pos[int(row[0])], pos[int(row[0])]] += (row[4] + 1j * row[5]) / case.base_mva
    return y


def test_parser_reads_tables_and_ignores_comments(tiny):
    assert tiny.name == "tiny3"
    assert tiny.base_mva == 100.0
    assert tiny.bus.shape == (3, 13)
    assert tiny.gen.shape == (4, 10)
    assert tiny.branch.shape == (4, 13)
    assert tiny.gencost.shape == (4, 7)


def test_parser_rejects_files_without_required_tables():
    with pytest.raises(ValueError, match="mpc.gen"):
        parse_matpower("mpc.bus = [1 3 0 0 0 0 1 1 0 1 1 1.1 0.9];")


def test_name_drops_the_pglib_prefix(tmp_path):
    path = tmp_path / "pglib_opf_case5_pjm.m"
    path.write_text((FIXTURES / "tiny3.m").read_text())
    assert load_matpower(path).name == "case5_pjm"


def test_buses_are_renumbered_and_only_active_elements_kept(converted):
    system, meta = converted

    assert system.n_bus == 3
    assert meta["bus_ids"] == [10, 20, 30]
    assert system.n_gen == 3  # the offline generator is dropped
    assert system.n_line == 3  # the out-of-service branch is dropped
    np.testing.assert_array_equal(system.gen_bus, [1, 2, 3])  # slack bus first
    np.testing.assert_array_equal(system.load_bus, [2, 3])
    assert meta["load_bus_ids"] == [20, 30]
    assert meta["reference_bus_id"] == 10


def test_limits_costs_and_nominal_load_are_in_per_unit(converted):
    system, meta = converted

    np.testing.assert_allclose(system.gen_max, [2.0, 1.0, 0.0, 1.2, 0.6, 0.3])
    np.testing.assert_allclose(system.gen_min, [0, 0, 0, -0.6, -0.3, -0.2])
    np.testing.assert_allclose(system.gen_cost, [14, 20, 0])
    np.testing.assert_allclose(system.gen_cost_quad, [0, 1.0, 0])  # c2 * baseMVA
    np.testing.assert_allclose(system.line_limit, [1.5, 1.2, 0.0])
    np.testing.assert_allclose(meta["nominal_load"], [20, 90, 5, 30])


def test_reference_bus_moves_the_angle_reference(tiny):
    system, meta = to_power_system(tiny, reference_bus=20)
    assert meta["reference_bus_id"] == 20
    assert system.gen_bus[0] == 2
    with pytest.raises(ValueError, match="no in-service generator"):
        to_power_system(tiny, reference_bus=999)


def test_real_matrices_reproduce_complex_power_flow(tiny, converted):
    """``y_bus`` / ``y_conj`` must give the same P and Q as ``V * conj(Y V)``."""
    system, _ = converted
    y = complex_admittance_by_hand(tiny)
    rng = np.random.default_rng(1)
    volt = 1 + 0.05 * rng.standard_normal(3) + 1j * 0.1 * rng.standard_normal(3)
    x = np.r_[volt.real, volt.imag]

    power = volt * np.conj(y @ volt)
    real_flow = x * (system.y_bus @ x)
    imag_flow = x * (system.y_conj @ x)
    np.testing.assert_allclose(real_flow[:3] + real_flow[3:], power.real, atol=1e-12)
    np.testing.assert_allclose(imag_flow[:3] + imag_flow[3:], power.imag, atol=1e-12)


def test_branch_matrices_give_the_series_current(tiny, converted):
    system, _ = converted
    rng = np.random.default_rng(2)
    volt = 1 + 0.05 * rng.standard_normal(3) + 1j * 0.1 * rng.standard_normal(3)
    x = np.r_[volt.real, volt.imag]

    current = system.y_branch @ (system.incidence @ x)
    z = tiny.branch[tiny.branch[:, 10] > 0]
    expected = (volt[[0, 1, 0]] - volt[[1, 2, 2]]) / (z[:, 2] + 1j * z[:, 3])
    np.testing.assert_allclose(current[:3] + 1j * current[3:], expected, atol=1e-12)


def test_differing_voltage_limits_warn_and_use_the_tightest(tiny):
    bus = tiny.bus.copy()
    bus[0, 11] = 1.10
    bus[1, 12] = 0.90
    case = type(tiny)(
        tiny.name, tiny.base_mva, bus, tiny.gen, tiny.branch, tiny.gencost
    )
    with pytest.warns(UserWarning, match="tightest"):
        system, _ = to_power_system(case)
    assert (system.v_min, system.v_max) == (0.94, 1.06)


def test_piecewise_linear_costs_are_rejected(tiny):
    gencost = tiny.gencost.copy()
    gencost[0, 0] = 1
    case = type(tiny)(
        tiny.name, tiny.base_mva, tiny.bus, tiny.gen, tiny.branch, gencost
    )
    with pytest.raises(ValueError, match="polynomial"):
        to_power_system(case)


def test_saved_case_loads_back_identically(converted, tmp_path):
    system, meta = converted
    system.save(tmp_path / "tiny3", meta)
    loaded = PowerSystem.load("tiny3", tmp_path)

    matrices = [
        "gen_max",
        "gen_min",
        "gen_cost",
        "gen_cost_quad",
        "line_limit",
        "y_bus",
        "y_conj",
        "y_branch",
        "incidence",
        "gen_map",
        "load_map",
    ]
    for name in matrices:
        np.testing.assert_allclose(
            getattr(loaded, name), getattr(system, name), atol=1e-9
        )
    np.testing.assert_array_equal(loaded.gen_bus, system.gen_bus)
    np.testing.assert_array_equal(loaded.load_bus, system.load_bus)
    assert (loaded.v_min, loaded.v_max, loaded.n_bus) == (0.94, 1.06, 3)


def test_fetch_downloads_once_and_reports_unknown_cases(tmp_path):
    payload = (FIXTURES / "tiny3.m").read_bytes()

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return payload

    with patch("urllib.request.urlopen", return_value=Response()) as urlopen:
        first = fetch_pglib("case3_lmbd", "v1", tmp_path)
        second = fetch_pglib("pglib_opf_case3_lmbd.m", "v1", tmp_path)

    assert first == second == tmp_path / "pglib_opf_case3_lmbd.m"
    assert urlopen.call_count == 1
    assert "pglib-opf/v1/pglib_opf_case3_lmbd.m" in urlopen.call_args.args[0]

    missing = urllib.error.HTTPError("url", 404, "Not Found", {}, None)
    with (
        patch("urllib.request.urlopen", side_effect=missing),
        pytest.raises(FileNotFoundError, match="case999"),
    ):
        fetch_pglib("case999", "v1", tmp_path)
