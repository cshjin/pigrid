import numpy as np
import pytest

pytest.importorskip("casadi")

from pigrid.matpower import load_matpower, to_power_system  # noqa: E402
from pigrid.opf import OpfSolver  # noqa: E402

from .conftest import FIXTURES  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    system, meta = to_power_system(load_matpower(FIXTURES / "tiny3.m"))
    nominal = np.array(meta["nominal_load"]) / meta["base_mva"]
    return system, nominal, OpfSolver(system)


def balance_residual(system, loads, solution):
    """Power-balance mismatch at every bus, evaluated with complex arithmetic."""
    n = system.n_bus
    volt = solution.voltage[:n] + 1j * solution.voltage[n:]
    x = solution.voltage
    flow = x * (system.y_bus @ x)
    conj_flow = x * (system.y_conj @ x)
    injected = solution.generation @ system.gen_map - loads @ system.load_map
    p = flow[:n] + flow[n:] - injected[:n]
    q = conj_flow[:n] + conj_flow[n:] - injected[n:]
    return volt, np.r_[p, q]


def test_solution_is_feasible(tiny):
    system, nominal, solver = tiny
    solution = solver.solve(nominal)
    n = system.n_bus

    assert solution is not None
    _, residual = balance_residual(system, nominal, solution)
    assert np.abs(residual).max() < 1e-6

    magnitude = np.hypot(solution.voltage[:n], solution.voltage[n:])
    assert magnitude.min() >= system.v_min - 1e-6
    assert magnitude.max() <= system.v_max + 1e-6
    assert (solution.generation >= system.gen_min - 1e-6).all()
    assert (solution.generation <= system.gen_max + 1e-6).all()

    current = system.y_branch @ (system.incidence @ solution.voltage)
    loading = np.hypot(current[: system.n_line], current[system.n_line :])
    limited = system.line_limit > 0
    assert (loading[limited] <= system.line_limit[limited] + 1e-6).all()


def test_reference_angle_is_zero_at_the_first_generator_bus(tiny):
    system, nominal, solver = tiny
    solution = solver.solve(nominal)
    reference = int(system.gen_bus[0]) - 1
    assert solution.voltage[system.n_bus + reference] == pytest.approx(0, abs=1e-9)


def test_reported_cost_matches_the_cost_curves(tiny):
    system, nominal, solver = tiny
    solution = solver.solve(nominal)
    p = solution.generation[: system.n_gen]
    expected = system.gen_cost @ p + system.gen_cost_quad @ p**2
    assert solution.cost == pytest.approx(expected, rel=1e-8)


def test_warm_start_reaches_the_same_optimum(tiny):
    system, nominal, solver = tiny
    start = solver.solve(nominal)
    scenario = nominal * 0.8
    cold, warm = solver.solve(scenario), solver.solve(scenario, start)
    assert warm.cost == pytest.approx(cold.cost, rel=1e-6)


def test_lighter_load_is_cheaper(tiny):
    _, nominal, solver = tiny
    assert solver.solve(0.7 * nominal).cost < solver.solve(nominal).cost


def test_infeasible_scenario_returns_none(tiny):
    _, nominal, solver = tiny
    assert solver.solve(10 * nominal) is None
