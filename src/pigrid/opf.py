"""AC optimal power flow solved with IPOPT, in the exact form the PINN assumes.

The problem is the one whose optimality conditions :mod:`pigrid.kkt` and
:class:`pigrid.model.KKTResidual` describe, so the generated solutions are
consistent with the physics term used in training:

* rectangular voltages ``[Re(V); Im(V)]`` with the angle fixed at the first
  generator's bus,
* power balance through ``y_bus`` / ``y_conj`` at every bus,
* generator and squared-voltage-magnitude limits,
* line limits on the series branch current ``y_branch @ incidence @ V``,
* linear plus quadratic active-power cost.

Unlike MATPOWER's ``runopf`` there are no angle-difference limits, and line
limits apply to the series current rather than apparent power at the terminals.

Requires the optional ``casadi`` package (``pip install casadi``), which ships
with IPOPT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pigrid.system import PowerSystem

ACCEPTED_STATUSES = frozenset({"Solve_Succeeded", "Solved_To_Acceptable_Level"})


@dataclass(frozen=True)
class OpfSolution:
    """An optimal operating point.

    Attributes:
        generation: ``(2G,)`` active followed by reactive generation.
        voltage: ``(2n,)`` real followed by imaginary bus voltages.
        cost: Objective value ``sum(c1 * P + c2 * P**2)``.
    """

    generation: np.ndarray
    voltage: np.ndarray
    cost: float


def require_casadi():
    """Import casadi, explaining how to install it if it is missing.

    Returns:
        The ``casadi`` module.

    Raises:
        ImportError: If casadi is not installed.
    """
    try:
        import casadi
    except ImportError as error:
        raise ImportError(
            "Generating data needs casadi, which bundles the IPOPT solver. "
            'Install it with: pip install casadi  (or pip install -e ".[generate]" '
            "from a checkout)"
        ) from error
    return casadi


class OpfSolver:
    """Solves the OPF of one system for arbitrary load vectors.

    The nonlinear program is built once; only the load parameters change between
    calls, so repeated solves are cheap.
    """

    def __init__(self, system: PowerSystem, tol: float = 1e-8, max_iter: int = 500):
        """Build the nonlinear program.

        Args:
            system: The power system.
            tol: IPOPT convergence tolerance.
            max_iter: IPOPT iteration limit.
        """
        ca = require_casadi()
        self.system = system
        n, g, line = system.n_bus, system.n_gen, system.n_line

        def sparse(matrix):
            return ca.sparsify(ca.DM(np.asarray(matrix, dtype=float)))

        x = ca.SX.sym("x", 2 * n + 2 * g)
        loads = ca.SX.sym("loads", 2 * system.n_load)
        volt, gen = x[: 2 * n], x[2 * n :]

        injection = ca.mtimes(sparse(system.load_map).T, loads) - ca.mtimes(
            sparse(system.gen_map).T, gen
        )
        flow = ca.mtimes(sparse(system.y_bus), volt)
        conj_flow = ca.mtimes(sparse(system.y_conj), volt)
        active = volt[:n] * flow[:n] + volt[n:] * flow[n:] + injection[:n]
        reactive = volt[:n] * conj_flow[:n] + volt[n:] * conj_flow[n:] + injection[n:]
        magnitude_sq = volt[:n] ** 2 + volt[n:] ** 2

        current = ca.mtimes(
            sparse(system.y_branch), ca.mtimes(sparse(system.incidence), volt)
        )
        loading_sq = current[:line] ** 2 + current[line:] ** 2
        limited = np.flatnonzero(system.line_limit > 0)
        limit_sq = system.line_limit[limited] ** 2

        constraints = ca.vertcat(
            active, reactive, magnitude_sq, loading_sq[limited] - ca.DM(limit_sq)
        )
        n_limited = len(limited)
        self._lbg = np.r_[
            np.zeros(2 * n), np.full(n, system.v_min**2), np.full(n_limited, -np.inf)
        ]
        self._ubg = np.r_[
            np.zeros(2 * n), np.full(n, system.v_max**2), np.zeros(n_limited)
        ]

        p_gen = gen[:g]
        cost = ca.dot(ca.DM(system.gen_cost), p_gen) + ca.dot(
            ca.DM(system.gen_cost_quad), p_gen**2
        )

        self._lbx = np.r_[np.full(2 * n, -system.v_max), system.gen_min]
        self._ubx = np.r_[np.full(2 * n, system.v_max), system.gen_max]
        reference = int(system.gen_bus[0]) - 1
        self._lbx[n + reference] = self._ubx[n + reference] = 0.0

        self._flat_start = np.r_[
            np.ones(n), np.zeros(n), (system.gen_min + system.gen_max) / 2
        ]
        self._solver = ca.nlpsol(
            "opf",
            "ipopt",
            {"x": x, "p": loads, "f": cost, "g": constraints},
            {
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "ipopt.tol": tol,
                "ipopt.max_iter": max_iter,
                "print_time": 0,
            },
        )

    def solve(
        self, loads: np.ndarray, start: OpfSolution | None = None
    ) -> OpfSolution | None:
        """Solve for one load vector.

        Args:
            loads: ``(2D,)`` active followed by reactive load in per unit.
            start: A nearby solution used as the initial point; a flat start is
                tried if it is absent or does not converge.

        Returns:
            The solution, or ``None`` if IPOPT reports the scenario infeasible.
        """
        starts = [self._flat_start]
        if start is not None:
            starts.insert(0, np.r_[start.voltage, start.generation])
        for x0 in starts:
            result = self._solver(
                x0=x0,
                p=loads,
                lbx=self._lbx,
                ubx=self._ubx,
                lbg=self._lbg,
                ubg=self._ubg,
            )
            if self._solver.stats()["return_status"] in ACCEPTED_STATUSES:
                x = np.asarray(result["x"]).ravel()
                n = self.system.n_bus
                return OpfSolution(
                    generation=x[2 * n :], voltage=x[: 2 * n], cost=float(result["f"])
                )
        return None
