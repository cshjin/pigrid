"""KKT multipliers of the AC-OPF solution, used as supervised dual targets.

For each sample the stationarity and (approximate) complementary-slackness
conditions form a linear system in the multipliers, which is solved in the
least-squares sense. Unknowns are stacked in this order::

    [lambda (2n) | mu_gen_up (2G) | mu_gen_dn (2G) | mu_v_up (n) | mu_v_dn (n)
     | mu_line_up (L)]

with ``n`` buses, ``G`` generators and ``L`` lines.
"""

from __future__ import annotations

import numpy as np

from pigrid.parallel import default_workers, map_in_processes
from pigrid.system import PowerSystem

# Fraction of a limit within which a constraint is treated as active.
ACTIVE_TOLERANCE = 1e-3
"""Relative margin within which a limit counts as active."""
# Bump when the solver's results change so that cached multipliers are discarded.
ALGORITHM_VERSION = 1
"""Version of the solver, part of the cache key of stored multipliers."""
MIN_SAMPLES_PER_WORKER = 100


def dual_slices(system: PowerSystem) -> tuple[slice, ...]:
    """Column blocks of the multiplier vector.

    Args:
        system: The power system defining the block sizes.

    Returns:
        Six slices, in the order ``lambda, mu_gen_up, mu_gen_dn, mu_v_up,
        mu_v_dn, mu_line_up``.
    """
    n, g, line = system.n_bus, system.n_gen, system.n_line
    bounds = np.cumsum([0, 2 * n, 2 * g, 2 * g, n, n, line])
    pairs = zip(bounds[:-1], bounds[1:], strict=True)
    return tuple(slice(int(a), int(b)) for a, b in pairs)


class KKTSolver:
    """Solves the per-sample least-squares problem for one power system.

    Everything that does not depend on the operating point is assembled once in
    the constructor; :meth:`solve` only fills in the sample-dependent rows.
    """

    def __init__(self, system: PowerSystem):
        """Prepare the sample-independent part of the linear system.

        Args:
            system: The power system whose multipliers are computed.
        """
        self.system = system
        n, g, line = system.n_bus, system.n_gen, system.n_line
        (
            self.lam,
            self.mu_gen_up,
            self.mu_gen_dn,
            self.mu_v_up,
            self.mu_v_dn,
            self.mu_line_up,
        ) = dual_slices(system)
        self.n_unknowns = 4 * n + 4 * g + line
        self.n_rows_max = 4 * n + 6 * g + line

        self.limited = system.line_limit > 0
        self.line_incidence = system.y_branch @ system.incidence

        # Rows 0..2n-1 are the voltage stationarity equations (sample dependent);
        # the next 2G rows (generator stationarity) are the same for every sample.
        self._base = np.zeros((self.n_rows_max, self.n_unknowns))
        self._rhs = np.zeros(self.n_rows_max)
        self._fill_generator_stationarity()

    def _fill_generator_stationarity(self) -> None:
        """Fill the rows enforcing stationarity of the Lagrangian in ``P`` and ``Q``."""
        sys_, n, g = self.system, self.system.n_bus, self.system.n_gen
        unit = np.arange(g)
        p_rows = 2 * n + 2 * unit
        q_rows = p_rows + 1
        bus = sys_.gen_bus - 1
        for rows, offset in ((p_rows, 0), (q_rows, g)):
            self._base[rows, bus + (n if offset else 0)] = 1
            self._base[rows, self.mu_gen_up.start + offset + unit] = 1
            self._base[rows, self.mu_gen_dn.start + offset + unit] = -1
        self._p_rows = p_rows
        self._rhs[p_rows] = sys_.gen_cost

    def solve(self, generation: np.ndarray, voltage: np.ndarray) -> np.ndarray:
        """Multipliers for one operating point.

        Args:
            generation: ``(2G,)`` active followed by reactive generation.
            voltage: ``(2n,)`` real followed by imaginary bus voltages.

        Returns:
            The least-squares multipliers, laid out as described in the module
            docstring.
        """
        a = self._base.copy()
        rhs = self._rhs.copy()
        rhs[self._p_rows] += (
            2 * self.system.gen_cost_quad * generation[: self.system.n_gen]
        )
        self._fill_voltage_stationarity(a, voltage)
        row = 2 * self.system.n_bus + 2 * self.system.n_gen
        row = self._add_generator_limits(a, row, generation)
        row = self._add_voltage_limits(a, row, voltage)
        self._add_line_limits(a, row, voltage)
        solution = np.linalg.lstsq(a, rhs[:, None], rcond=None)[0]
        return solution.ravel()

    def _fill_voltage_stationarity(self, a: np.ndarray, v: np.ndarray) -> None:
        """Fill the ``2n`` rows enforcing stationarity of the Lagrangian in ``V``."""
        sys_, n, line = self.system, self.system.n_bus, self.system.n_line
        bus = np.arange(n)
        # The reference implementation pairs Re(V_b) with row n + b - 1 here.
        # It is kept as is so that targets match the published pipeline.
        real_rows, imag_rows = bus, n + bus - 1
        for matrix, cols in ((sys_.y_bus, slice(0, n)), (sys_.y_conj, slice(n, 2 * n))):
            weighted = (
                v[real_rows, None] * matrix[real_rows]
                + v[imag_rows, None] * matrix[imag_rows]
            )
            a[: 2 * n, cols] = weighted.T

        a[bus, self.mu_v_up.start + bus] = v[:n]
        a[n + bus, self.mu_v_up.start + bus] = v[n:]
        a[bus, self.mu_v_dn.start + bus] = -v[:n]
        a[n + bus, self.mu_v_dn.start + bus] = -v[n:]

        current = self.line_incidence @ v
        weighted = (
            self.line_incidence[:line] * current[:line, None]
            + self.line_incidence[line:] * current[line:, None]
        )
        limited = np.flatnonzero(self.limited)
        a[: 2 * n, self.mu_line_up.start + limited] = weighted[limited].T

    def _add_generator_limits(self, a, row, p) -> int:
        """Append complementary-slackness rows of the generation limits."""
        sys_, eps = self.system, ACTIVE_TOLERANCE
        upper, lower = sys_.gen_max, sys_.gen_min

        up_active = (1 - eps) * upper - p > 0
        up_value = upper - p

        lower_threshold = np.where(
            lower > 0,
            (1 + eps) * lower,
            np.where(lower < 0, (1 - eps) * lower, eps * upper),
        )
        dn_active = p - lower_threshold > 0
        dn_value = np.where(lower == 0, p, p - lower)

        cols = np.arange(2 * sys_.n_gen)
        return _append_rows(
            a,
            row,
            active=np.stack([up_active, dn_active], axis=1),
            cols=np.stack(
                [self.mu_gen_up.start + cols, self.mu_gen_dn.start + cols], axis=1
            ),
            values=np.stack([up_value, dn_value], axis=1),
        )

    def _add_voltage_limits(self, a, row, v) -> int:
        """Append complementary-slackness rows of the voltage-magnitude limits."""
        sys_, n, eps = self.system, self.system.n_bus, ACTIVE_TOLERANCE
        magnitude_sq = v[:n] ** 2 + v[n:] ** 2
        v_max_sq, v_min_sq = sys_.v_max * sys_.v_max, sys_.v_min * sys_.v_min

        bus = np.arange(n)
        return _append_rows(
            a,
            row,
            active=np.stack(
                [
                    (1 - eps) * v_max_sq - magnitude_sq > 0,
                    magnitude_sq - v_min_sq * (1 + eps) > 0,
                ],
                axis=1,
            ),
            cols=np.stack([self.mu_v_up.start + bus, self.mu_v_dn.start + bus], axis=1),
            values=np.stack([v_max_sq - magnitude_sq, magnitude_sq - v_min_sq], axis=1),
        )

    def _add_line_limits(self, a, row, v) -> int:
        """Append rows tying the line-limit multipliers to the line loading."""
        sys_, line = self.system, self.system.n_line
        branch_current = sys_.y_branch @ (sys_.incidence @ v)
        flow_sq = branch_current[:line] ** 2 + branch_current[line:] ** 2
        near_limit = sys_.line_limit**2 * (1 - ACTIVE_TOLERANCE) - flow_sq > 0
        active = ~self.limited | near_limit

        cols = self.mu_line_up.start + np.arange(line)
        return _append_rows(a, row, active=active, cols=cols, values=np.ones(line))


def _append_rows(a, row, *, active, cols, values) -> int:
    """Write one single-entry row per active constraint, in row-major order.

    Returns:
        Index of the next free row.
    """
    active, cols, values = (np.ravel(x) for x in (active, cols, values))
    count = int(active.sum())
    a[row + np.arange(count), cols[active]] = values[active]
    return row + count


def compute_kkt_multipliers(
    system: PowerSystem,
    generation: np.ndarray,
    voltage: np.ndarray,
    n_workers: int | None = None,
) -> np.ndarray:
    """Multipliers for every operating point.

    Samples are independent, so large inputs are split across worker processes
    (started with ``spawn``, so callers need an ``if __name__ == "__main__"``
    guard when running a plain script).

    Args:
        system: The power system.
        generation: ``(N, 2G)`` active and reactive generation per sample.
        voltage: ``(N, 2n)`` real and imaginary bus voltages per sample.
        n_workers: Number of worker processes. ``None`` chooses from the CPU
            count and the number of samples; ``1`` stays in-process.

    Returns:
        ``(N, 4n + 4G + L)`` multipliers, one row per sample.
    """
    n_samples = len(generation)
    if n_workers is None:
        n_workers = default_workers()
    n_workers = max(1, min(n_workers, n_samples // MIN_SAMPLES_PER_WORKER))

    bounds = np.linspace(0, n_samples, n_workers + 1, dtype=int)
    chunks = [
        (system, generation[a:b], voltage[a:b])
        for a, b in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    return np.concatenate(list(map_in_processes(_solve_chunk_args, chunks, n_workers)))


def _solve_chunk_args(args) -> np.ndarray:
    """Unpack a task tuple for :func:`~pigrid.parallel.map_in_processes`."""
    return _solve_chunk(*args)


def _solve_chunk(system, generation, voltage) -> np.ndarray:
    """Solve a contiguous block of samples in the current process."""
    solver = KKTSolver(system)
    return np.stack(
        [solver.solve(p, v) for p, v in zip(generation, voltage, strict=True)]
    )
