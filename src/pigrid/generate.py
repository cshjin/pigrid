"""Create training datasets for any MATPOWER / PGLib-OPF case.

The pipeline mirrors how the datasets shipped with pigrid were made: sample load
scenarios around the nominal demand, solve the AC-OPF for each one, and store
the loads together with the optimal generation and voltages::

    from pigrid.generate import GenerateConfig, generate_case
    from pigrid.matpower import fetch_pglib, load_matpower

    case = load_matpower(fetch_pglib("case118_ieee"))
    generate_case(case, "data", config=GenerateConfig(n_samples=10_000))
    # then: pigrid train --case case118_ieee
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pigrid.matpower import MatpowerCase, to_power_system
from pigrid.opf import OpfSolver
from pigrid.parallel import default_workers, map_in_processes
from pigrid.system import PowerSystem, case_name

logger = logging.getLogger(__name__)

MAX_ROUNDS = 10


@dataclass(frozen=True)
class GenerateConfig:
    """Settings of the scenario sampling and the OPF solves.

    Attributes:
        n_samples: Number of feasible scenarios to produce.
        load_low: Lowest load, as a fraction of the nominal value.
        load_high: Highest load, as a fraction of the nominal value.
        seed: Seed of the scenario sampler.
        workers: Processes for the OPF solves; ``None`` picks automatically and
            ``1`` stays in the current process.
        chunk_size: Scenarios per task; also the granularity of progress logs.
    """

    n_samples: int = 10_000
    load_low: float = 0.6
    load_high: float = 1.0
    seed: int = 0
    workers: int | None = None
    chunk_size: int = 100


@dataclass(frozen=True)
class GeneratedSamples:
    """Solved scenarios, one row each.

    Attributes:
        loads: ``(N, 2D)`` active and reactive load.
        generation: ``(N, 2G)`` optimal active and reactive generation.
        voltage: ``(N, 2n)`` optimal real and imaginary voltages.
        n_failed: Scenarios discarded because the OPF had no solution.
    """

    loads: np.ndarray
    generation: np.ndarray
    voltage: np.ndarray
    n_failed: int


def latin_hypercube(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Latin-hypercube sample of the unit cube.

    Every column is stratified: exactly one point falls in each of the
    ``n_samples`` equal-width bins, which covers each load's range evenly.

    Args:
        n_samples: Number of points.
        dim: Number of columns.
        rng: Random generator.

    Returns:
        ``(n_samples, dim)`` array with values in ``[0, 1)``.
    """
    bins = rng.permuted(np.tile(np.arange(n_samples)[:, None], (1, dim)), axis=0)
    return (bins + rng.random((n_samples, dim))) / n_samples


def sample_loads(
    nominal: np.ndarray,
    n_samples: int,
    low: float,
    high: float,
    rng: np.random.Generator,
    stratified: bool = True,
) -> np.ndarray:
    """Scale every active and reactive load independently within ``[low, high]``.

    Args:
        nominal: ``(2D,)`` nominal active then reactive load.
        n_samples: Number of scenarios.
        low: Lower scaling factor.
        high: Upper scaling factor.
        rng: Random generator.
        stratified: Use a Latin hypercube instead of plain uniform sampling.

    Returns:
        ``(n_samples, 2D)`` load scenarios.
    """
    shape = (n_samples, len(nominal))
    unit = (
        latin_hypercube(n_samples, shape[1], rng) if stratified else rng.random(shape)
    )
    return nominal * (low + (high - low) * unit)


def solve_scenarios(
    system: PowerSystem, loads: np.ndarray, nominal: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the OPF of every row of ``loads`` in the current process.

    Args:
        system: The power system.
        loads: ``(N, 2D)`` load scenarios.
        nominal: Load vector solved first to obtain a warm start for the rest.

    Returns:
        ``(generation, voltage, ok)`` where ``ok`` flags the scenarios that
        converged; rows of failed scenarios are zero.
    """
    solver = OpfSolver(system)
    start = solver.solve(nominal) if nominal is not None else None

    generation = np.zeros((len(loads), 2 * system.n_gen))
    voltage = np.zeros((len(loads), 2 * system.n_bus))
    ok = np.zeros(len(loads), dtype=bool)
    for i, load in enumerate(loads):
        solution = solver.solve(load, start)
        if solution is not None:
            generation[i], voltage[i], ok[i] = (
                solution.generation,
                solution.voltage,
                True,
            )
    return generation, voltage, ok


def _solve_chunk(args) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack a task tuple for :func:`~pigrid.parallel.map_in_processes`."""
    return solve_scenarios(*args)


def generate_samples(
    system: PowerSystem, nominal: np.ndarray, config: GenerateConfig = GenerateConfig()
) -> GeneratedSamples:
    """Sample load scenarios and solve their OPF until enough are feasible.

    The first batch is a Latin hypercube. Scenarios without a feasible OPF are
    dropped and replaced by fresh uniform draws.

    Args:
        system: The power system.
        nominal: ``(2D,)`` nominal active then reactive load in per unit.
        config: Sampling and parallelism settings.

    Returns:
        Exactly ``config.n_samples`` solved scenarios, in draw order.

    Raises:
        RuntimeError: If too many scenarios stay infeasible, which usually means
            the load range is too wide for the case.
    """
    rng = np.random.default_rng(config.seed)
    batch = sample_loads(
        nominal, config.n_samples, config.load_low, config.load_high, rng
    )
    kept: list[tuple[np.ndarray, ...]] = []
    n_ok = n_failed = 0

    for _ in range(MAX_ROUNDS):
        results = _solve_batch(system, batch, nominal, config)
        ok = results[2]
        kept.append((batch[ok], results[0][ok], results[1][ok]))
        n_ok += int(ok.sum())
        n_failed += int((~ok).sum())
        if n_ok >= config.n_samples:
            break
        missing = config.n_samples - n_ok
        logger.info("%d scenarios infeasible, drawing replacements", missing)
        batch = sample_loads(
            nominal, math.ceil(missing * 1.3) + 10, config.load_low, config.load_high,
            rng, stratified=False,
        )  # fmt: skip
    else:
        raise RuntimeError(
            f"Only {n_ok} of {config.n_samples} scenarios are feasible after "
            f"{MAX_ROUNDS} rounds; try a narrower load range than "
            f"[{config.load_low}, {config.load_high}]."
        )

    loads, generation, voltage = (
        np.concatenate(part)[: config.n_samples] for part in zip(*kept, strict=True)
    )
    return GeneratedSamples(loads, generation, voltage, n_failed)


def _solve_batch(system, loads, nominal, config):
    """Solve ``loads`` in chunks across processes, logging progress."""
    chunks = [
        (system, loads[start : start + config.chunk_size], nominal)
        for start in range(0, len(loads), config.chunk_size)
    ]
    n_workers = config.workers or default_workers(len(chunks))
    parts, done = [], 0
    for result in map_in_processes(_solve_chunk, chunks, min(n_workers, len(chunks))):
        parts.append(result)
        done += len(result[2])
        logger.info("solved %d/%d scenarios", done, len(loads))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def generate_case(
    case: MatpowerCase,
    data_dir: str | Path = "data",
    *,
    name: str | None = None,
    config: GenerateConfig = GenerateConfig(),
    reference_bus: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a complete, trainable case directory for a MATPOWER case.

    The directory holds the network files read by
    :meth:`pigrid.system.PowerSystem.load`, a ``samples/`` folder with
    ``loads.csv``, ``generation.csv`` and ``voltage.csv`` (no header, one
    scenario per row), and a ``meta.json`` describing the origin and settings.

    Args:
        case: The parsed MATPOWER case.
        data_dir: Directory that receives the case folder.
        name: Folder name; defaults to the case's own name.
        config: Sampling settings.
        reference_bus: Original bus id whose angle is fixed; defaults to the
            case's slack bus.
        overwrite: Replace an existing case of the same name.

    Returns:
        Path of the case directory.

    Raises:
        FileExistsError: If the case exists and ``overwrite`` is false.
        RuntimeError: If too few scenarios are feasible.
    """
    case_dir = Path(data_dir) / case_name(name or case.name)
    if (case_dir / "samples").exists() and not overwrite:
        raise FileExistsError(f"{case_dir} already has samples; pass overwrite=True.")

    system, meta = to_power_system(case, reference_bus)
    nominal = np.array(meta["nominal_load"]) / case.base_mva
    logger.info(
        "%s: %d buses, %d generators, %d lines, %d load buses",
        case.name, system.n_bus, system.n_gen, system.n_line, system.n_load,
    )  # fmt: skip

    samples = generate_samples(system, nominal, config)

    meta["generation"] = {**asdict(config), "n_discarded": samples.n_failed}
    system.save(case_dir, meta)
    sample_dir = case_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    for file, values in {
        "loads": samples.loads,
        "generation": samples.generation,
        "voltage": samples.voltage,
    }.items():
        np.savetxt(sample_dir / f"{file}.csv", values, fmt="%.8g", delimiter=",")
    logger.info("wrote %d scenarios to %s", config.n_samples, case_dir)
    return case_dir
