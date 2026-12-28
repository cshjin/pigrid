"""Datasets: raw OPF samples on disk and the train/test sets built from them.

The raw samples are CSV files of pre-computed OPF solutions. This module turns
them into :class:`SampleSet` objects holding model inputs and normalised
targets, and caches expensive intermediate results next to the data.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from pigrid.config import DataConfig
from pigrid.kkt import ALGORITHM_VERSION, compute_kkt_multipliers, dual_slices
from pigrid.system import PowerSystem, case_path
from pigrid.terms import DUAL_FIELDS, DualScale, OpfTerms

logger = logging.getLogger(__name__)

DUAL_EPSILON = 1e-5
CACHE_VERSION = 2
"""Bump when the parsing of the sample CSVs changes, to drop stale caches."""


@dataclass(frozen=True)
class RawSamples:
    """Pre-computed OPF solutions: one row per load scenario.

    Attributes:
        loads: ``(N, 2D)`` active and reactive load per scenario.
        generation: ``(N, 2G)`` active and reactive generation of the solution.
        voltage: ``(N, 2n)`` real and imaginary bus voltages of the solution.
        cache_dir: Directory where derived arrays may be cached, or ``None``.
    """

    loads: np.ndarray  # (N, 2D) active and reactive load
    generation: np.ndarray  # (N, 2G) active and reactive generation
    voltage: np.ndarray  # (N, 2n) real and imaginary bus voltage
    cache_dir: Path | None = None  # where derived arrays may be cached


@dataclass(frozen=True)
class SampleSet:
    """Model inputs and targets for a group of samples.

    Attributes:
        loads: ``(N, 2D)`` model inputs.
        labeled: ``(N, 1)`` flag, 1 for samples with a measured solution and 0
            for collocation points where only the physics residual is enforced.
        targets: Supervised targets, each ``(N, width)``; the dual terms are
            normalised by a :class:`~pigrid.terms.DualScale`.
    """

    loads: np.ndarray
    labeled: np.ndarray
    targets: OpfTerms

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.loads)


def load_samples(case: int | str, data_dir: str | Path = "data") -> RawSamples:
    """Read ``samples/{loads,generation,voltage}.csv`` of a case.

    CSVs are parsed once and mirrored as binary ``.npy`` files in a ``.cache``
    folder, which is refreshed whenever a CSV changes.

    Args:
        case: Number of buses or case name, see :func:`~pigrid.system.case_name`.
        data_dir: Directory containing the ``case<N>`` folders.

    Returns:
        The raw samples of the case.

    Raises:
        FileNotFoundError: If the case or its ``samples/`` directory is missing.
    """
    sample_dir = case_path(case, data_dir) / "samples"
    if not sample_dir.is_dir():
        trainable = sorted(p.parent.name for p in Path(data_dir).glob("*/samples"))
        raise FileNotFoundError(
            f"Case {case} has no sample data ({sample_dir} is missing), so it "
            f"cannot be trained. Cases with sample data: "
            f"{', '.join(trainable) or 'none'}. Create samples with "
            "`pigrid generate`."
        )
    return RawSamples(
        loads=_read_matrix(sample_dir / "loads.csv"),
        generation=_read_matrix(sample_dir / "generation.csv"),
        voltage=_read_matrix(sample_dir / "voltage.csv"),
        cache_dir=sample_dir / ".cache",
    )


def _read_matrix(csv_path: Path) -> np.ndarray:
    """Parse a header-less CSV once and keep a binary ``.npy`` copy.

    The copy is refreshed whenever the CSV is newer.
    """
    cache_path = csv_path.parent / ".cache" / f"{csv_path.stem}.v{CACHE_VERSION}.npy"
    try:
        if cache_path.stat().st_mtime >= csv_path.stat().st_mtime:
            return np.load(cache_path)
    except (OSError, ValueError):
        pass

    array = pd.read_csv(csv_path, header=None).to_numpy()
    _save_array(cache_path, array)
    return array


def _save_array(path: Path, array: np.ndarray) -> None:
    """Best-effort atomic ``.npy`` write; caching must never break a run."""
    try:
        path.parent.mkdir(exist_ok=True)
        tmp_path = path.with_suffix(".tmp.npy")
        np.save(tmp_path, array)
        tmp_path.replace(path)
    except OSError:
        pass


def _kkt_multipliers(
    system: PowerSystem,
    samples: RawSamples,
    generation: np.ndarray,
    voltage: np.ndarray,
    n_workers: int | None,
) -> np.ndarray:
    """KKT multipliers, reused from disk when the exact inputs were solved before.

    The cache key is a hash of the system and the inputs, so edited data or a new
    solver version never produces stale results.
    """
    cache_path = None
    if samples.cache_dir is not None:
        key = _digest(system, generation, voltage)
        cache_path = samples.cache_dir / f"kkt_{key}.npy"
        try:
            duals = np.load(cache_path)
            logger.info("reusing cached KKT multipliers (%d samples)", len(duals))
            return duals
        except (OSError, ValueError):
            pass

    logger.info("solving KKT multipliers for %d samples", len(generation))
    duals = compute_kkt_multipliers(system, generation, voltage, n_workers)
    if cache_path is not None:
        _save_array(cache_path, duals)
    return duals


def _digest(system: PowerSystem, *arrays: np.ndarray) -> str:
    """Content hash of everything the multipliers depend on."""
    hasher = hashlib.sha256(f"kkt-v{ALGORITHM_VERSION}".encode())
    values = [getattr(system, f.name) for f in fields(system)] + list(arrays)
    for value in values:
        array = np.ascontiguousarray(value)
        hasher.update(f"{array.dtype}{array.shape}".encode())
        hasher.update(array.tobytes())
    return hasher.hexdigest()[:16]


def build_training_set(
    system: PowerSystem,
    samples: RawSamples,
    config: DataConfig,
    n_workers: int | None = None,
) -> tuple[SampleSet, DualScale]:
    """Build the training set: measured points followed by collocation points.

    The KKT multipliers of the measured points become the dual targets. They
    are divided by their per-column maximum, and that scale is returned because
    the test set and the model's residual must use the same normalisation.

    Args:
        system: The power system.
        samples: Raw samples of the case.
        config: Dataset sizes.
        n_workers: Processes for the KKT solves (see
            :func:`~pigrid.kkt.compute_kkt_multipliers`).

    Returns:
        The training set and the dual normalisation.

    Raises:
        ValueError: If the dataset holds fewer samples than ``config`` needs.
    """
    n_data, n_coll, n_total = config.n_data_points, config.n_collocation, config.n_train
    _check_enough(samples, n_total + config.n_test)

    voltage = samples.voltage[:n_data]
    generation = samples.generation[:n_data]
    duals = _kkt_multipliers(system, samples, generation, voltage, n_workers)

    duals = _pad(duals, n_coll)
    scale = _dual_scale(system, duals)
    targets = _make_targets(
        system, _pad(voltage, n_coll), _pad(generation, n_coll), duals, scale
    )
    labeled = np.concatenate([np.ones((n_data, 1)), np.zeros((n_coll, 1))])
    return SampleSet(samples.loads[:n_total], labeled, targets), scale


def build_test_set(
    system: PowerSystem,
    samples: RawSamples,
    config: DataConfig,
    scale: DualScale,
    n_workers: int | None = None,
) -> SampleSet:
    """Build the held-out test set from the samples after the training block.

    Args:
        system: The power system.
        samples: Raw samples of the case.
        config: Dataset sizes.
        scale: Dual normalisation returned by :func:`build_training_set`.
        n_workers: Processes for the KKT solves.

    Returns:
        A test set in which every sample is labeled.

    Raises:
        ValueError: If the dataset holds fewer samples than ``config`` needs.
    """
    rows = slice(config.n_train, config.n_train + config.n_test)
    _check_enough(samples, rows.stop)

    voltage, generation = samples.voltage[rows], samples.generation[rows]
    duals = _kkt_multipliers(system, samples, generation, voltage, n_workers)
    targets = _make_targets(system, voltage, generation, duals, scale)
    return SampleSet(samples.loads[rows], np.ones((config.n_test, 1)), targets)


def _check_enough(samples: RawSamples, required: int) -> None:
    """Raise ``ValueError`` if fewer than ``required`` samples are available."""
    if len(samples.loads) < required:
        raise ValueError(
            f"Configuration needs {required} samples but the dataset has "
            f"{len(samples.loads)}."
        )


def _pad(values: np.ndarray, n_zero_rows: int) -> np.ndarray:
    """Append zero rows, the targets of collocation points."""
    return np.concatenate([values, np.zeros((n_zero_rows, values.shape[1]))])


def _dual_scale(system: PowerSystem, duals: np.ndarray) -> DualScale:
    """Per-column maximum magnitude of every multiplier block."""
    return DualScale(
        *(
            np.abs(duals[:, block]).max(axis=0, keepdims=True) + DUAL_EPSILON
            for block in dual_slices(system)
        )
    )


def _make_targets(system, voltage, generation, duals, scale) -> OpfTerms:
    """Assemble the target terms, normalising the multipliers by ``scale``."""
    normalized = {
        name: duals[:, block] / getattr(scale, name)
        for name, block in zip(DUAL_FIELDS, dual_slices(system), strict=True)
    }
    return OpfTerms(
        voltage=voltage,
        generation=generation,
        **normalized,
        residual=np.zeros((len(voltage), 1)),
    )
