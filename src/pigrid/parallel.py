"""Process-based parallel map used by the KKT solver and the data generator."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

Task = TypeVar("Task")
Result = TypeVar("Result")

BLAS_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
MAX_WORKERS = 16


def default_workers(n_tasks: int = MAX_WORKERS) -> int:
    """Worker count: the CPU count, capped at :data:`MAX_WORKERS` and ``n_tasks``."""
    return max(1, min(os.cpu_count() or 1, MAX_WORKERS, n_tasks))


def map_in_processes(
    function: Callable[[Task], Result],
    tasks: Sequence[Task],
    n_workers: int,
) -> Iterator[Result]:
    """Apply ``function`` to every task, yielding results in task order.

    Workers are started with ``spawn``, so ``function`` must be importable and
    callers need an ``if __name__ == "__main__"`` guard when running a plain
    script. Each worker starts with single-threaded BLAS and OpenMP: the tasks
    are small linear-algebra problems, and letting every process use all cores
    oversubscribes the machine and makes parallelism slower than serial code.

    Args:
        function: Top-level callable taking one task.
        tasks: Inputs, one per call.
        n_workers: Number of processes; ``1`` runs in the current process.

    Yields:
        ``function(task)`` for each task, as soon as it and all earlier results
        are ready.
    """
    if n_workers <= 1:
        for task in tasks:
            yield function(task)
        return

    saved = {name: os.environ.get(name) for name in BLAS_THREAD_VARS}
    os.environ.update(dict.fromkeys(BLAS_THREAD_VARS, "1"))
    try:
        with ProcessPoolExecutor(
            max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            # Workers inherit the environment when they start, so the variables
            # only need to hold while the pool spins up.
            futures = [pool.submit(function, task) for task in tasks]
            _restore_environ(saved)
            for future in futures:
                yield future.result()
    finally:
        _restore_environ(saved)


def _restore_environ(saved: dict[str, str | None]) -> None:
    """Undo the environment changes made for the workers."""
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
