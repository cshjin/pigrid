"""Plain-text exports consumed by downstream tools such as verification scripts.

Files are comma-separated without a header, matching what the original
MATLAB-based workflow reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pigrid.data import SampleSet
from pigrid.model import PinnModel


def _write_csv(path: Path, array: np.ndarray) -> None:
    """Write ``array`` as a header-less CSV."""
    np.savetxt(path, array, fmt="%s", delimiter=",")


def export_generator_weights(model: PinnModel, output_dir: Path) -> None:
    """Write the generation branch's weights and biases layer by layer.

    Args:
        model: The trained model.
        output_dir: Existing directory; receives ``W_p_<i>.csv`` (shaped
            inputs x outputs) and ``b_p_<i>.csv`` for every linear layer ``i``.
    """
    for i, layer in enumerate(model.generator_layers):
        _write_csv(output_dir / f"W_p_{i}.csv", layer.weight.detach().cpu().numpy().T)
        _write_csv(output_dir / f"b_p_{i}.csv", layer.bias.detach().cpu().numpy())


def export_sample_sets(
    train: SampleSet, test: SampleSet, n_data_points: int, output_dir: Path
) -> None:
    """Write the loads and generation labels of the measured train/test samples.

    Args:
        train: Training set; only its measured rows are written.
        test: Test set.
        n_data_points: Number of measured rows at the start of ``train``.
        output_dir: Existing directory; receives ``features_{train,test}.csv``
            (loads) and ``labels_{train,test}.csv`` (generation).
    """
    measured = slice(0, n_data_points)
    _write_csv(output_dir / "features_train.csv", train.loads[measured])
    _write_csv(output_dir / "labels_train.csv", train.targets.generation[measured])
    _write_csv(output_dir / "features_test.csv", test.loads)
    _write_csv(output_dir / "labels_test.csv", test.targets.generation)
