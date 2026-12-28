"""Loss, optimisation loop and evaluation for :class:`~pigrid.model.PinnModel`."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator

import numpy as np
import torch
from torch.nn import functional as F

from pigrid.config import DataConfig, TrainConfig
from pigrid.data import SampleSet
from pigrid.model import PinnModel
from pigrid.terms import OpfTerms

logger = logging.getLogger(__name__)


def loss_weights(data: DataConfig, train: TrainConfig) -> OpfTerms:
    """Per-term loss weights.

    Voltage and generation errors are averaged over all samples but only the
    measured ones contribute, hence the ``n_train / n_data_points`` rescaling.

    Args:
        data: Dataset sizes.
        train: Loss-weight scales.

    Returns:
        One weight per term of :class:`~pigrid.terms.OpfTerms`.
    """
    measured = data.n_train / data.n_data_points
    dual = train.dual_weight * 1e-6
    return OpfTerms(
        measured, measured, dual, dual, dual, dual, dual, dual,
        train.residual_weight * 1e-5,
    )  # fmt: skip


def weighted_l1_loss(
    predictions: OpfTerms, targets: OpfTerms, weights: OpfTerms
) -> torch.Tensor:
    """Weighted sum of the mean absolute error of every term.

    Args:
        predictions: Model outputs.
        targets: Targets with the same structure.
        weights: Per-term weights.

    Returns:
        Scalar loss tensor.
    """
    return sum(
        weight * F.l1_loss(prediction, target)
        for weight, prediction, target in zip(
            weights, predictions, targets, strict=True
        )
    )


def relative_error_percent(true: np.ndarray, predicted: np.ndarray) -> float:
    """Sum of absolute errors as a percentage of the sum of the true values.

    Args:
        true: Reference values.
        predicted: Predictions with the same shape.

    Returns:
        The relative error in percent.
    """
    return float(np.abs(true - predicted).sum() * 100 / true.sum())


class Trainer:
    """Trains and evaluates a model with Adam on in-memory tensors.

    Data are moved to the model's device and dtype on every call, so the model
    can be switched (``.double()``, ``.to("cuda")``) before constructing the
    trainer.

    Attributes:
        model: The model being trained.
        weights: Per-term loss weights.
        optimizer: Adam optimiser over the model parameters.
    """

    def __init__(
        self, model: PinnModel, weights: OpfTerms, learning_rate: float = 1e-3
    ):
        """Attach an optimiser to ``model``.

        Args:
            model: The model to train, already on its final device and dtype.
            weights: Per-term loss weights, see :func:`loss_weights`.
            learning_rate: Adam learning rate.
        """
        self.model = model
        self.weights = weights
        parameter = next(model.parameters())
        self.dtype, self.device = parameter.dtype, parameter.device
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            fused=self.device.type in ("cpu", "cuda"),
        )

    def fit(
        self,
        data: SampleSet,
        epochs: int,
        batch_size: int,
        *,
        shuffle: bool = True,
        log_every: int = 0,
    ) -> list[float]:
        """Train for several epochs.

        Args:
            data: Training samples.
            epochs: Number of passes over ``data``.
            batch_size: Samples per optimiser step.
            shuffle: Reshuffle the samples every epoch.
            log_every: Log loss, elapsed time and ETA every this many epochs
                (and after the first one); ``0`` disables logging.

        Returns:
            Mean loss of every epoch.
        """
        loads, labeled, targets = self._tensors(data)
        history: list[float] = []
        self.model.train()
        start = time.perf_counter()
        n_samples = len(loads)

        for epoch in range(1, epochs + 1):
            total = torch.zeros((), dtype=self.dtype, device=self.device)
            for index in _batch_indices(n_samples, batch_size, shuffle, self.device):
                predictions = self.model(loads[index], labeled[index])
                loss = weighted_l1_loss(
                    predictions, _take(targets, index), self.weights
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                total += loss.detach() * len(index)

            history.append(total.item() / n_samples)
            if log_every and (epoch == 1 or epoch % log_every == 0):
                elapsed = time.perf_counter() - start
                remaining = elapsed / epoch * (epochs - epoch)
                logger.info(
                    "epoch %d/%d  loss %.6f  elapsed %s  eta %s",
                    epoch, epochs, history[-1], _clock(elapsed), _clock(remaining),
                )  # fmt: skip
        return history

    @torch.no_grad()
    def evaluate(self, data: SampleSet, batch_size: int = 1024) -> float:
        """Mean weighted loss over a dataset.

        Args:
            data: Samples to evaluate on.
            batch_size: Samples per forward pass (does not change the result).

        Returns:
            The mean loss.
        """
        loads, labeled, targets = self._tensors(data)
        self.model.eval()
        total = torch.zeros((), dtype=self.dtype, device=self.device)
        for index in _batch_indices(len(loads), batch_size, False, self.device):
            predictions = self.model(loads[index], labeled[index])
            loss = weighted_l1_loss(predictions, _take(targets, index), self.weights)
            total += loss * len(index)
        return total.item() / len(loads)

    @torch.no_grad()
    def predict(self, data: SampleSet, batch_size: int = 1024) -> OpfTerms:
        """Run the model on a dataset.

        Args:
            data: Samples to predict.
            batch_size: Samples per forward pass.

        Returns:
            All output terms as NumPy arrays with one row per sample.
        """
        loads, labeled, _ = self._tensors(data)
        self.model.eval()
        batches = [
            self.model(loads[index], labeled[index])
            for index in _batch_indices(len(loads), batch_size, False, self.device)
        ]
        return OpfTerms(
            *(
                torch.cat([batch[i] for batch in batches]).cpu().numpy()
                for i in range(len(OpfTerms._fields))
            )
        )

    def _tensors(self, data: SampleSet):
        """Convert a dataset to tensors on the model's device and dtype."""

        def to_tensor(array: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(array, dtype=self.dtype, device=self.device)

        return (
            to_tensor(data.loads),
            to_tensor(data.labeled),
            OpfTerms(*(to_tensor(t) for t in data.targets)),
        )


def _clock(seconds: float) -> str:
    """Format a duration as ``MmSSs``."""
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}m{seconds:02d}s"


def _batch_indices(
    n_samples: int, batch_size: int, shuffle: bool, device: torch.device
) -> Iterator[torch.Tensor]:
    """Yield index tensors, on ``device``, that split the samples into batches."""
    if shuffle:
        order = torch.randperm(n_samples, device=device)
    else:
        order = torch.arange(n_samples, device=device)
    for start in range(0, n_samples, batch_size):
        yield order[start : start + batch_size]


def _take(targets: OpfTerms, index: torch.Tensor) -> OpfTerms:
    """Select the rows ``index`` of every target term."""
    return OpfTerms(*(t[index] for t in targets))
