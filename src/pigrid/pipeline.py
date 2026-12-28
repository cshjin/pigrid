"""End-to-end run: load a case, build the datasets, train and evaluate.

This is the programmatic counterpart of the ``pigrid`` command line tool::

    from pigrid import RunConfig, train
    result = train(39, data_dir="data", output_dir="runs/case39")
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from pigrid.config import RunConfig
from pigrid.data import build_test_set, build_training_set, load_samples
from pigrid.export import export_generator_weights, export_sample_sets
from pigrid.model import PinnModel
from pigrid.system import PowerSystem, case_name
from pigrid.training import Trainer, loss_weights, relative_error_percent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of :func:`train`.

    Attributes:
        model: The trained model.
        history: Mean training loss of every epoch.
        metrics: ``final_train_loss``, ``test_loss``, ``voltage_error_percent``
            and ``train_seconds``.
    """

    model: PinnModel
    history: list[float]
    metrics: dict[str, float]


def train(
    case: int | str = 39,
    *,
    data_dir: str | Path = "data",
    output_dir: str | Path | None = None,
    config: RunConfig = RunConfig(),
) -> TrainingResult:
    """Train a PINN on one case and evaluate it on held-out samples.

    Training starts as soon as the training targets are ready; the test set is
    built afterwards. Progress is reported through the ``logging`` module.

    Args:
        case: Number of buses (``39``) or case folder name (``"case118_ieee"``).
        data_dir: Directory containing the case folders.
        output_dir: If given, ``model.pt``, ``config.json``, ``metrics.json`` and
            the CSV exports are written there.
        config: Full run configuration.

    Returns:
        The trained model together with its loss history and metrics.

    Raises:
        FileNotFoundError: If the case or its sample data is missing.
        ValueError: If the dataset is smaller than ``config.data`` requires.
    """
    system = PowerSystem.load(case, data_dir)
    samples = load_samples(case, data_dir)

    logger.info("case %s: preparing training data", case)
    train_set, dual_scale = build_training_set(
        system, samples, config.data, config.kkt_workers
    )

    if config.train.seed is not None:
        torch.manual_seed(config.train.seed)
    device = resolve_device(config.train.device)
    model = PinnModel(system, dual_scale, config.model).to(device)
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(device)
        logger.info("training on %s (%s)", device, gpu)
    else:
        logger.info("training on %s", device)
    trainer = Trainer(
        model, loss_weights(config.data, config.train), config.train.learning_rate
    )

    logger.info("training for %d epochs", config.train.epochs)
    start = time.perf_counter()
    history = trainer.fit(
        train_set,
        config.train.epochs,
        config.train.batch_size,
        log_every=config.train.log_every,
    )
    train_seconds = time.perf_counter() - start

    # The test set is only needed now, so training starts without waiting for it.
    logger.info("preparing test data")
    test_set = build_test_set(
        system, samples, config.data, dual_scale, config.kkt_workers
    )
    predictions = trainer.predict(test_set)
    metrics = {
        "final_train_loss": history[-1],
        "test_loss": trainer.evaluate(test_set),
        "voltage_error_percent": relative_error_percent(
            test_set.targets.voltage, predictions.voltage
        ),
        "train_seconds": train_seconds,
    }
    logger.info(
        "test loss %.4f, voltage error %.3f%%, trained in %.1f s",
        metrics["test_loss"],
        metrics["voltage_error_percent"],
        train_seconds,
    )

    if output_dir is not None:
        _save(Path(output_dir), case, config, model, train_set, test_set, metrics)
    return TrainingResult(model, history, metrics)


def resolve_device(name: str) -> torch.device:
    """Turn a device name from the configuration into a :class:`torch.device`.

    Args:
        name: ``"cpu"``, ``"cuda"`` / ``"cuda:<i>"`` or ``"auto"`` (CUDA if
            available, otherwise CPU).

    Returns:
        The device.

    Raises:
        ValueError: If the name is invalid or CUDA is requested but unavailable.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(name)
    except RuntimeError as error:
        raise ValueError(f"Invalid device '{name}'.") from error
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no GPU is visible to PyTorch.")
    return device


def _save(output_dir, case, config, model, train_set, test_set, metrics) -> None:
    """Write checkpoint, exports and run description to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {name: value.cpu() for name, value in model.state_dict().items()}
    torch.save(cpu_state, output_dir / "model.pt")
    export_generator_weights(model, output_dir)
    export_sample_sets(train_set, test_set, config.data.n_data_points, output_dir)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    run = {"case": case_name(case), **asdict(config)}
    (output_dir / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    logger.info("artifacts written to %s", output_dir)
