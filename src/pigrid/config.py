"""Run configuration.

All settings are plain frozen dataclasses whose defaults reproduce the setup of
the original paper, so ``RunConfig()`` is a complete, runnable configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DataConfig:
    """How many samples are drawn from the pre-generated dataset.

    Samples are consumed in file order: first the measured points, then the
    collocation points, then the test points.

    Attributes:
        n_data_points: Samples whose OPF solution is used as a supervised label.
        n_collocation: Extra samples where only the physics residual is enforced.
        n_test: Held-out samples used for evaluation after training.
    """

    n_data_points: int = 2000
    n_collocation: int = 5000
    n_test: int = 2999

    @property
    def n_train(self) -> int:
        """Number of training samples (measured plus collocation points)."""
        return self.n_data_points + self.n_collocation


@dataclass(frozen=True)
class ModelConfig:
    """Hidden-layer widths of the three network branches.

    Attributes:
        hidden_voltage: Widths of the hidden layers predicting bus voltages.
        hidden_generation: Widths of the hidden layers predicting generation.
        hidden_dual: Widths of the shared hidden layers predicting multipliers.
    """

    hidden_voltage: tuple[int, ...] = (40, 40, 40)
    hidden_generation: tuple[int, ...] = (20, 20, 20)
    hidden_dual: tuple[int, ...] = (50, 50, 50)


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings and loss weights.

    Attributes:
        epochs: Number of passes over the training set.
        batch_size: Samples per optimiser step.
        learning_rate: Adam learning rate.
        dual_weight: Scale ``w1`` of the dual-variable loss terms.
        residual_weight: Scale ``w2`` of the KKT-residual loss term.
        seed: Seed for weight initialisation and shuffling; ``None`` disables
            seeding.
        log_every: Log progress every this many epochs (``0`` silences it).
        device: ``"cpu"``, ``"cuda"`` (or ``"cuda:1"``...) or ``"auto"``, which
            picks CUDA when available.
    """

    epochs: int = 1000
    batch_size: int = 35
    learning_rate: float = 1e-3
    dual_weight: float = 0.05
    residual_weight: float = 0.05
    seed: int | None = 0
    log_every: int = 10
    device: str = "cpu"


@dataclass(frozen=True)
class RunConfig:
    """Everything needed to reproduce a training run.

    Attributes:
        data: Dataset sizes.
        model: Network architecture.
        train: Optimisation settings.
        kkt_workers: Processes used to solve the KKT systems; ``None`` picks
            automatically and ``1`` stays in the current process.
    """

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    kkt_workers: int | None = None
