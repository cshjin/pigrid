"""Physics-informed neural networks for AC optimal power flow."""

from importlib.metadata import PackageNotFoundError, version

from pigrid.config import DataConfig, ModelConfig, RunConfig, TrainConfig
from pigrid.model import PinnModel
from pigrid.pipeline import TrainingResult, train
from pigrid.system import PowerSystem

try:
    __version__ = version("pigrid")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "DataConfig",
    "ModelConfig",
    "PinnModel",
    "PowerSystem",
    "RunConfig",
    "TrainConfig",
    "TrainingResult",
    "train",
]
