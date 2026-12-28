"""Shared fixtures: small configurations on the bundled 14-bus case."""

from pathlib import Path

import numpy as np
import pytest

from pigrid.config import DataConfig
from pigrid.data import build_training_set, load_samples
from pigrid.kkt import dual_slices
from pigrid.system import PowerSystem
from pigrid.terms import DualScale

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def golden_kkt():
    """KKT multipliers of the first samples, computed by the original script."""
    return np.load(FIXTURES / "kkt_golden.npz")


@pytest.fixture(scope="session")
def system14() -> PowerSystem:
    return PowerSystem.load(14, DATA_DIR)


@pytest.fixture(scope="session")
def samples14():
    return load_samples(14, DATA_DIR)


@pytest.fixture(scope="session")
def small_data_config() -> DataConfig:
    return DataConfig(n_data_points=120, n_collocation=80, n_test=40)


@pytest.fixture(scope="session")
def small_training_set(system14, samples14, small_data_config):
    return build_training_set(system14, samples14, small_data_config, n_workers=1)


@pytest.fixture
def unit_scale(system14) -> DualScale:
    """Normalisation that leaves the multipliers unscaled."""
    widths = [block.stop - block.start for block in dual_slices(system14)]
    return DualScale(*(np.ones((1, width)) for width in widths))
