import logging
import os
import shutil

import numpy as np
import pytest

from pigrid.config import DataConfig
from pigrid.data import (
    CACHE_VERSION,
    _read_matrix,
    build_test_set,
    build_training_set,
    load_samples,
)
from pigrid.terms import OpfTerms


def test_training_set_layout(system14, small_training_set, small_data_config):
    train, scale = small_training_set
    cfg, n, g = small_data_config, system14.n_bus, system14.n_gen

    assert len(train) == cfg.n_train
    assert train.loads.shape == (cfg.n_train, 2 * system14.n_load)
    assert train.targets.voltage.shape == (cfg.n_train, 2 * n)
    assert train.targets.generation.shape == (cfg.n_train, 2 * g)
    assert train.targets.residual.shape == (cfg.n_train, 1)
    assert train.labeled[: cfg.n_data_points].all()
    assert not train.labeled[cfg.n_data_points :].any()
    assert scale.gen_up.shape == (1, 2 * g)


def test_collocation_targets_are_zero(small_training_set, small_data_config):
    train, _ = small_training_set
    collocation = slice(small_data_config.n_data_points, None)
    for term in train.targets:
        assert not term[collocation].any()


def test_duals_are_normalised(small_training_set):
    train, _ = small_training_set
    for name in OpfTerms._fields[2:8]:
        assert np.abs(getattr(train.targets, name)).max() <= 1.0


def test_test_set_follows_training_block(
    system14, samples14, small_training_set, small_data_config
):
    _, scale = small_training_set
    test = build_test_set(system14, samples14, small_data_config, scale, n_workers=1)
    start = small_data_config.n_train

    assert len(test) == small_data_config.n_test
    assert test.labeled.all()
    np.testing.assert_array_equal(
        test.loads, samples14.loads[start : start + small_data_config.n_test]
    )


def test_too_few_samples_is_rejected(system14, samples14):
    config = DataConfig(n_data_points=10**6, n_collocation=1, n_test=1)
    with pytest.raises(ValueError, match="needs"):
        build_training_set(system14, samples14, config, n_workers=1)


def test_case_without_samples_is_rejected(data_dir):
    with pytest.raises(FileNotFoundError, match="no sample data"):
        load_samples(118, data_dir)


def test_csv_cache_keeps_every_row_and_refreshes_after_edit(tmp_path):
    csv_path = tmp_path / "values.csv"
    csv_path.write_text("1.5,2.5\n3.5,4.5\n")

    first = _read_matrix(csv_path)
    assert (tmp_path / ".cache" / f"values.v{CACHE_VERSION}.npy").exists()
    np.testing.assert_array_equal(first, [[1.5, 2.5], [3.5, 4.5]])  # no header row
    np.testing.assert_array_equal(_read_matrix(csv_path), first)

    csv_path.write_text("9.0,8.0\n")
    later = csv_path.stat().st_mtime + 10
    os.utime(csv_path, (later, later))
    np.testing.assert_array_equal(_read_matrix(csv_path), [[9.0, 8.0]])


def test_kkt_multipliers_are_cached_between_runs(
    system14, data_dir, tmp_path, small_data_config, caplog
):
    shutil.copytree(
        data_dir / "case14",
        tmp_path / "case14",
        ignore=shutil.ignore_patterns(".cache"),
    )
    samples = load_samples(14, tmp_path)
    caplog.set_level(logging.INFO, logger="pigrid.data")

    first, _ = build_training_set(system14, samples, small_data_config, n_workers=1)
    assert "solving KKT multipliers" in caplog.text
    caplog.clear()
    second, _ = build_training_set(system14, samples, small_data_config, n_workers=1)

    assert "reusing cached KKT multipliers" in caplog.text
    np.testing.assert_array_equal(first.targets.balance, second.targets.balance)
