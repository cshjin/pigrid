import json

import numpy as np
import pytest

pytest.importorskip("casadi")

from pigrid import DataConfig, RunConfig, TrainConfig, train  # noqa: E402
from pigrid.data import load_samples  # noqa: E402
from pigrid.generate import (  # noqa: E402
    GenerateConfig,
    generate_case,
    generate_samples,
    latin_hypercube,
    sample_loads,
)
from pigrid.matpower import load_matpower, to_power_system  # noqa: E402
from pigrid.system import PowerSystem  # noqa: E402

from .conftest import FIXTURES  # noqa: E402


@pytest.fixture(scope="module")
def tiny_case():
    return load_matpower(FIXTURES / "tiny3.m")


def test_latin_hypercube_puts_one_point_in_every_bin():
    n = 50
    unit = latin_hypercube(n, 4, np.random.default_rng(0))

    assert unit.shape == (n, 4)
    assert ((unit >= 0) & (unit < 1)).all()
    for column in unit.T:
        assert sorted((column * n).astype(int)) == list(range(n))


def test_sampled_loads_stay_in_range_and_follow_the_seed():
    nominal = np.array([10.0, -4.0, 0.0])
    loads = sample_loads(nominal, 200, 0.6, 1.0, np.random.default_rng(3))
    again = sample_loads(nominal, 200, 0.6, 1.0, np.random.default_rng(3))

    np.testing.assert_array_equal(loads, again)
    ratio = loads[:, :2] / nominal[:2]
    assert ((ratio >= 0.6) & (ratio <= 1.0)).all()
    assert not loads[:, 2].any()  # zero demand stays zero


def test_generate_samples_returns_the_requested_count(tiny_case):
    system, meta = to_power_system(tiny_case)
    nominal = np.array(meta["nominal_load"]) / meta["base_mva"]
    config = GenerateConfig(n_samples=30, workers=1, chunk_size=10)

    samples = generate_samples(system, nominal, config)
    again = generate_samples(system, nominal, config)

    assert samples.loads.shape == (30, 4)
    assert samples.generation.shape == (30, 6)
    assert samples.voltage.shape == (30, 6)
    assert samples.n_failed == 0
    np.testing.assert_array_equal(samples.voltage, again.voltage)


def test_infeasible_scenarios_are_replaced(tiny_case):
    system, meta = to_power_system(tiny_case)
    nominal = np.array(meta["nominal_load"]) / meta["base_mva"]
    config = GenerateConfig(n_samples=30, load_low=0.8, load_high=3.0, workers=1)

    samples = generate_samples(system, nominal, config)

    assert len(samples.loads) == 30
    assert samples.n_failed > 0


def test_hopeless_load_range_raises(tiny_case):
    system, meta = to_power_system(tiny_case)
    nominal = np.array(meta["nominal_load"]) / meta["base_mva"]
    config = GenerateConfig(n_samples=5, load_low=20, load_high=30, workers=1)
    with pytest.raises(RuntimeError, match="narrower load range"):
        generate_samples(system, nominal, config)


@pytest.fixture(scope="module")
def generated_dir(tiny_case, tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    config = GenerateConfig(n_samples=80, workers=1)
    generate_case(tiny_case, data_dir, config=config)
    return data_dir


def test_generated_case_has_every_file(generated_dir):
    case_dir = generated_dir / "tiny3"
    files = {p.name for p in case_dir.iterdir()}
    assert files == {
        "bus.csv", "gen.csv", "incidence.csv", "line_limit.csv", "meta.json",
        "samples", "y_branch.csv", "y_bus.csv", "y_conj.csv",
    }  # fmt: skip
    assert {p.name for p in (case_dir / "samples").iterdir()} == {
        "loads.csv", "generation.csv", "voltage.csv",
    }  # fmt: skip

    meta = json.loads((case_dir / "meta.json").read_text())
    assert meta["source"] == "tiny3"
    assert meta["generation"]["n_samples"] == 80
    assert meta["generation"]["seed"] == 0


def test_generated_case_loads_through_the_regular_readers(generated_dir):
    system = PowerSystem.load("tiny3", generated_dir)
    samples = load_samples("tiny3", generated_dir)

    assert (system.n_bus, system.n_gen, system.n_load, system.n_line) == (3, 3, 2, 3)
    assert samples.loads.shape == (80, 4)  # first row is data, not a header
    assert samples.generation.shape == (80, 6)
    assert samples.voltage.shape == (80, 6)


def test_existing_samples_are_protected(generated_dir, tiny_case):
    with pytest.raises(FileExistsError, match="overwrite"):
        generate_case(tiny_case, generated_dir, config=GenerateConfig(n_samples=5))


def test_custom_name_is_used_for_the_folder(tiny_case, tmp_path):
    config = GenerateConfig(n_samples=10, workers=1)
    case_dir = generate_case(tiny_case, tmp_path, name="mini", config=config)
    assert case_dir == tmp_path / "mini"
    assert PowerSystem.load("mini", tmp_path).n_bus == 3


def test_training_runs_on_a_generated_case(generated_dir):
    config = RunConfig(
        data=DataConfig(n_data_points=40, n_collocation=20, n_test=20),
        train=TrainConfig(epochs=3, batch_size=20),
        kkt_workers=1,
    )
    result = train("tiny3", data_dir=generated_dir, config=config)

    assert len(result.history) == 3
    assert np.isfinite(list(result.metrics.values())).all()
