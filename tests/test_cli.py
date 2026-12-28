import json

import numpy as np
import pytest

from pigrid.cli import main

SMALL_RUN = [
    "train",
    "--case", "14", "--epochs", "2", "--batch-size", "25",
    "--n-data", "100", "--n-collocation", "50", "--n-test", "30",
    "--workers", "1",
]  # fmt: skip


def run(data_dir, output_dir, *extra):
    return main(
        [
            *SMALL_RUN,
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            *extra,
        ]
    )


def test_run_writes_all_artifacts(data_dir, tmp_path):
    assert run(data_dir, tmp_path) == 0

    expected = {"model.pt", "config.json", "metrics.json"}
    expected |= {f"{kind}_p_{i}.csv" for kind in "Wb" for i in range(4)}
    expected |= {
        f"{kind}_{split}.csv"
        for kind in ("features", "labels")
        for split in ("train", "test")
    }
    assert {p.name for p in tmp_path.iterdir()} == expected

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert set(metrics) == {
        "final_train_loss", "test_loss", "voltage_error_percent", "train_seconds",
    }  # fmt: skip
    assert json.loads((tmp_path / "config.json").read_text())["case"] == "case14"


def test_exports_have_the_documented_shapes(data_dir, tmp_path):
    run(data_dir, tmp_path)

    assert np.loadtxt(tmp_path / "W_p_0.csv", delimiter=",").shape == (22, 20)
    assert np.loadtxt(tmp_path / "W_p_3.csv", delimiter=",").shape == (20, 10)
    assert np.loadtxt(tmp_path / "b_p_3.csv", delimiter=",").shape == (10,)
    assert np.loadtxt(tmp_path / "features_train.csv", delimiter=",").shape == (100, 22)
    assert np.loadtxt(tmp_path / "labels_test.csv", delimiter=",").shape == (30, 10)


def test_same_seed_gives_same_metrics(data_dir, tmp_path):
    run(data_dir, tmp_path / "a", "--seed", "1")
    run(data_dir, tmp_path / "b", "--seed", "1")

    losses = [
        json.loads((tmp_path / d / "metrics.json").read_text())["test_loss"]
        for d in "ab"
    ]
    assert losses[0] == losses[1]


@pytest.mark.parametrize(
    ("case", "message"),
    [(7, "No data for case 7"), (118, "Cases with sample data: case14, case39")],
)
def test_unusable_case_exits_with_a_one_line_error(
    case, message, data_dir, tmp_path, capsys
):
    argv = ["train", "--case", str(case), "--data-dir", str(data_dir)]
    with pytest.raises(SystemExit) as exit_info:
        main([*argv, "--output-dir", str(tmp_path)])

    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert message in error
    assert "Traceback" not in error


def test_generate_without_casadi_fails_before_doing_any_work(
    data_dir, tmp_path, capsys, monkeypatch
):
    import builtins

    real_import = builtins.__import__

    def no_casadi(name, *args, **kwargs):
        if name == "casadi":
            raise ImportError("No module named 'casadi'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_casadi)
    argv = ["generate", "--matpower", "missing.m", "--data-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert "pip install casadi" in error
    assert "missing.m" not in error  # it never got as far as reading the file


def test_resolve_device_handles_auto_and_invalid_names():
    import torch

    from pigrid.pipeline import resolve_device

    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type == (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_device("quantum")


def test_requesting_cuda_without_a_gpu_is_a_clear_error(monkeypatch):
    import torch

    from pigrid.pipeline import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="no GPU"):
        resolve_device("cuda")


def test_training_on_a_gpu_writes_a_cpu_checkpoint(data_dir, tmp_path):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU visible")
    assert run(data_dir, tmp_path, "--device", "cuda") == 0

    state = torch.load(tmp_path / "model.pt", map_location="cpu")
    assert {tensor.device.type for tensor in state.values()} == {"cpu"}
    assert np.loadtxt(tmp_path / "W_p_0.csv", delimiter=",").shape == (22, 20)
