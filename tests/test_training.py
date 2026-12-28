import numpy as np
import pytest
import torch

from pigrid.config import ModelConfig, TrainConfig
from pigrid.data import SampleSet
from pigrid.model import PinnModel
from pigrid.terms import OpfTerms
from pigrid.training import (
    Trainer,
    loss_weights,
    relative_error_percent,
    weighted_l1_loss,
)


@pytest.fixture
def trainer(system14, small_training_set, small_data_config):
    _, scale = small_training_set
    torch.manual_seed(0)
    model = PinnModel(system14, scale, ModelConfig())
    return Trainer(model, loss_weights(small_data_config, TrainConfig()))


def test_loss_weights_follow_the_paper(small_data_config):
    weights = loss_weights(
        small_data_config, TrainConfig(dual_weight=2, residual_weight=3)
    )

    assert weights.voltage == weights.generation == 200 / 120
    assert weights.balance == weights.line_up == pytest.approx(2e-6)
    assert weights.residual == pytest.approx(3e-5)


def test_weighted_loss_is_a_weighted_sum_of_mean_absolute_errors():
    ones = OpfTerms(*[torch.ones(2, 3)] * 9)
    zeros = OpfTerms(*[torch.zeros(2, 3)] * 9)
    weights = OpfTerms(*range(1, 10))
    assert weighted_l1_loss(ones, zeros, weights).item() == sum(range(1, 10))


def test_relative_error_percent():
    assert relative_error_percent(np.array([10.0, 10.0]), np.array([9.0, 11.0])) == 10.0


def test_fit_reduces_the_loss(trainer, small_training_set):
    train, _ = small_training_set
    history = trainer.fit(train, epochs=25, batch_size=20)

    assert len(history) == 25
    assert np.isfinite(history).all()
    assert history[-1] < history[0]


def test_fit_is_reproducible_with_a_seed(
    system14, small_training_set, small_data_config
):
    train, scale = small_training_set

    def run():
        torch.manual_seed(3)
        model = PinnModel(system14, scale, ModelConfig())
        trainer = Trainer(model, loss_weights(small_data_config, TrainConfig()))
        return trainer.fit(train, epochs=3, batch_size=25)

    assert run() == run()


def test_fit_logs_progress_with_eta(trainer, small_training_set, caplog):
    train, _ = small_training_set
    with caplog.at_level("INFO", logger="pigrid.training"):
        trainer.fit(train, epochs=4, batch_size=50, log_every=2)

    messages = [r.getMessage() for r in caplog.records]
    assert [m.split()[1] for m in messages] == ["1/4", "2/4", "4/4"]
    assert all("eta" in m for m in messages)


def test_evaluate_does_not_depend_on_batch_size(trainer, small_training_set):
    train, _ = small_training_set
    small = trainer.evaluate(train, batch_size=7)
    large = trainer.evaluate(train, batch_size=10_000)
    assert small == pytest.approx(large, rel=1e-5)


def test_predict_returns_one_array_per_term(trainer, small_training_set):
    train, _ = small_training_set
    predictions = trainer.predict(train, batch_size=33)

    assert isinstance(predictions, OpfTerms)
    for prediction, target in zip(predictions, train.targets, strict=True):
        assert prediction.shape == target.shape
        assert isinstance(prediction, np.ndarray)


def test_batched_double_precision_matches_direct_inference(
    system14, small_training_set, small_data_config
):
    train, scale = small_training_set
    model = PinnModel(system14, scale).double()
    trainer = Trainer(model, loss_weights(small_data_config, TrainConfig()))
    subset = SampleSet(train.loads[:4], train.labeled[:4], train.targets)

    batched = trainer.predict(subset, batch_size=1)
    with torch.no_grad():
        direct = model(
            torch.as_tensor(subset.loads, dtype=torch.float64),
            torch.as_tensor(subset.labeled, dtype=torch.float64),
        )
    for got, want in zip(batched, direct, strict=True):
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-12, atol=1e-12)
