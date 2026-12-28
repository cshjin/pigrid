import numpy as np
import pytest
import torch

from pigrid.config import ModelConfig
from pigrid.model import KKTResidual, OpfNetwork, PinnModel
from pigrid.terms import OpfTerms


@pytest.fixture
def model(system14, unit_scale):
    torch.manual_seed(0)
    return PinnModel(system14, unit_scale, ModelConfig())


def random_inputs(system, n_samples=6, dtype=torch.float32):
    loads = torch.rand(n_samples, 2 * system.n_load, dtype=dtype)
    labeled = torch.tensor([[1.0], [0.0]] * (n_samples // 2), dtype=dtype)
    return loads, labeled


def test_network_output_shapes(system14):
    outputs = OpfNetwork(system14)(torch.zeros(4, 2 * system14.n_load))
    n, g, line = system14.n_bus, system14.n_gen, system14.n_line

    widths = [t.shape[1] for t in outputs[:-1]]
    assert widths == [2 * n, 2 * g, 2 * n, 2 * g, 2 * g, n, n, line]
    assert outputs.residual is None


def test_biases_start_at_zero_and_weights_are_not(system14):
    network = OpfNetwork(system14)
    for name, parameter in network.named_parameters():
        if name.endswith("bias"):
            assert not parameter.any()
        else:
            assert parameter.abs().sum() > 0


def test_collocation_points_zero_the_data_terms(model, system14):
    loads, labeled = random_inputs(system14)
    outputs = model(loads, labeled)

    for term in outputs[:-1]:
        assert not term[labeled[:, 0] == 0].any()
        assert term[labeled[:, 0] == 1].abs().sum() > 0
    assert (outputs.residual > 0).all()  # evaluated on every sample


def test_residual_is_finite_and_non_negative(model, system14):
    loads, labeled = random_inputs(system14)
    residual = model(loads, labeled).residual
    assert residual.shape == (6, 1)
    assert torch.isfinite(residual).all()
    assert (residual >= 0).all()


def test_residual_vanishes_for_a_consistent_solution(system14, samples14, unit_scale):
    """A no-limit-violation solution has a small residual versus a random one."""
    residual = KKTResidual(system14, unit_scale)
    volt = torch.as_tensor(samples14.voltage[:4], dtype=torch.float32)
    gen = torch.as_tensor(samples14.generation[:4], dtype=torch.float32)
    loads = torch.as_tensor(samples14.loads[:4], dtype=torch.float32)
    zeros = OpfTerms(
        *[None] * 2, *(torch.zeros(4, w) for w in (28, 10, 10, 14, 14, 20)), None
    )

    solved = residual(volt, gen, loads, zeros)
    scrambled = residual(volt.flip(0), gen, loads, zeros)
    assert solved.max() < scrambled.min()


def test_buffers_follow_dtype_conversion(model, system14):
    model.double()
    loads, labeled = random_inputs(system14, dtype=torch.float64)
    outputs = model(loads, labeled)
    assert all(t.dtype == torch.float64 for t in outputs)
    assert {p.dtype for p in model.parameters()} == {torch.float64}
    assert model.kkt_residual.y_bus_t.dtype == torch.float64


def test_generator_layers_are_the_generation_branch(model, system14):
    layers = model.generator_layers
    assert len(layers) == 4
    assert layers[0].in_features == 2 * system14.n_load
    assert layers[-1].out_features == 2 * system14.n_gen


def test_state_dict_round_trip(model, system14, unit_scale):
    restored = PinnModel(system14, unit_scale)
    restored.load_state_dict(model.state_dict())
    loads, labeled = random_inputs(system14)
    for a, b in zip(model(loads, labeled), restored(loads, labeled), strict=True):
        np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())
