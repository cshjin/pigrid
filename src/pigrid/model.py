"""Physics-informed network: a three-branch MLP plus the KKT residual.

:class:`OpfNetwork` predicts a candidate OPF solution, :class:`KKTResidual`
measures how far it is from satisfying the optimality conditions, and
:class:`PinnModel` combines both.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pigrid.config import ModelConfig
from pigrid.system import PowerSystem
from pigrid.terms import DualScale, OpfTerms


def _linear(n_in: int, n_out: int) -> nn.Linear:
    """Linear layer with Xavier-normal weights and zero bias."""
    layer = nn.Linear(n_in, n_out)
    nn.init.xavier_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _trunk(n_in: int, hidden: tuple[int, ...]) -> nn.Sequential:
    """Stack of ``Linear -> ReLU`` blocks with the given hidden widths."""
    layers: list[nn.Module] = []
    for width in hidden:
        layers += [_linear(n_in, width), nn.ReLU()]
        n_in = width
    return nn.Sequential(*layers)


class OpfNetwork(nn.Module):
    """Maps a load scenario to voltages, generation and normalised multipliers.

    Three MLP branches share the input: one for voltages, one for generation,
    and a shared trunk with six output heads for the multipliers.

    Attributes:
        voltage: Branch predicting ``[Re(V); Im(V)]``.
        generation: Branch predicting ``[P_g; Q_g]``.
        dual_trunk: Hidden layers shared by all multiplier heads.
        dual_heads: One output layer per multiplier block.
    """

    def __init__(self, system: PowerSystem, config: ModelConfig = ModelConfig()):
        """Build the branches for ``system``.

        Args:
            system: Defines the input and output dimensions.
            config: Hidden-layer widths.
        """
        super().__init__()
        n_in = 2 * system.n_load
        n, g, line = system.n_bus, system.n_gen, system.n_line
        v, p, d = config.hidden_voltage, config.hidden_generation, config.hidden_dual

        self.voltage = nn.Sequential(*_trunk(n_in, v), _linear(v[-1], 2 * n))
        self.generation = nn.Sequential(*_trunk(n_in, p), _linear(p[-1], 2 * g))
        self.dual_trunk = _trunk(n_in, d)
        dual_widths = (2 * n, 2 * g, 2 * g, n, n, line)
        self.dual_heads = nn.ModuleList(_linear(d[-1], w) for w in dual_widths)

    def forward(self, loads: torch.Tensor) -> OpfTerms:
        """Predict a solution.

        Args:
            loads: ``(N, 2D)`` active and reactive loads.

        Returns:
            The eight predicted terms; ``residual`` is ``None``.
        """
        shared = self.dual_trunk(loads)
        return OpfTerms(
            self.voltage(loads),
            self.generation(loads),
            *(head(shared) for head in self.dual_heads),
            residual=None,
        )


class KKTResidual(nn.Module):
    """Violation of the OPF optimality conditions for a predicted solution.

    Sums the absolute violation of power balance, the voltage / generation /
    line limits, complementary slackness, dual feasibility and generator
    stationarity. It is zero exactly for a KKT point. All network matrices are
    stored as buffers, so the module follows ``.to(device)`` / ``.double()``.
    """

    def __init__(self, system: PowerSystem, dual_scale: DualScale):
        """Store the network model of ``system`` as constant buffers.

        Args:
            system: The power system.
            dual_scale: Normalisation used for the multiplier targets, needed to
                de-normalise the predicted multipliers.
        """
        super().__init__()
        self.n_bus, self.n_gen, self.n_line = system.n_bus, system.n_gen, system.n_line
        self.ref_bus = int(system.gen_bus[0]) - 1
        self.v_min_sq = system.v_min**2
        self.v_max_sq = system.v_max**2

        def buffer(name: str, value) -> None:
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))

        buffer("gen_max", system.gen_max)
        buffer("gen_min", system.gen_min)
        buffer("gen_map", system.gen_map)
        buffer("load_map", system.load_map)
        buffer("y_bus_t", system.y_bus.T)
        buffer("y_conj_t", system.y_conj.T)
        buffer("branch_current_map", (system.y_branch @ system.incidence).T)
        buffer("line_limit_sq", system.line_limit**2)
        buffer("line_limited", system.line_limit > 0)
        zeros = np.zeros(system.n_gen)
        buffer("gen_cost", np.concatenate([system.gen_cost, zeros]))
        buffer("gen_cost_quad", np.concatenate([system.gen_cost_quad, zeros]))
        for name, value in zip(dual_scale._fields, dual_scale, strict=True):
            buffer(f"scale_{name}", value)

    def forward(
        self, volt: torch.Tensor, gen: torch.Tensor, loads: torch.Tensor, mu: OpfTerms
    ) -> torch.Tensor:
        """Compute the residual of a batch of predicted solutions.

        Args:
            volt: ``(N, 2n)`` predicted real and imaginary voltages.
            gen: ``(N, 2G)`` predicted active and reactive generation.
            loads: ``(N, 2D)`` active and reactive loads.
            mu: Predicted (normalised) multipliers; other fields are ignored.

        Returns:
            ``(N, 1)`` non-negative residual per sample.
        """
        n = self.n_bus
        injection = loads @ self.load_map - gen @ self.gen_map

        # Power balance at every bus except the last, plus a fixed reference angle.
        real_flow = volt * (volt @ self.y_bus_t)
        imag_flow = volt * (volt @ self.y_conj_t)
        active = real_flow[:, : n - 1] + real_flow[:, n : 2 * n - 1]
        reactive = imag_flow[:, : n - 1] + imag_flow[:, n : 2 * n - 1]
        active = active + injection[:, : n - 1]
        reactive = reactive + injection[:, n : 2 * n - 1]
        total = volt[:, n + self.ref_bus].abs()
        total = total + active.abs().sum(1) + reactive.abs().sum(1)

        gen_over = gen - self.gen_max
        gen_under = self.gen_min - gen
        total = total + F.relu(gen_over).sum(1) + F.relu(gen_under).sum(1)

        magnitude_sq = volt[:, :n].square() + volt[:, n : 2 * n].square()
        volt_over = magnitude_sq - self.v_max_sq
        volt_under = self.v_min_sq - magnitude_sq
        total = total + F.relu(volt_over).sum(1) + F.relu(volt_under).sum(1)

        current = volt @ self.branch_current_map
        line_flow = (
            current[:, : self.n_line].square() + current[:, self.n_line :].square()
        )
        line_over = line_flow - self.line_limit_sq
        total = total + (F.relu(line_over) * self.line_limited).sum(1)

        # Complementary slackness.
        total = total + (mu.gen_up * gen_over).abs().sum(1) / self.n_gen
        total = total + (mu.gen_dn * gen_under).abs().sum(1) / self.n_gen
        total = total + (mu.volt_up * volt_over).abs().sum(1)
        total = total + (mu.volt_dn * volt_under).abs().sum(1)
        line_slack = mu.line_up * line_over * self.line_limited
        line_slack = line_slack + mu.line_up * (1 - self.line_limited)
        total = total + line_slack.abs().sum(1)

        # Stationarity with respect to generation (multipliers de-normalised).
        stationarity = (
            mu.gen_up * self.scale_gen_up
            - mu.gen_dn * self.scale_gen_dn
            + (mu.balance * self.scale_balance) @ self.gen_map.T
            - (self.gen_cost + 2 * self.gen_cost_quad * gen)
        )
        total = total + stationarity.abs().sum(1)

        # Dual feasibility: all inequality multipliers are non-negative.
        for multiplier in (mu.gen_up, mu.gen_dn, mu.volt_up, mu.volt_dn, mu.line_up):
            total = total + F.relu(-multiplier).sum(1)
        return total.unsqueeze(-1)


class PinnModel(nn.Module):
    """Network predictions masked to the measured samples, plus the KKT residual.

    ``labeled`` is 1 for samples with measured solutions and 0 for collocation
    points; masking zeroes the data-fitting outputs on collocation points, where
    their targets are zero, while the residual is evaluated on every sample.

    Attributes:
        network: The prediction network.
        kkt_residual: The physics term evaluated on the raw predictions.
    """

    def __init__(
        self,
        system: PowerSystem,
        dual_scale: DualScale,
        config: ModelConfig = ModelConfig(),
    ):
        """Create the model.

        Args:
            system: The power system.
            dual_scale: Normalisation of the multiplier targets.
            config: Network architecture.
        """
        super().__init__()
        self.network = OpfNetwork(system, config)
        self.kkt_residual = KKTResidual(system, dual_scale)

    def forward(self, loads: torch.Tensor, labeled: torch.Tensor) -> OpfTerms:
        """Predict and evaluate the physics residual.

        Args:
            loads: ``(N, 2D)`` active and reactive loads.
            labeled: ``(N, 1)`` flag, 1 for measured samples and 0 for
                collocation points.

        Returns:
            All terms; the data-fitting ones are zeroed where ``labeled`` is 0.
        """
        raw = self.network(loads)
        residual = self.kkt_residual(raw.voltage, raw.generation, loads, raw)
        masked = (term * labeled for term in raw[:-1])
        return OpfTerms(*masked, residual=residual)

    @property
    def generator_layers(self) -> list[nn.Linear]:
        """Linear layers of the generation branch, input to output."""
        return [m for m in self.network.generation if isinstance(m, nn.Linear)]
