import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from PINNs.DenseCoreNetwork import DenseCoreNetwork


class PinnLayer(nn.Module):
    """Compute the network predictions and physics-informed KKT residual."""

    def __init__(self, simulation_parameters):
        super().__init__()

        self.n_bus = simulation_parameters["general"]["n_bus"]
        self.n_gbus = simulation_parameters["general"]["n_gbus"]
        self.n_lbus = simulation_parameters["general"]["n_lbus"]
        self.n_line = simulation_parameters["general"]["n_line"]
        self.g_bus = np.asarray(
            simulation_parameters["general"]["g_bus"], dtype=np.int64
        )
        self.DenseCoreNetwork = DenseCoreNetwork(
            n_bus=self.n_bus,
            n_gbus=self.n_gbus,
            n_line=self.n_line,
            n_lbus=self.n_lbus,
            neurons_in_hidden_layers_V=simulation_parameters["training"][
                "neurons_in_hidden_layers_V"
            ],
            neurons_in_hidden_layers_G=simulation_parameters["training"][
                "neurons_in_hidden_layers_G"
            ],
            neurons_in_hidden_layers_Lg=simulation_parameters["training"][
                "neurons_in_hidden_layers_Lg"
            ],
        )

        true_system = simulation_parameters["true_system"]
        self._register_buffer("Gen_max", true_system["Gen_max"])
        self._register_buffer("Gen_min", true_system["Gen_min"])
        self._register_buffer("Map_g", true_system["Map_g"])
        self._register_buffer("Map_L", true_system["Map_L"])
        self._register_buffer("L_limit", true_system["L_limit"])
        self._register_buffer("L_limit_mask", true_system["L_limit"] > 0)
        self._register_buffer("Y", true_system["Y"])
        self._register_buffer("Yconj", true_system["Yconj"])
        self._register_buffer("Ybr", true_system["Ybr"])
        self._register_buffer("IM", true_system["IM"])

        self.Vmax = float(true_system["Vmax"])
        self.Vmin = float(true_system["Vmin"])
        c_pg = torch.tensor(true_system["C_Pg"], dtype=torch.float32)
        self.register_buffer(
            "generation_cost",
            torch.cat((c_pg, torch.zeros_like(c_pg)), dim=1),
        )

        lg_max = simulation_parameters["Lg_Max"]
        for index, value in enumerate(lg_max):
            self._register_buffer(f"Lg_Max_{index}", value)

    def _register_buffer(self, name, value):
        tensor = torch.tensor(value, dtype=torch.float32)
        self.register_buffer(name, tensor)

    @property
    def Lg_Max(self):
        return tuple(getattr(self, f"Lg_Max_{index}") for index in range(6))

    def _get_power_flow_errors(self, Volt, P_Gens, P_Loads):
        net_injection = (P_Loads @ self.Map_L) - (P_Gens @ self.Map_g)
        real_products = Volt * (Volt @ self.Y.t())
        imaginary_products = Volt * (Volt @ self.Yconj.t())

        active_power = (
            real_products[:, : self.n_bus - 1]
            + real_products[:, self.n_bus : 2 * self.n_bus - 1]
            + net_injection[:, : self.n_bus - 1]
        )
        reactive_power = (
            imaginary_products[:, : self.n_bus - 1]
            + imaginary_products[:, self.n_bus : 2 * self.n_bus - 1]
            + net_injection[:, self.n_bus : 2 * self.n_bus - 1]
        )
        return active_power, reactive_power

    def Get_KKT_error(
        self,
        Volt,
        P_Gens,
        P_Loads,
        n_o_l_p,
        n_o_mu_g_u,
        n_o_mu_g_d,
        n_o_mu_v_u,
        n_o_mu_v_d,
        n_o_mu_i_u,
    ):
        reference_bus = int(self.g_bus[0]) - 1
        KKT_error = torch.abs(Volt[:, self.n_bus + reference_bus])

        if self.n_bus > 1:
            active_power, reactive_power = self._get_power_flow_errors(
                Volt, P_Gens, P_Loads
            )
            KKT_error = KKT_error + torch.sum(torch.abs(active_power), dim=1)
            KKT_error = KKT_error + torch.sum(torch.abs(reactive_power), dim=1)

        KKT_error = KKT_error + torch.sum(
            F.relu(P_Gens - self.Gen_max), dim=1
        )
        KKT_error = KKT_error + torch.sum(
            F.relu(self.Gen_min - P_Gens), dim=1
        )

        voltage_magnitude_squared = (
            Volt[:, : self.n_bus].square()
            + Volt[:, self.n_bus : 2 * self.n_bus].square()
        )
        KKT_error = KKT_error + torch.sum(
            F.relu(voltage_magnitude_squared - self.Vmax**2), dim=1
        )
        KKT_error = KKT_error + torch.sum(
            F.relu(self.Vmin**2 - voltage_magnitude_squared), dim=1
        )

        branch_current = Volt @ self.IM.t() @ self.Ybr.t()
        branch_current_squared = (
            branch_current[:, : self.n_line].square()
            + branch_current[:, self.n_line : 2 * self.n_line].square()
        )
        line_flow_residual = (
            branch_current_squared - self.L_limit.square()
        )
        KKT_error = KKT_error + torch.sum(
            F.relu(line_flow_residual) * self.L_limit_mask, dim=1
        )

        KKT_error = KKT_error + torch.sum(
            torch.abs(n_o_mu_g_u * (P_Gens - self.Gen_max)), dim=1
        ) / self.n_gbus
        KKT_error = KKT_error + torch.sum(
            torch.abs(n_o_mu_g_d * (self.Gen_min - P_Gens)), dim=1
        ) / self.n_gbus
        KKT_error = KKT_error + torch.sum(
            torch.abs(
                n_o_mu_v_u
                * (voltage_magnitude_squared - self.Vmax**2)
            ),
            dim=1,
        )
        KKT_error = KKT_error + torch.sum(
            torch.abs(
                n_o_mu_v_d
                * (self.Vmin**2 - voltage_magnitude_squared)
            ),
            dim=1,
        )
        line_dual_residual = (
            n_o_mu_i_u * line_flow_residual * self.L_limit_mask
            + n_o_mu_i_u * (1 - self.L_limit_mask)
        )
        KKT_error = KKT_error + torch.sum(
            torch.abs(line_dual_residual), dim=1
        )

        generation_stationarity = (
            n_o_mu_g_u * self.Lg_Max[1]
            - n_o_mu_g_d * self.Lg_Max[2]
            + (n_o_l_p * self.Lg_Max[0]) @ self.Map_g.t()
            - self.generation_cost
        )
        KKT_error = KKT_error + torch.sum(
            torch.abs(generation_stationarity), dim=1
        )

        KKT_error = KKT_error + torch.sum(F.relu(-n_o_mu_g_u), dim=1)
        KKT_error = KKT_error + torch.sum(F.relu(-n_o_mu_g_d), dim=1)
        KKT_error = KKT_error + torch.sum(F.relu(-n_o_mu_v_u), dim=1)
        KKT_error = KKT_error + torch.sum(F.relu(-n_o_mu_v_d), dim=1)
        KKT_error = KKT_error + torch.sum(F.relu(-n_o_mu_i_u), dim=1)

        return KKT_error.unsqueeze(-1)

    def forward(self, inputs):
        parameter = next(self.parameters())
        load_values = torch.as_tensor(
            inputs, dtype=parameter.dtype, device=parameter.device
        )
        outputs = self.DenseCoreNetwork(load_values)
        KKT_error = self.Get_KKT_error(
            outputs[0], outputs[1], load_values, *outputs[2:]
        )
        return (*outputs, KKT_error)

    def call(self, inputs, **kwargs):
        return self.forward(inputs)
