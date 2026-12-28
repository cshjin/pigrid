# -*- coding: utf-8 -*-
"""
Created on Mon Feb  1 14:12:38 2021

@author: Rahul N
"""

import torch
from torch import nn
from torch_geometric.nn import Linear


class DenseCoreNetwork(nn.Module):
    """
    Core neural network with voltage, generation, and dual-variable branches.
    """

    def __init__(
        self,
        n_bus,
        n_gbus,
        n_line,
        neurons_in_hidden_layers_V,
        neurons_in_hidden_layers_G,
        neurons_in_hidden_layers_Lg,
        n_lbus=None,
    ):
        super().__init__()

        if n_lbus is None:
            n_lbus = n_bus
        input_features = 2 * n_lbus

        # Hidden layers V
        self.hidden_layer_V_0 = self._linear(
            input_features, neurons_in_hidden_layers_V[0]
        )
        self.hidden_layer_V_1 = self._linear(
            neurons_in_hidden_layers_V[0], neurons_in_hidden_layers_V[1]
        )
        self.hidden_layer_V_2 = self._linear(
            neurons_in_hidden_layers_V[1], neurons_in_hidden_layers_V[2]
        )
        self.dense_output_layer_V = self._linear(
            neurons_in_hidden_layers_V[2], 2 * n_bus
        )

        # Hidden layers G
        self.hidden_layer_G_0 = self._linear(
            input_features, neurons_in_hidden_layers_G[0]
        )
        self.hidden_layer_G_1 = self._linear(
            neurons_in_hidden_layers_G[0], neurons_in_hidden_layers_G[1]
        )
        self.hidden_layer_G_2 = self._linear(
            neurons_in_hidden_layers_G[1], neurons_in_hidden_layers_G[2]
        )
        self.dense_output_layer_PQ = self._linear(
            neurons_in_hidden_layers_G[2], 2 * n_gbus
        )

        # Hidden layers Lg (dual variables)
        self.hidden_layer_Lg_0 = self._linear(
            input_features, neurons_in_hidden_layers_Lg[0]
        )
        self.hidden_layer_Lg_1 = self._linear(
            neurons_in_hidden_layers_Lg[0], neurons_in_hidden_layers_Lg[1]
        )
        self.hidden_layer_Lg_2 = self._linear(
            neurons_in_hidden_layers_Lg[1], neurons_in_hidden_layers_Lg[2]
        )
        self.dense_output_layer_l_p = self._linear(
            neurons_in_hidden_layers_Lg[2], 2 * n_bus
        )
        self.dense_output_layer_mu_g_u = self._linear(
            neurons_in_hidden_layers_Lg[2], 2 * n_gbus
        )
        self.dense_output_layer_mu_g_d = self._linear(
            neurons_in_hidden_layers_Lg[2], 2 * n_gbus
        )
        self.dense_output_layer_mu_v_u = self._linear(
            neurons_in_hidden_layers_Lg[2], n_bus
        )
        self.dense_output_layer_mu_v_d = self._linear(
            neurons_in_hidden_layers_Lg[2], n_bus
        )
        self.dense_output_layer_mu_i_u = self._linear(
            neurons_in_hidden_layers_Lg[2], n_line
        )

    @staticmethod
    def _linear(in_channels, out_channels):
        layer = Linear(in_channels, out_channels)
        nn.init.xavier_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer

    def forward(self, inputs):
        x_power = torch.as_tensor(
            inputs,
            dtype=next(self.parameters()).dtype,
            device=next(self.parameters()).device,
        )

        hidden_layer_V_0_output = torch.relu(self.hidden_layer_V_0(x_power))
        hidden_layer_V_1_output = torch.relu(
            self.hidden_layer_V_1(hidden_layer_V_0_output)
        )
        hidden_layer_V_2_output = torch.relu(
            self.hidden_layer_V_2(hidden_layer_V_1_output)
        )
        n_o_v = self.dense_output_layer_V(hidden_layer_V_2_output)

        hidden_layer_G_0_output = torch.relu(self.hidden_layer_G_0(x_power))
        hidden_layer_G_1_output = torch.relu(
            self.hidden_layer_G_1(hidden_layer_G_0_output)
        )
        hidden_layer_G_2_output = torch.relu(
            self.hidden_layer_G_2(hidden_layer_G_1_output)
        )
        n_o_pq = self.dense_output_layer_PQ(hidden_layer_G_2_output)

        hidden_layer_Lg_0_output = torch.relu(self.hidden_layer_Lg_0(x_power))
        hidden_layer_Lg_1_output = torch.relu(
            self.hidden_layer_Lg_1(hidden_layer_Lg_0_output)
        )
        hidden_layer_Lg_2_output = torch.relu(
            self.hidden_layer_Lg_2(hidden_layer_Lg_1_output)
        )
        n_o_l_p = self.dense_output_layer_l_p(hidden_layer_Lg_2_output)
        n_o_mu_g_u = self.dense_output_layer_mu_g_u(hidden_layer_Lg_2_output)
        n_o_mu_g_d = self.dense_output_layer_mu_g_d(hidden_layer_Lg_2_output)
        n_o_mu_v_u = self.dense_output_layer_mu_v_u(hidden_layer_Lg_2_output)
        n_o_mu_v_d = self.dense_output_layer_mu_v_d(hidden_layer_Lg_2_output)
        n_o_mu_i_u = self.dense_output_layer_mu_i_u(hidden_layer_Lg_2_output)

        return (
            n_o_v,
            n_o_pq,
            n_o_l_p,
            n_o_mu_g_u,
            n_o_mu_g_d,
            n_o_mu_v_u,
            n_o_mu_v_d,
            n_o_mu_i_u,
        )

    def call_inference(self, inputs, **kwargs):
        return self.forward(inputs)
