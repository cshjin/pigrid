import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from PINNs.DenseCoreNetwork import DenseCoreNetwork
from PINNs.PinnLayer import PinnLayer
from PINNs.PinnModel import PinnModel
from PINNs.create_data import create_data
from PINNs.create_example_parameters import create_example_parameters
from PINNs.data_io import load_nn_array


def example_parameters():
    return {
        "general": {
            "n_bus": 2,
            "n_lbus": 2,
            "n_gbus": 1,
            "n_line": 1,
            "g_bus": np.array([1]),
        },
        "true_system": {
            "Gen_max": np.array([[1.0, 1.0]]),
            "Gen_min": np.array([[-1.0, -1.0]]),
            "Vmax": 1.1,
            "Vmin": 0.9,
            "L_limit": np.array([[1.0]]),
            "Y": np.zeros((4, 4)),
            "Yconj": np.zeros((4, 4)),
            "Ybr": np.zeros((2, 2)),
            "IM": np.zeros((2, 4)),
            "C_Pg": np.array([[1.0]]),
            "Map_g": np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ]
            ),
            "Map_L": np.eye(4),
        },
        "data_creation": {
            "n_data_points": 2,
            "n_collocation": 1,
            "n_test_data_points": 1,
        },
        "training": {
            "neurons_in_hidden_layers_V": [4, 4, 4],
            "neurons_in_hidden_layers_G": [3, 3, 3],
            "neurons_in_hidden_layers_Lg": [5, 5, 5],
        },
        "Lg_Max": [
            np.ones((1, 4)),
            np.ones((1, 2)),
            np.ones((1, 2)),
            np.ones((1, 2)),
            np.ones((1, 2)),
            np.ones((1, 1)),
        ],
    }


class Frame:
    def __init__(self, values):
        self.values = values

    def to_numpy(self):
        return self.values


class DataPreparationTest(unittest.TestCase):
    def test_ieee_14_bus_parameters_are_supported(self):
        parameters = create_example_parameters(14)

        self.assertEqual(parameters["general"]["n_bus"], 14)
        self.assertEqual(parameters["general"]["n_line"], 20)
        self.assertEqual(parameters["general"]["n_gbus"], 5)
        self.assertEqual(parameters["general"]["n_lbus"], 11)

    def test_nn_array_cache_matches_csv_and_refreshes_when_csv_changes(self):
        load_nn_array.cache_clear()
        self.addCleanup(load_nn_array.cache_clear)
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                data_dir = Path("Data_File") / "7"
                data_dir.mkdir(parents=True)
                csv_path = data_dir / "NN_input.csv"
                csv_path.write_text("a,b\n1.5,2.5\n3.5,4.5\n")

                first = load_nn_array(7, "NN_input")
                self.assertTrue((data_dir / ".cache" / "NN_input.npy").exists())
                np.testing.assert_array_equal(first, [[1.5, 2.5], [3.5, 4.5]])

                load_nn_array.cache_clear()
                np.testing.assert_array_equal(
                    load_nn_array(7, "NN_input"), first
                )

                csv_path.write_text("a,b\n9.0,8.0\n")
                future = csv_path.stat().st_mtime + 10
                os.utime(csv_path, (future, future))
                load_nn_array.cache_clear()
                np.testing.assert_array_equal(
                    load_nn_array(7, "NN_input"), [[9.0, 8.0]]
                )
            finally:
                os.chdir(original_directory)

    def test_dual_outputs_are_normalized_with_correct_shapes(self):
        inputs = np.ones((3, 4))
        voltages = np.ones((2, 4))
        generations = np.ones((2, 2))
        dual_values = np.arange(26, dtype=float).reshape(2, 13)

        def read_csv(path):
            frames = {
                "NN_input.csv": inputs,
                "NN_output_V.csv": voltages,
                "NN_output_PQ.csv": generations,
            }
            return Frame(frames[Path(path).name])

        parameters = {
            "general": {"n_bus": 2, "n_gbus": 1, "n_line": 1},
            "data_creation": {"n_data_points": 2, "n_collocation": 1},
        }
        original_directory = Path.cwd()
        load_nn_array.cache_clear()
        self.addCleanup(load_nn_array.cache_clear)
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with (
                    patch(
                        "PINNs.data_io.pd.read_csv",
                        side_effect=read_csv,
                    ),
                    patch(
                        "PINNs.create_data.Get_KKT_Lg",
                        return_value=dual_values,
                    ),
                ):
                    _, targets, maximums = create_data(parameters)
            finally:
                os.chdir(original_directory)

        self.assertEqual(
            [tuple(maximum.shape) for maximum in maximums],
            [(1, 4), (1, 2), (1, 2), (1, 2), (1, 2), (1, 1)],
        )
        self.assertEqual(
            [target.shape for target in targets[2:8]],
            [(3, 4), (3, 2), (3, 2), (3, 2), (3, 2), (3, 1)],
        )
        self.assertTrue(all(np.isfinite(target).all() for target in targets))


class DenseCoreNetworkTest(unittest.TestCase):
    def test_outputs_have_expected_shapes_and_gradients(self):
        network = DenseCoreNetwork(
            n_bus=2,
            n_lbus=2,
            n_gbus=1,
            n_line=1,
            neurons_in_hidden_layers_V=[4, 4, 4],
            neurons_in_hidden_layers_G=[3, 3, 3],
            neurons_in_hidden_layers_Lg=[5, 5, 5],
        )
        inputs = torch.ones((3, 4), requires_grad=True)

        outputs = network(inputs)

        self.assertEqual(
            [tuple(output.shape) for output in outputs],
            [(3, 4), (3, 2), (3, 4), (3, 2), (3, 2), (3, 2), (3, 2), (3, 1)],
        )
        sum(output.sum() for output in outputs).backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in network.parameters()))

    def test_inputs_are_converted_to_the_model_dtype(self):
        network = DenseCoreNetwork(
            n_bus=1,
            n_lbus=1,
            n_gbus=1,
            n_line=1,
            neurons_in_hidden_layers_V=[2, 2, 2],
            neurons_in_hidden_layers_G=[2, 2, 2],
            neurons_in_hidden_layers_Lg=[2, 2, 2],
        ).double()

        outputs = network(np.ones((1, 2)))

        self.assertTrue(all(output.dtype == torch.float64 for output in outputs))


class PinnLayerTest(unittest.TestCase):
    def test_unrestricted_line_limits_are_not_violations(self):
        parameters = example_parameters()
        parameters["true_system"]["L_limit"] = np.zeros((1, 1))
        parameters["true_system"]["Ybr"] = np.eye(2)
        parameters["true_system"]["IM"] = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        layer = PinnLayer(parameters)
        common_arguments = (
            torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
            torch.zeros((1, 2)),
            torch.zeros((1, 4)),
            torch.zeros((1, 4)),
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
        )

        zero_dual_residual = layer.Get_KKT_error(
            *common_arguments, torch.zeros((1, 1))
        )
        positive_dual_residual = layer.Get_KKT_error(
            *common_arguments, torch.full((1, 1), 2.0)
        )

        self.assertAlmostEqual(zero_dual_residual.item(), 1.0)
        self.assertAlmostEqual(positive_dual_residual.item(), 3.0)

    def test_power_flow_errors_match_quadratic_form_without_cubic_buffers(self):
        parameters = example_parameters()
        parameters["true_system"]["Y"] = np.array(
            [
                [1.0, 2.0, -1.0, 0.5],
                [3.0, -2.0, 0.25, 4.0],
                [-0.5, 1.5, 2.5, -3.0],
                [4.5, 0.75, -2.0, 1.25],
            ]
        )
        parameters["true_system"]["Yconj"] = np.array(
            [
                [-1.0, 0.5, 3.0, 2.0],
                [0.25, 1.5, -4.0, -0.5],
                [2.5, -1.0, 0.75, 3.5],
                [-2.0, 4.0, 1.25, -3.5],
            ]
        )
        layer = PinnLayer(parameters)
        voltage = torch.tensor(
            [
                [1.2, -0.3, 0.4, 0.1],
                [0.8, 0.2, -0.5, 0.9],
            ]
        )
        generation = torch.tensor([[0.2, -0.1], [0.7, 0.3]])
        loads = torch.tensor(
            [
                [0.4, -0.2, 0.1, 0.3],
                [0.5, 0.25, -0.6, 0.2],
            ]
        )

        active, reactive = layer._get_power_flow_errors(
            voltage, generation, loads
        )

        net_injection = (
            loads @ layer.Map_L
        ) - (
            generation @ layer.Map_g
        )
        expected_active = []
        expected_reactive = []
        for index in range(layer.n_bus - 1):
            selector = torch.zeros(
                (2 * layer.n_bus, 2 * layer.n_bus)
            )
            selector[index, index] = 1.0
            selector[layer.n_bus + index, layer.n_bus + index] = 1.0

            active_matrix = selector @ layer.Y
            reactive_matrix = selector @ layer.Yconj
            active_term = torch.diag(
                (voltage @ active_matrix) @ voltage.t()
            )
            reactive_term = torch.diag(
                (voltage @ reactive_matrix) @ voltage.t()
            )
            expected_active.append(
                active_term + net_injection[:, index]
            )
            expected_reactive.append(
                reactive_term
                + net_injection[:, layer.n_bus + index]
            )

        torch.testing.assert_close(
            active, torch.stack(expected_active, dim=1)
        )
        torch.testing.assert_close(
            reactive, torch.stack(expected_reactive, dim=1)
        )
        self.assertNotIn("H_p", layer.state_dict())
        self.assertNotIn("H_q", layer.state_dict())


class PinnModelTest(unittest.TestCase):
    def setUp(self):
        self.model = PinnModel(0.05, 0.05, example_parameters())

    def test_collocation_mask_only_masks_data_outputs(self):
        samples = np.ones((2, 4))
        raw_predictions = self.model.PinnLayer(samples)
        predictions = self.model(
            [
                samples,
                np.array([[1.0], [0.0]]),
            ]
        )

        for raw_prediction, prediction in zip(
            raw_predictions[:8], predictions[:8]
        ):
            self.assertTrue(torch.equal(prediction[0], raw_prediction[0]))
            self.assertTrue(torch.count_nonzero(prediction[1]) == 0)
        self.assertEqual(tuple(predictions[8].shape), (2, 1))
        self.assertTrue(torch.isfinite(predictions[8]).all())

    def test_kkt_residual_uses_pytorch_system_constraints(self):
        layer = PinnLayer(example_parameters())
        zeros_4 = torch.zeros((1, 4))
        zeros_2 = torch.zeros((1, 2))

        residual = layer.Get_KKT_error(
            torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
            zeros_2,
            zeros_4,
            zeros_4,
            zeros_2,
            zeros_2,
            zeros_2,
            zeros_2,
            torch.zeros((1, 1)),
        )

        self.assertEqual(tuple(residual.shape), (1, 1))
        self.assertAlmostEqual(residual.item(), 1.0)

    def test_optimizer_is_created_lazily_and_reused_after_conversion(self):
        samples = np.ones((3, 4))
        sample_types = np.ones((3, 1))
        targets = [
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
        ]

        self.model.double()
        self.assertIsNone(self.model.optimizer)

        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )
        optimizer = self.model.optimizer
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        model_parameters = list(self.model.parameters())

        self.assertTrue(
            all(
                optimizer_parameter is model_parameter
                for optimizer_parameter, model_parameter in zip(
                    optimizer_parameters, model_parameters
                )
            )
        )
        self.assertTrue(
            all(parameter.dtype == torch.float64 for parameter in optimizer_parameters)
        )
        self.assertGreater(len(optimizer.state), 0)

        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )
        self.assertIs(self.model.optimizer, optimizer)

    def test_optimizer_state_survives_conversion_after_training(self):
        samples = np.ones((3, 4))
        sample_types = np.ones((3, 1))
        targets = [
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
        ]

        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )
        optimizer = self.model.optimizer
        optimizer.param_groups[0]["lr"] = 0.0123
        first_parameter = next(iter(self.model.parameters()))
        previous_step = optimizer.state[first_parameter]["step"].item()

        self.model.double()
        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )

        self.assertIs(self.model.optimizer, optimizer)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0123)
        current_parameter = next(iter(self.model.parameters()))
        self.assertIn(current_parameter, optimizer.state)
        self.assertEqual(
            optimizer.state[current_parameter]["exp_avg"].dtype,
            torch.float64,
        )
        self.assertGreater(
            optimizer.state[current_parameter]["step"].item(),
            previous_step,
        )

    def test_optimizer_conversion_preserves_parameter_group_membership(self):
        samples = np.ones((3, 4))
        sample_types = np.ones((3, 1))
        targets = [
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
        ]

        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )
        model_parameters = list(self.model.parameters())
        split = 10
        optimizer = torch.optim.Adam(
            [
                {
                    "params": list(reversed(model_parameters[split:])),
                    "lr": 0.0123,
                },
                {
                    "params": list(reversed(model_parameters[:split])),
                    "lr": 0.0456,
                },
            ]
        )
        self.model.optimizer = optimizer
        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )

        self.model.double()
        current_parameters = list(self.model.parameters())
        self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
        )

        expected_groups = (
            list(reversed(current_parameters[split:])),
            list(reversed(current_parameters[:split])),
        )
        for actual, expected in zip(
            optimizer.param_groups, expected_groups
        ):
            self.assertTrue(
                all(
                    actual_parameter is expected_parameter
                    for actual_parameter, expected_parameter in zip(
                        actual["params"], expected
                    )
                )
            )
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0123)
        self.assertEqual(optimizer.param_groups[1]["lr"], 0.0456)
        self.assertTrue(
            all(
                state["exp_avg"].dtype == torch.float64
                for state in optimizer.state.values()
            )
        )

    def test_custom_optimizer_survives_pre_fit_parameter_replacement(self):
        samples = np.ones((3, 4))
        sample_types = np.ones((3, 1))
        targets = [
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
        ]
        optimizer = torch.optim.Adam(self.model.parameters())
        self.model.optimizer = optimizer
        previous_mode = (
            torch.__future__.get_overwrite_module_params_on_conversion()
        )

        try:
            torch.__future__.set_overwrite_module_params_on_conversion(True)
            self.model.double()
            self.model.fit(
                [samples, sample_types],
                targets,
                epochs=1,
                batch_size=2,
            )
        finally:
            torch.__future__.set_overwrite_module_params_on_conversion(
                previous_mode
            )

        current_parameters = list(self.model.parameters())
        optimizer_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        self.assertTrue(
            all(
                optimizer_parameter is current_parameter
                for optimizer_parameter, current_parameter in zip(
                    optimizer_parameters, current_parameters
                )
            )
        )
        self.assertEqual(len(optimizer.state), len(current_parameters))

    def test_batched_double_precision_matches_direct_inference(self):
        precise_value = np.float64(1.0) + np.float64(2.0**-40)
        samples = np.full((2, 4), precise_value, dtype=np.float64)
        sample_types = np.ones((2, 1), dtype=np.float64)
        targets = [
            np.full((2, 4), precise_value, dtype=np.float64),
            np.full((2, 2), precise_value, dtype=np.float64),
            np.full((2, 4), precise_value, dtype=np.float64),
            np.full((2, 2), precise_value, dtype=np.float64),
            np.full((2, 2), precise_value, dtype=np.float64),
            np.full((2, 2), precise_value, dtype=np.float64),
            np.full((2, 2), precise_value, dtype=np.float64),
            np.full((2, 1), precise_value, dtype=np.float64),
            np.full((2, 1), precise_value, dtype=np.float64),
        ]
        self.model.double()

        data = self.model._make_data_list(
            [samples, sample_types], targets
        )
        self.assertEqual(data[0].x.dtype, torch.float64)
        self.assertEqual(data[0].target_0.dtype, torch.float64)
        self.assertEqual(data[0].x[0, 0].item(), precise_value.item())
        self.assertEqual(
            data[0].target_0[0, 0].item(), precise_value.item()
        )

        self.model.eval()
        with torch.no_grad():
            direct_predictions = self.model([samples, sample_types])
        batched_predictions = self.model.predict(
            [samples, sample_types],
            batch_size=1,
        )

        self.assertTrue(
            all(
                prediction.dtype == np.float64
                for prediction in batched_predictions
            )
        )
        for direct, batched in zip(
            direct_predictions, batched_predictions
        ):
            np.testing.assert_allclose(
                batched,
                direct.numpy(),
                rtol=1e-14,
                atol=1e-14,
            )

    def test_fit_evaluate_and_predict_work_with_pyg_batches(self):
        samples = np.ones((3, 4))
        sample_types = np.ones((3, 1))
        targets = [
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 4)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 2)),
            np.zeros((3, 1)),
            np.zeros((3, 1)),
        ]

        history = self.model.fit(
            [samples, sample_types],
            targets,
            epochs=1,
            batch_size=2,
            verbose=0,
        )
        loss = self.model.evaluate(
            [samples, sample_types],
            targets,
            batch_size=2,
            verbose=0,
        )
        predictions = self.model.predict(
            [samples, sample_types],
            batch_size=2,
            verbose=0,
        )

        self.assertEqual(len(history.history["loss"]), 1)
        self.assertTrue(np.isfinite(history.history["loss"][0]))
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(
            [output.shape for output in predictions],
            [(3, 4), (3, 2), (3, 4), (3, 2), (3, 2), (3, 2), (3, 2), (3, 1), (3, 1)],
        )


if __name__ == "__main__":
    unittest.main()
