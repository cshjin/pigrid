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
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with (
                    patch(
                        "PINNs.create_data.pd.read_csv",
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
