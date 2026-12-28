import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from PINNs.PinnLayer import PinnLayer


class TrainingHistory:
    def __init__(self, losses):
        self.history = {"loss": losses}


class PinnModel(nn.Module):
    def __init__(self, w1, w2, simulation_parameters):
        super().__init__()

        self.n_bus = simulation_parameters["general"]["n_bus"]
        self.PinnLayer = PinnLayer(simulation_parameters=simulation_parameters)
        n_d_p = simulation_parameters["data_creation"]["n_data_points"]
        n_c = simulation_parameters["data_creation"]["n_collocation"]
        n_t = n_d_p + n_c

        self.loss_weights = (
            n_t / n_d_p,
            n_t / n_d_p,
            w1 * 10**-6,
            w1 * 10**-6,
            w1 * 10**-6,
            w1 * 10**-6,
            w1 * 10**-6,
            w1 * 10**-6,
            w2 * 10**-5,
        )
        self.optimizer = None

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer
        parameters = tuple(self.parameters()) if optimizer is not None else ()
        self._optimizer_model_parameters = parameters
        self._optimizer_signature = tuple(
            (id(parameter), parameter.dtype, parameter.device)
            for parameter in parameters
        )

    def forward(self, inputs):
        if hasattr(inputs, "x") and hasattr(inputs, "x_type"):
            load_values = inputs.x
            sample_type = inputs.x_type
        else:
            try:
                load_values, sample_type = inputs
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "PinnModel inputs must contain load values and sample types"
                ) from exc

        parameter = next(self.parameters())
        sample_type = torch.as_tensor(
            sample_type, dtype=parameter.dtype, device=parameter.device
        ).reshape(-1, 1)
        outputs = self.PinnLayer(load_values)

        masked_outputs = tuple(output * sample_type for output in outputs[:8])
        return (*masked_outputs, outputs[8])

    def compute_loss(self, predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError(
                f"Expected {len(predictions)} targets, received {len(targets)}"
            )

        parameter = next(self.parameters())
        loss = torch.zeros((), dtype=parameter.dtype, device=parameter.device)
        for weight, prediction, target in zip(
            self.loss_weights, predictions, targets
        ):
            target = torch.as_tensor(
                target, dtype=parameter.dtype, device=parameter.device
            )
            loss = loss + weight * F.l1_loss(prediction, target)
        return loss

    def _as_tensors(self, values):
        dtype = next(self.parameters()).dtype
        return tuple(torch.as_tensor(value, dtype=dtype) for value in values)

    def _make_data_list(self, inputs, targets):
        dtype = next(self.parameters()).dtype
        load_values, sample_type = inputs
        load_values = torch.as_tensor(load_values, dtype=dtype)
        sample_type = torch.as_tensor(sample_type, dtype=dtype)
        targets = self._as_tensors(targets)

        if load_values.ndim != 2 or sample_type.ndim != 2:
            raise ValueError("Inputs must be two-dimensional arrays")
        if load_values.shape[0] != sample_type.shape[0]:
            raise ValueError("Input arrays must contain the same number of samples")
        if any(target.shape[0] != load_values.shape[0] for target in targets):
            raise ValueError("Target arrays must contain the same number of samples")

        data = []
        for index in range(load_values.shape[0]):
            attributes = {
                "x": load_values[index : index + 1],
                "x_type": sample_type[index : index + 1],
            }
            attributes.update(
                {
                    f"target_{target_index}": target[index : index + 1]
                    for target_index, target in enumerate(targets)
                }
            )
            data.append(Data(**attributes))
        return data

    @staticmethod
    def _targets_from_batch(batch):
        targets = []
        index = 0
        while hasattr(batch, f"target_{index}"):
            targets.append(getattr(batch, f"target_{index}"))
            index += 1
        return tuple(targets)

    def _get_optimizer(self):
        parameters = tuple(self.parameters())
        signature = tuple(
            (id(parameter), parameter.dtype, parameter.device)
            for parameter in parameters
        )
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(parameters)
        elif signature != self._optimizer_signature:
            optimizer_state = self.optimizer.state_dict()
            parameter_positions = {
                id(parameter): index
                for index, parameter in enumerate(
                    self._optimizer_model_parameters
                )
            }
            for group in self.optimizer.param_groups:
                group["params"] = [
                    parameters[parameter_positions[id(parameter)]]
                    if id(parameter) in parameter_positions
                    else parameter
                    for parameter in group["params"]
                ]
            self.optimizer.load_state_dict(optimizer_state)

        self._optimizer_signature = signature
        self._optimizer_model_parameters = parameters
        return self.optimizer

    def fit(
        self,
        x,
        y,
        epochs=1,
        batch_size=32,
        verbose=0,
        shuffle=True,
    ):
        data_loader = DataLoader(
            self._make_data_list(x, y),
            batch_size=batch_size,
            shuffle=shuffle,
        )
        losses = []
        self.train()
        optimizer = self._get_optimizer()

        for epoch in range(epochs):
            total_loss = 0.0
            sample_count = 0
            for batch in data_loader:
                predictions = self(batch)
                targets = self._targets_from_batch(batch)
                loss = self.compute_loss(predictions, targets)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                batch_samples = batch.num_graphs
                total_loss += loss.detach().item() * batch_samples
                sample_count += batch_samples

            epoch_loss = total_loss / sample_count
            losses.append(epoch_loss)
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.6f}")

        return TrainingHistory(losses)

    def evaluate(self, x, y, batch_size=32, verbose=0):
        data_loader = DataLoader(
            self._make_data_list(x, y),
            batch_size=batch_size,
            shuffle=False,
        )
        total_loss = 0.0
        sample_count = 0
        self.eval()

        with torch.no_grad():
            for batch in data_loader:
                predictions = self(batch)
                targets = self._targets_from_batch(batch)
                loss = self.compute_loss(predictions, targets)
                batch_samples = batch.num_graphs
                total_loss += loss.item() * batch_samples
                sample_count += batch_samples

        loss = total_loss / sample_count
        if verbose:
            print(f"Evaluation loss: {loss:.6f}")
        return loss

    def predict(self, x, batch_size=32, verbose=0):
        dtype = next(self.parameters()).dtype
        dummy_targets = [
            torch.empty((np.shape(x[0])[0], 0), dtype=dtype)
            for _ in self.loss_weights
        ]
        data_loader = DataLoader(
            self._make_data_list(x, dummy_targets),
            batch_size=batch_size,
            shuffle=False,
        )
        predictions = [[] for _ in self.loss_weights]
        self.eval()

        with torch.no_grad():
            for batch in data_loader:
                batch_predictions = self(batch)
                for index, prediction in enumerate(batch_predictions):
                    predictions[index].append(prediction.cpu())

        result = [
            torch.cat(output, dim=0).numpy() for output in predictions
        ]
        return result

    def get_weights(self):
        weights = []
        for parameter in self.parameters():
            value = parameter.detach().cpu().numpy()
            weights.append(value.T if value.ndim == 2 else value)
        return weights

    def call(self, inputs, **kwargs):
        return self.forward(inputs)
