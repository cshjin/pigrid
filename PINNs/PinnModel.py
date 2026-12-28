import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data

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

    def _prepare_tensors(self, inputs, targets):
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
        return load_values, sample_type, targets

    def _make_data_list(self, inputs, targets):
        load_values, sample_type, targets = self._prepare_tensors(
            inputs, targets
        )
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
    def _iter_batches(tensors, batch_size, shuffle):
        n_samples = tensors[0].shape[0]
        order = torch.randperm(n_samples) if shuffle else None
        for start in range(0, n_samples, batch_size):
            if order is None:
                yield tuple(t[start : start + batch_size] for t in tensors)
            else:
                index = order[start : start + batch_size]
                yield tuple(t[index] for t in tensors)

    def _device_tensors(self, inputs, targets):
        parameter = next(self.parameters())
        load_values, sample_type, targets = self._prepare_tensors(
            inputs, targets
        )
        return tuple(
            t.to(parameter.device)
            for t in (load_values, sample_type, *targets)
        )

    def _get_optimizer(self):
        parameters = tuple(self.parameters())
        signature = tuple(
            (id(parameter), parameter.dtype, parameter.device)
            for parameter in parameters
        )
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(parameters, fused=True)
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
        tensors = self._device_tensors(x, y)
        n_samples = tensors[0].shape[0]
        losses = []
        self.train()
        optimizer = self._get_optimizer()

        for epoch in range(epochs):
            total_loss = torch.zeros((), dtype=tensors[0].dtype)
            for load_values, sample_type, *targets in self._iter_batches(
                tensors, batch_size, shuffle
            ):
                predictions = self((load_values, sample_type))
                loss = self.compute_loss(predictions, targets)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                total_loss = total_loss + loss.detach().cpu() * len(load_values)

            epoch_loss = total_loss.item() / n_samples
            losses.append(epoch_loss)
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.6f}")

        return TrainingHistory(losses)

    def evaluate(self, x, y, batch_size=32, verbose=0):
        tensors = self._device_tensors(x, y)
        n_samples = tensors[0].shape[0]
        total_loss = torch.zeros((), dtype=tensors[0].dtype)
        self.eval()

        with torch.no_grad():
            for load_values, sample_type, *targets in self._iter_batches(
                tensors, batch_size, False
            ):
                predictions = self((load_values, sample_type))
                loss = self.compute_loss(predictions, targets)
                total_loss = total_loss + loss.cpu() * len(load_values)

        loss = total_loss.item() / n_samples
        if verbose:
            print(f"Evaluation loss: {loss:.6f}")
        return loss

    def predict(self, x, batch_size=32, verbose=0):
        parameter = next(self.parameters())
        load_values = torch.as_tensor(x[0], dtype=parameter.dtype)
        sample_type = torch.as_tensor(x[1], dtype=parameter.dtype)
        if load_values.ndim != 2 or sample_type.ndim != 2:
            raise ValueError("Inputs must be two-dimensional arrays")
        if load_values.shape[0] != sample_type.shape[0]:
            raise ValueError("Input arrays must contain the same number of samples")
        tensors = (
            load_values.to(parameter.device),
            sample_type.to(parameter.device),
        )
        predictions = [[] for _ in self.loss_weights]
        self.eval()

        with torch.no_grad():
            for batch in self._iter_batches(tensors, batch_size, False):
                for index, prediction in enumerate(self(batch)):
                    predictions[index].append(prediction.cpu())

        return [torch.cat(output, dim=0).numpy() for output in predictions]

    def get_weights(self):
        weights = []
        for parameter in self.parameters():
            value = parameter.detach().cpu().numpy()
            weights.append(value.T if value.ndim == 2 else value)
        return weights

    def call(self, inputs, **kwargs):
        return self.forward(inputs)
