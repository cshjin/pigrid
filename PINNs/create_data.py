from pathlib import Path

import numpy as np
import pandas as pd

from PINNs.Get_KKT_Lg import Get_KKT_Lg


def create_data(simulation_parameters):
    n_bus = simulation_parameters["general"]["n_bus"]
    n_gbus = simulation_parameters["general"]["n_gbus"]
    n_line = simulation_parameters["general"]["n_line"]

    n_collocation = simulation_parameters["data_creation"]["n_collocation"]
    n_data_points = simulation_parameters["data_creation"]["n_data_points"]
    n_total = n_data_points + n_collocation

    data_dir = Path("Data_File") / str(n_bus)
    load_values = pd.read_csv(data_dir / "NN_input.csv").to_numpy()[:n_total]
    load_types = np.concatenate(
        [
            np.ones((n_data_points, 1)),
            np.zeros((n_collocation, 1)),
        ],
        axis=0,
    )
    x_training = [load_values, load_types]

    voltage_data = pd.read_csv(data_dir / "NN_output_V.csv").to_numpy()[
        :n_data_points
    ]
    y_voltage = np.concatenate(
        [voltage_data, np.zeros((n_collocation, 2 * n_bus))],
        axis=0,
    )

    generation_data = pd.read_csv(
        data_dir / "NN_output_PQ.csv"
    ).to_numpy()[:n_data_points]
    y_generation = np.concatenate(
        [generation_data, np.zeros((n_collocation, 2 * n_gbus))],
        axis=0,
    )

    dual_data = Get_KKT_Lg(
        n_bus, load_values[:n_data_points], generation_data, voltage_data
    )
    dual_data = np.asarray(dual_data)
    dual_collocation = np.zeros(
        (n_collocation, 4 * n_bus + 4 * n_gbus + n_line)
    )
    y_dual = np.concatenate([dual_data, dual_collocation], axis=0)

    dual_slices = (
        slice(0, 2 * n_bus),
        slice(2 * n_bus, 2 * n_bus + 2 * n_gbus),
        slice(2 * n_bus + 2 * n_gbus, 2 * n_bus + 4 * n_gbus),
        slice(2 * n_bus + 4 * n_gbus, 3 * n_bus + 4 * n_gbus),
        slice(3 * n_bus + 4 * n_gbus, 4 * n_bus + 4 * n_gbus),
        slice(4 * n_bus + 4 * n_gbus, 4 * n_bus + 4 * n_gbus + n_line),
    )

    Lg_Max = []
    normalized_dual_outputs = []
    for dual_slice in dual_slices:
        values = y_dual[:, dual_slice]
        maximum = np.max(np.abs(values), axis=0, keepdims=True) + 1e-5
        Lg_Max.append(maximum)
        normalized_dual_outputs.append(values / maximum)

    y_training = [
        y_voltage,
        y_generation,
        *normalized_dual_outputs,
        np.zeros((n_total, 1)),
    ]

    output_dir = Path("Test_output") / str(n_bus)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output_dir / "features_train.csv",
        load_values[:n_data_points],
        fmt="%s",
        delimiter=",",
    )
    np.savetxt(
        output_dir / "labels_train.csv",
        generation_data,
        fmt="%s",
        delimiter=",",
    )
    return x_training, y_training, Lg_Max
