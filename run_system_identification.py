import os
import time
from pathlib import Path

import numpy as np
import torch

from PINNs.PinnModel import PinnModel
from PINNs.create_data import create_data
from PINNs.create_example_parameters import create_example_parameters
from PINNs.create_test_data import create_test_data


def run_system_identification():
    # Batches are tiny, so extra intra-op threads only add contention.
    torch.set_num_threads(int(os.environ.get("PINN_NUM_THREADS", "1")))
    n_bus = 39
    simulation_parameters = create_example_parameters(n_bus)
    output_dir = Path("Test_output") / str(n_bus)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_training, y_training, Lg_Max = create_data(
        simulation_parameters=simulation_parameters
    )
    simulation_parameters["Lg_Max"] = Lg_Max

    x_test, y_test = create_test_data(
        simulation_parameters=simulation_parameters
    )

    # Weightages of Lg and PINN
    lw1 = 0.05
    lw2 = 0.05
    model = PinnModel(
        lw1, lw2, simulation_parameters=simulation_parameters
    )
    np.set_printoptions(precision=3)
    print("Starting training")
    total_start_time = time.time()

    schedules = zip(
        simulation_parameters["training"]["epoch_schedule"],
        simulation_parameters["training"]["batching_schedule"],
    )
    for n_epochs, batch_size in schedules:
        epoch_start_time = time.time()
        model.fit(
            x_training,
            y_training,
            epochs=n_epochs,
            batch_size=batch_size,
            verbose=0,
            shuffle=True,
        )
        duration = time.time() - epoch_start_time
        print(f"Epoch schedule completed in {duration:.1f} seconds")

    results = model.evaluate(x_test, y_test, verbose=0)

    y_pred = model.predict(x_test)
    mae = (
        np.sum(np.absolute(y_test[0] - y_pred[0]))
        * 100
        / np.sum(y_test[0])
    )

    weights_and_biases = model.get_weights()
    for j in range(4, 8):
        weights = weights_and_biases[2 * j]
        biases = weights_and_biases[2 * j + 1]
        np.savetxt(
            output_dir / f"W_p_{j - 4}.csv",
            weights,
            fmt="%s",
            delimiter=",",
        )
        np.savetxt(
            output_dir / f"b_p_{j - 4}.csv",
            biases,
            fmt="%s",
            delimiter=",",
        )

    print("w1", lw1, "w2", lw2, "test loss", mae)
    print("test loss", mae)
    print(results)
    total_end_time = time.time()
    print(
        f"Total training time: "
        f"{total_end_time - total_start_time:.1f} seconds"
    )
    torch.save(model.state_dict(), output_dir / "pinn_model.pt")


if __name__ == "__main__":
    run_system_identification()
