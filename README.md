# Physics-Informed Neural Networks for AC Optimal Power Flow

This repository contains the Python implementation of a physics-informed neural
network for AC optimal power flow. The training and evaluation data are
reproduced from the IEEE PES Power Grid Library - Optimal Power Flow, version
19.05.

## Repository scope

The checked-in workflow runs the training code from
[`run_system_identification.py`](run_system_identification.py). The modules in
[`PINNs/`](PINNs/) build the training data, compute KKT residual targets, and
define the TensorFlow model.

The 14- and 39-bus cases are end-to-end cases available in this repository:
their `Data_File/<bus>/` directories contain both the network parameters and
the three `NN_*.csv` training files. Parameter definitions also exist for 118
and 162 buses, but their `NN_input.csv`, `NN_output_PQ.csv`, and
`NN_output_V.csv` files are not included.

This repository does not include the MATLAB data-generation or worst-case
guarantee scripts mentioned in the original publication workflow. Its current
Python entry point consumes pre-generated CSV data; it does not generate the
datasets from MATPOWER.

## Requirements

The Python modules import:

- NumPy
- pandas
- TensorFlow, including `tf.keras`

Dependency versions are not pinned by this repository. For example, a virtual
environment can be prepared with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas tensorflow
```

The model uses Keras's public `MeanAbsoluteError` loss class rather than a
version-specific function alias.

## Run training

Run the entry point from the repository root because all dataset paths are
relative to the current working directory:

```bash
python run_system_identification.py
```

The script selects `n_bus = 39` in `run_system_identification.py`. The dataset
split, 1,000-epoch training schedule, batch schedule, and network widths are
defined in `PINNs/create_example_parameters.py`.

The script creates `Test_output/39/` when needed. It writes the train/test
feature and label CSVs from the data preparation modules, followed by the
selected generator-network weight and bias files (`W_p_0.csv` through
`W_p_3.csv` and `b_p_0.csv` through `b_p_3.csv`). The full TensorFlow model is
not serialized by the current script.

To run another supported parameter profile, provide all three `NN_*.csv` files
under its `Data_File/<bus>/` directory and change `n_bus` in
`run_system_identification.py`.

## Citation

When publishing results based on this code or data, cite:

R. Nellikkath and S. Chatzivasileiadis, "Physics-Informed Neural Networks for AC
Optimal Power Flow," 2021. https://arxiv.org/abs/2107.00465

Author: Rahul Nellikkath (`rnelli@elektro.dtu.dk`)

This code is distributed **without any warranty**, including the implied
warranties of merchantability or fitness for a particular purpose.
