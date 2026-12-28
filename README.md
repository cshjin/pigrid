# pigrid (Physics-Informed Power Grid)

A network maps a load scenario to the OPF solution (bus voltages, generator
set-points) and to the KKT multipliers of its constraints. Training combines
supervised data with a *physics residual* that penalises violations of the
KKT optimality conditions, which can be evaluated on unlabeled *collocation*
points. The training and evaluation data are reproduced from the
[IEEE PES Power Grid Library - Optimal Power Flow](https://github.com/power-grid-lib/pglib-opf),
version 23.07.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"            # everything, including tests and data generation
pip install -e .                   # training only
pip install -e ".[generate]"       # training plus dataset generation (casadi/IPOPT)
```

Requires Python 3.10+ and PyTorch 2.9 or newer.

## Usage

```bash
pigrid train --case 39                      # paper settings, ~12 min on one CPU thread
pigrid train --case 14 --epochs 20 --n-data 200 --n-collocation 300 --n-test 100
pigrid generate --pglib case118_ieee        # create a dataset for any PGLib case
pigrid train --case case118_ieee            # ... and train on it
pigrid --help
```

Progress, elapsed time and an ETA are logged every 10 epochs, and training
starts as soon as the training targets are ready. The KKT multipliers are the
slow part of data preparation, so they are cached next to the data and reused on
later runs with identical inputs.

From Python:

```python
from pigrid import DataConfig, RunConfig, TrainConfig, train

config = RunConfig(
    data=DataConfig(n_data_points=2000, n_collocation=5000, n_test=2999),
    train=TrainConfig(epochs=1000, seed=0),
)
result = train(39, data_dir="data", output_dir="runs/case39", config=config)
print(result.metrics)
```

Every module, class and function carries a docstring; browse it with
`python -m pydoc pigrid.pipeline` or point Sphinx / mkdocstrings at `src/pigrid`.

> Multi-process solves use `spawn`, so scripts that call `train` or
> `generate_case` need an `if __name__ == "__main__":` guard (or pass `--workers 1`).

### Generating data for other cases

The repository ships samples only for the 14- and 39-bus cases. `pigrid generate`
builds a complete dataset for any case of
[PGLib-OPF](https://github.com/power-grid-lib/pglib-opf) or any MATPOWER `.m` file:

```bash
pigrid generate --pglib case118_ieee                     # downloads pglib_opf_case118_ieee.m
pigrid generate --pglib case30_ieee --n-samples 5000 --load-range 0.7 1.0
pigrid generate --matpower my_grid.m --name my_grid      # your own MATPOWER file
pigrid generate --pglib case118_ieee --pglib-ref master  # another pglib-opf release
```

It converts the case to the matrices the network works with, draws load scenarios
(every active and reactive load scaled independently in `--load-range`, default
60-100 % of nominal, with Latin-hypercube stratification), solves the AC-OPF of each
scenario with IPOPT in parallel, drops infeasible scenarios and writes
`data/<case>/` including `samples/` and a `meta.json` recording the settings.
Case files are cached under `~/.cache/pigrid/pglib/<release>/`; the default release
is `v19.05`, the one the shipped data derive from.

Notes on the formulation:

* It is the problem whose optimality conditions the PINN's physics term describes:
  rectangular voltages, generator and voltage-magnitude limits, no angle-difference
  limits, and line limits on the *series branch current* (`rateA / baseMVA`, 0 means
  unconstrained). MATPOWER's `runopf` limits apparent power at both terminals
  instead, so costs differ from the published PGLib optima by a few percent.
* Costs must be polynomial of degree 2 or less. Per-bus voltage limits are reduced
  to the tightest common bounds (with a warning). The angle reference is the slack
  bus (`--reference-bus` overrides it).
* All matrices are dense, so practical sizes are up to a few hundred buses.
* Generated data are not committed by default: the 10,000 samples of a 118-bus
  case are about 50 MB.

### Outputs

`pigrid train` writes to `runs/<case>/` (or `--output-dir`):

| File | Content |
| --- | --- |
| `model.pt` | PyTorch `state_dict` of the trained model |
| `config.json`, `metrics.json` | the run configuration and final metrics |
| `W_p_<i>.csv`, `b_p_<i>.csv` | weights (inputs x outputs) and biases of the generation branch |
| `features_{train,test}.csv`, `labels_{train,test}.csv` | loads and generation of the measured samples |

`voltage_error_percent` is the summed absolute voltage error as a percentage of
the summed true voltages; `test_loss` is the weighted training loss on the test set.

## Data

```
data/
  case14/  case39/  case118/  case162/  <generated cases>/
    bus.csv        load buses (inputs of the network)
    gen.csv        generator limits and costs (C_Pg linear, optional C2_Pg quadratic)
    line_limit.csv, y_bus.csv, y_conj.csv, y_branch.csv, incidence.csv
    meta.json      optional: voltage limits, origin, generation settings
    samples/       loads.csv, generation.csv, voltage.csv (no header, one scenario per row)
```

Only cases with a `samples/` folder can be trained: 14 and 39 are shipped, and
`pigrid generate` creates more (the shipped 118- and 162-bus cases contain the
network model only). Use `--data-dir` to point at a dataset stored elsewhere.

The MATLAB data-generation and worst-case-guarantee scripts of the original
publication are not part of this repository; the Python code consumes the
pre-generated CSV samples.

## Project layout

```
src/pigrid/
  config.py     run configuration dataclasses
  system.py     PowerSystem: network matrices and limits of a case
  matpower.py   MATPOWER / PGLib parser, downloader and converter to PowerSystem
  opf.py        AC-OPF solved with IPOPT (casadi)
  generate.py   load sampling and dataset generation
  parallel.py   process pool shared by the KKT solver and the generator
  kkt.py        KKT multipliers (dual targets), solved in parallel
  data.py       raw samples, train/test sets, on-disk caches
  model.py      network, KKT residual, PinnModel
  training.py   loss, Trainer (fit / evaluate / predict)
  export.py     CSV exports
  pipeline.py   train(): the end-to-end run
  cli.py        the `pigrid` command (generate, train)
tests/          pytest suite (kkt results are checked against reference values)
```

## Development

```bash
pytest
ruff check src tests && ruff format src tests
```

## Citation

When publishing results based on this code or data, cite:

R. Nellikkath and S. Chatzivasileiadis, "Physics-Informed Neural Networks for AC
Optimal Power Flow," 2021. https://arxiv.org/abs/2107.00465

Author: Rahul Nellikkath (`rnelli@elektro.dtu.dk`)

This code is distributed **without any warranty**, including the implied
warranties of merchantability or fitness for a particular purpose.
